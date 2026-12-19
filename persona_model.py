# Step 2: PersonaCore-SLM model code (tokenizer + GPT from scratch)
import json, math, os, re
from collections import Counter, defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def normalize(q):
    q = q.lower().replace("\u2019", "'")
    q = re.sub(r"\b(what|who|where|when|how|which|there|that|it)'s\b", r"\1 is", q)
    q = re.sub(r"'s\b", "", q)
    q = q.replace("'", "")
    q = re.sub(r"[^a-z0-9 ]+", " ", q)
    return re.sub(r"\s+", " ", q).strip()


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.itos = SPECIALS + self.chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.pad, self.bos, self.eos, self.unk = 0, 1, 2, 3

    @classmethod
    def train(cls, texts):
        return cls(sorted(set("".join(texts))))

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, s):
        return [self.stoi.get(c, self.unk) for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i >= 4)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chars": self.chars}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["chars"])


class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q = q.view(B, T, self.h, C // self.h).transpose(1, 2)
        k = k.view(B, T, self.h, C // self.h).transpose(1, 2)
        v = v.view(B, T, self.h, C // self.h).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(y))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, n_embd)
        self.pos = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        x = self.drop(x)
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss


@torch.no_grad()
def generate(model, tok, prompt, device, max_new=480):
    model.eval()
    x = torch.tensor([[tok.bos] + tok.encode(prompt)], device=device)
    out, logps = [], []
    for _ in range(max_new):
        if x.size(1) >= model.block_size:
            break
        logits, _ = model(x)
        lp = F.log_softmax(logits[0, -1].float(), dim=-1)
        nxt = int(lp.argmax())
        if nxt == tok.eos:
            break
        out.append(nxt)
        logps.append(float(lp[nxt]))
        x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
    conf = sum(logps) / len(logps) if logps else -99.0
    return tok.decode(out), conf


def _feats(q):
    w = q.split()
    return w + [a + "_" + b for a, b in zip(w, w[1:])]


class Retriever:
    # Tiny TF-IDF nearest-question finder (pure Python). It tells us how close a new
    # question is to the questions the model was trained on.
    def __init__(self, items):
        self.items = items
        feats = [set(_feats(q)) for q, _ in items]
        df = Counter()
        for f in feats:
            df.update(f)
        n = len(items)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self.oov = math.log(1 + n) + 1.0
        self.index = defaultdict(list)
        for i, (q, _) in enumerate(items):
            for t, x in self._vec(q).items():
                if t in self.idf:
                    self.index[t].append((i, x))

    def _vec(self, q):
        tf = Counter(_feats(q))
        v = {t: c * self.idf.get(t, self.oov) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def best(self, q):
        scores = defaultdict(float)
        for t, x in self._vec(q).items():
            for i, w in self.index.get(t, ()):
                scores[i] += x * w
        if not scores:
            return 0.0, True
        i = max(scores, key=scores.get)
        return scores[i], bool(self.items[i][1])


@torch.no_grad()
def generate_stream(model, tok, prompt, device, max_new=480):
    # Same as generate(), but yields the answer growing one character at a time.
    model.eval()
    x = torch.tensor([[tok.bos] + tok.encode(prompt)], device=device)
    out, logps = [], []
    for _ in range(max_new):
        if x.size(1) >= model.block_size:
            break
        logits, _ = model(x)
        lp = F.log_softmax(logits[0, -1].float(), dim=-1)
        nxt = int(lp.argmax())
        if nxt == tok.eos:
            break
        out.append(nxt)
        logps.append(float(lp[nxt]))
        x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
        yield tok.decode(out), sum(logps) / len(logps), False
    yield tok.decode(out), (sum(logps) / len(logps) if logps else -99.0), True


class PersonaCore:
    def __init__(self, folder=".", device=None):
        with open(f"{folder}/config.json", encoding="utf-8") as f:
            cfg = json.load(f)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = CharTokenizer.load(f"{folder}/tokenizer.json")
        self.model = GPT(**cfg["model"]).to(self.device)
        self.model.load_state_dict(torch.load(f"{folder}/model.pt", map_location=self.device))
        self.model.eval()
        self.threshold = cfg["confidence_threshold"]
        self.min_sim = cfg.get("min_similarity", 0.2)
        self.unknown = cfg["unknown_answer"]
        self.retriever = None
        qpath = f"{folder}/questions.json"
        if os.path.exists(qpath):
            with open(qpath, encoding="utf-8") as f:
                self.retriever = Retriever(json.load(f))

    def ask_stream(self, question):
        # Yields the answer as it is being written (used by the Stop button).
        nq = normalize(question)
        if self.retriever is not None:
            sim, nearest_is_unknown = self.retriever.best(nq)
            if nearest_is_unknown or sim < self.min_sim:
                yield self.unknown
                return
        for text, conf, done in generate_stream(self.model, self.tok, f"Q: {nq}\nA: ", self.device):
            if done and (not text.strip() or conf < self.threshold):
                text = self.unknown
            yield text

    def ask(self, question, guard=True, with_conf=False):
        nq = normalize(question)
        if guard and self.retriever is not None:
            sim, nearest_is_unknown = self.retriever.best(nq)
            if nearest_is_unknown or sim < self.min_sim:
                return (self.unknown, 0.0) if with_conf else self.unknown
        ans, conf = generate(self.model, self.tok, f"Q: {nq}\nA: ", self.device)
        if guard and (not ans.strip() or conf < self.threshold):
            ans = self.unknown
        return (ans, conf) if with_conf else ans

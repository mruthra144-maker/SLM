# PersonaCore-SLM web app: Christmas theme, dark-blue to light-blue background, falling snowflakes,
# white labels, black answer text, red Send / Stop / Clear buttons, lights, trees and gifts.
# Run:  python app.py   then open http://127.0.0.1:7860
import os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gradio as gr
from persona_model import PersonaCore

bot = PersonaCore(HERE)

# ---------------- snowflakes (pure CSS animation, no JavaScript) ----------------
random.seed(7)
flakes = []
for i in range(60):
    left = random.uniform(0, 100)            # % from left
    size = random.uniform(10, 26)            # px
    dur = random.uniform(8, 18)              # seconds to fall
    delay = random.uniform(-18, 0)           # negative = already falling at start
    drift = random.uniform(-40, 40)          # px sideways
    op = random.uniform(0.45, 0.95)
    flakes.append(
        f'<span class="flake" style="left:{left:.1f}%;font-size:{size:.0f}px;opacity:{op:.2f};'
        f'animation-duration:{dur:.1f}s,{random.uniform(3, 6):.1f}s;animation-delay:{delay:.1f}s,{random.uniform(-6, 0):.1f}s;'
        f'--drift:{drift:.0f}px">&#10052;</span>'
    )

# ---------------- Christmas decorations (pure HTML + CSS) ----------------
COLORS = ["#ff2d2d", "#ffd23f", "#2ecc71", "#3da5ff", "#ff7bd5"]
bulbs = "".join(
    f'<span class="bulb" style="background:{COLORS[i % len(COLORS)]};color:{COLORS[i % len(COLORS)]};'
    f'animation-delay:{(i % 7) * 0.23:.2f}s;animation-duration:{1.1 + (i % 5) * 0.25:.2f}s"></span>'
    for i in range(36)
)
LIGHTS_HTML = f'<div class="lights" aria-hidden="true"><div class="wire"></div>{bulbs}</div>'
GROUND_HTML = (
    '<div class="ground" aria-hidden="true">'
    '<div class="scene">&#127876; &#9731;&#65039; &#127873; &#127877; &#127876; &#127873; &#9731;&#65039; &#127876; &#128276; &#127873; &#127877; &#127876;</div>'
    '<div class="mound"></div></div>'
)
SNOW_HTML = LIGHTS_HTML + '<div class="snow" aria-hidden="true">' + "".join(flakes) + "</div>" + GROUND_HTML

CSS = """
/* ---- background: dark blue (top) blending into light blue (bottom) ---- */
html, body, gradio-app, .gradio-container, .main, .app {
    background: linear-gradient(to bottom, #040d2e 0%, #0b2a6f 35%, #2f6fc4 65%, #9fd8ff 100%) !important;
    background-attachment: fixed !important;
    min-height: 100vh;
}
.gradio-container { max-width: 900px !important; margin: 0 auto !important; position: relative; z-index: 1; }

/* ---- Christmas lights along the top ---- */
.lights { position: fixed; top: 0; left: 0; right: 0; height: 46px; display: flex; justify-content: space-around;
          align-items: flex-start; padding: 0 6px; pointer-events: none; z-index: 2; }
.lights .wire { position: absolute; top: 4px; left: 0; right: 0; height: 14px; border-bottom: 2px solid #1b3a1b; border-radius: 0 0 50% 50% / 0 0 100% 100%; }
.bulb { position: relative; top: 10px; width: 12px; height: 18px; border-radius: 50% 50% 50% 50% / 60% 60% 40% 40%;
        box-shadow: 0 0 10px 3px currentColor; animation-name: twinkle; animation-iteration-count: infinite; animation-direction: alternate; }
@keyframes twinkle { from { opacity: 1; transform: scale(1); } to { opacity: .35; transform: scale(.85); } }

/* ---- snowy ground with trees and gifts at the bottom ---- */
.ground { position: fixed; left: 0; right: 0; bottom: 0; height: 90px; pointer-events: none; z-index: 0; }
.ground .mound { position: absolute; left: -5%; right: -5%; bottom: -40px; height: 90px; background: #ffffff;
                 border-radius: 50% 50% 0 0 / 100% 100% 0 0; box-shadow: 0 -4px 18px rgba(255,255,255,.6); }
.ground .scene { position: absolute; left: 0; right: 0; bottom: 28px; text-align: center; font-size: 38px; letter-spacing: 14px; z-index: 1; white-space: nowrap; overflow: hidden; }

/* ---- snow ---- */
.snow { position: fixed; inset: 0; pointer-events: none; overflow: hidden; z-index: 0; }
.flake { position: absolute; top: -40px; color: #ffffff; text-shadow: 0 0 6px rgba(255,255,255,.8);
         animation-name: fall, sway; animation-timing-function: linear, ease-in-out;
         animation-iteration-count: infinite, infinite; }
@keyframes fall { to { top: 105vh; } }
@keyframes sway { 0%, 100% { transform: translateX(0); } 50% { transform: translateX(var(--drift)); } }

/* ---- all text and labels white ---- */
.gradio-container, .gradio-container p, .gradio-container h1, .gradio-container h2,
.gradio-container span, .gradio-container label, .gradio-container .prose,
.gradio-container .prose * { color: #ffffff !important; }
.gradio-container h1 { text-shadow: 0 2px 8px rgba(0,0,0,.35); }

/* ---- blocks transparent so the background shows ---- */
.gradio-container .block, .gradio-container .form, .gradio-container .panel { background: transparent !important; border: none !important; box-shadow: none !important; }

/* ---- text boxes: white box, BLACK text ---- */
.gradio-container textarea, .gradio-container input[type="text"] {
    background: #ffffff !important; color: #000000 !important; -webkit-text-fill-color: #000000 !important;
    border: 3px solid #2ecc71 !important; border-radius: 10px !important; font-size: 16px !important;
}
.gradio-container textarea::placeholder { color: #555555 !important; -webkit-text-fill-color: #555555 !important; }
.gradio-container textarea:disabled { opacity: 1 !important; color: #000000 !important; -webkit-text-fill-color: #000000 !important; }

/* ---- red buttons: Send, Stop, Clear ---- */
.gradio-container button.redbtn {
    background: #d90429 !important; background-image: none !important; color: #ffffff !important;
    border: none !important; font-weight: 700 !important; border-radius: 10px !important;
}
.gradio-container button.redbtn:hover { background: #ef233c !important; }
.gradio-container button.redbtn * { color: #ffffff !important; }

/* ---- example questions: white chips with black text ---- */
.gradio-container .examples button, .gradio-container .gallery-item, .gradio-container table.table td,
.gradio-container .examples-table td { background: #ffffff !important; color: #000000 !important; border-radius: 8px !important; }
.gradio-container .examples button *, .gradio-container .gallery-item *, .gradio-container table.table td * { color: #000000 !important; }
/* "Examples" heading in white */
.gradio-container div.label, .gradio-container div.label * { color: #ffffff !important; opacity: 1 !important; }
footer { visibility: hidden; }
"""


def respond(question):
    if not question or not question.strip():
        yield "Please type a question."
        return
    try:
        if hasattr(bot, "ask_stream"):          # newest model files: answer appears gradually (Stop works)
            for partial in bot.ask_stream(question):
                yield partial
        else:                                   # older model files from an earlier Colab run
            yield bot.ask(question)
    except Exception as e:                      # show the real problem instead of a blank "Error"
        import traceback
        traceback.print_exc()
        yield f"Sorry, something went wrong: {type(e).__name__}: {e}"


with gr.Blocks(title="PersonaCore-SLM") as demo:
    gr.HTML(SNOW_HTML)
    gr.Markdown("# \U0001F384 PersonaCore-SLM \U0001F384\n**Merry Christmas! \U0001F385** A small language model trained from scratch to answer questions about M. Ruthra.")
    question = gr.Textbox(label="Ask about Ruthra", lines=2, placeholder="e.g. What is my favourite colour?")
    with gr.Row():
        send_btn = gr.Button("Send", elem_classes="redbtn")
        stop_btn = gr.Button("Stop", elem_classes="redbtn")
        clear_btn = gr.Button("Clear", elem_classes="redbtn")
    answer = gr.Textbox(label="PersonaCore-SLM answer", lines=6)
    gr.Examples(
        ["What is your name?", "Where does Ruthra study?", "What projects has she built?", "What is my favourite colour?"],
        inputs=question,
    )
    ev1 = send_btn.click(respond, question, answer)
    ev2 = question.submit(respond, question, answer)
    stop_btn.click(None, None, None, cancels=[ev1, ev2])
    clear_btn.click(lambda: ("", ""), None, [question, answer])

def launch(**kwargs):
    # Works with old and new Gradio versions. Colab: app.launch()   Laptop: python app.py
    try:
        demo.queue().launch(css=CSS, theme=gr.themes.Base(), **kwargs)      # Gradio 6.x
    except TypeError:
        demo.css = CSS                                                       # Gradio 4.x / 5.x
        demo.queue().launch(**kwargs)


if __name__ == "__main__":
    launch(server_name="127.0.0.1", server_port=7860)

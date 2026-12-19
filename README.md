# PersonaCore-SLM

A small GPT-style language model (about 11M parameters), built and trained from scratch, that answers questions about M. Ruthra.

## Run on your laptop (Windows / Mac / Linux)
1. Unzip this folder and open a terminal inside it.
2. (Optional) python -m venv venv, then activate it.
3. pip install -r requirements.txt
4. Terminal chat:  python chat.py
5. Web UI:         python app.py   then open http://127.0.0.1:7860

It runs on CPU. A GPU is not needed for answering questions.
In the web UI, the Stop button cancels an answer that is being written.
The page has a dark-blue to light-blue background with falling snow and a light drizzle.

## Files
- model.pt: trained weights
- tokenizer.json: character tokenizer
- config.json: model settings (including the "I don't know" thresholds)
- questions.json: the training questions, used to spot questions outside your data
- persona_model.py: tokenizer, GPT model and the PersonaCore class

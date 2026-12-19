# Terminal chat:  python chat.py
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from persona_model import PersonaCore

bot = PersonaCore(HERE)
print("PersonaCore-SLM ready. Ask about Ruthra. Type 'exit' to quit.\n")
while True:
    try:
        q = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if q.lower() in {"exit", "quit", "q"}:
        break
    if q:
        print("PersonaCore:", bot.ask(q), "\n")

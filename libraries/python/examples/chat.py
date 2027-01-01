"""python chat.py model.atse "Why is the sky blue?" """
import sys

from atse_engine import Model

question = sys.argv[2] if len(sys.argv) > 2 else "Why is the sky blue?"
with Model(sys.argv[1]) as model:
    answer = model.send(messages=[{"role": "user", "content": question}], max_tokens=500, thinking=False)
    for piece in answer:
        if piece.kind == "text":
            print(piece.text, end="", flush=True)
    print("\n", answer.result)

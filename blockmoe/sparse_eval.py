# -*- coding: utf-8 -*-
"""Eval SparseMoE checkpoint: fact QA + generative samples (creativity proxy)."""
import json, os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sparse_main import SparseMoE

FACTS = [
    ("What is the chemical symbol for tungsten?", ["W"], True),
    ("In what year was Wikipedia first launched?", ["2001"], False),
    ("What is the chemical symbol for gold?", ["Au"], True),
    ("What is the atomic number of gold?", ["79"], False),
    ("Which programming language was created by Guido van Rossum?", ["Python"], False),
    ("What is the capital city of Australia?", ["Canberra"], False),
    ("What does HTTP status code 418 mean?", ["teapot"], False),
    ("What is the largest planet in our solar system by mass?", ["Jupiter"], False),
]
PROMPTS = ["def is_even(n):", "The Roman Empire fell because",
           "Q: What is a variable in Python?\nA:", "A black hole is"]


@torch.no_grad()
def gen(m, prompt, mn=40):
    ml = m.pos.num_embeddings
    raw = [b + 1 for b in prompt.encode()]
    ids = raw[:ml // 2]
    for _ in range(mn):
        x = torch.tensor([ids[-ml:]])
        n = int(m(x)[0, -1].argmax())
        if n == 0 or len(ids) >= ml: break
        ids.append(n)
    return bytes(max(0, b - 1) for b in ids[len(raw[:ml // 2]):]).decode("utf-8", "replace")


def ok(out, ans, word):
    import re
    o = out.lower()
    return any((re.search(r"\b%s\b" % re.escape(a.lower()), o) if word else a.lower() in o) for a in ans)


def main():
    ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "sparse_cap_ckpt.pt"),
                    map_location="cpu")
    sd = ck["model"]
    ff, d, nb = sd["W1"].shape[1], sd["W2"].shape[1], sd["W1"].shape[0]
    seq = sd["pos.weight"].shape[0]
    m = SparseMoE(257, d, ff, nb, 1, seq)
    m.load_state_dict(sd); m.eval()
    hit = 0
    for q, a, w in FACTS:
        o = gen(m, "Q: %s\nA:" % q); h = ok(o, a, w); hit += h
        print("[%s] %s | %r" % ("OK" if h else "no", q[:42], o[:50]), flush=True)
    print("FACT ACC %d/%d" % (hit, len(FACTS)), flush=True)
    for p in PROMPTS:
        print(">>> %r\n    %r" % (p, gen(m, p)[:80]), flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""External-only eval for FineMoE: unseen facts + creative continuations."""
import os, sys, re
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fine_moe import FineMoE
from sparse_eval import FACTS, PROMPTS


@torch.no_grad()
def gen(m, prompt, mn=40):
    ml = m.pos.num_embeddings
    raw = [b + 1 for b in prompt.encode()]
    ids = raw[:ml // 2]
    for _ in range(mn):
        x = torch.tensor([ids[-ml:]])
        n = int(m(x)[0, -1].argmax())
        if n == 0 or n == 258 or len(ids) >= ml: break
        ids.append(n)
    return bytes(max(0, b - 1) for b in ids[len(raw[:ml // 2]):]).decode("utf-8", "replace")


def ok(out, ans, word):
    o = out.lower()
    return any((re.search(r"\b%s\b" % re.escape(a.lower()), o) if word else a.lower() in o) for a in ans)


def main():
    ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "fine_ckpt.pt"),
                    map_location="cpu")
    sd = ck["model"]
    ff, d, nb = sd["W1"].shape[1], sd["W2"].shape[1], sd["W1"].shape[0]
    seq = sd["pos.weight"].shape[0]
    m = FineMoE(259, d, ff, nb, 1, seq, "gather")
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

# -*- coding: utf-8 -*-
"""Track generative ability (creativity proxy) of a checkpoint over time.
Loads a BlockMoE ckpt and prints continuations for fixed heldout prompts.
Run each training round -> compare samples as data grows.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsmodel import BlockMoE

PROMPTS = ["def is_even(n):", "The Roman Empire fell because",
           "Q: What is a variable in Python?\nA:", "A black hole is"]


@torch.no_grad()
def gen(model, prompt, mn=48):
    ml = model.pos.num_embeddings
    raw = [b + 1 for b in prompt.encode()]
    ids = raw[: ml // 2]
    for _ in range(mn):
        x = torch.tensor([ids[-ml:]])
        n = int(model(x)[0, -1].argmax())
        if n == 0:
            break
        ids.append(n)
    return bytes(max(0, b - 1) for b in ids[len(raw[: ml // 2]):]).decode("utf-8", "replace")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "fast_cap_ckpt.pt"
    ck = torch.load(path, map_location="cpu")
    sd = ck["model"]
    d = sd["blocks.0.net.0.weight"].shape[1]
    ff = sd["blocks.0.net.0.weight"].shape[0]
    nb = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    ml = sd["pos.weight"].shape[0]
    m = BlockMoE(257, d=d, ff=ff, n_blocks=nb, top_k=1, maxlen=ml)
    m.load_state_dict(sd)
    m.eval()
    out = {"d": d, "blocks": nb, "samples": {}}
    for p in PROMPTS:
        s = gen(m, p)
        out["samples"][p] = s
        print(">>> %r\n    %r" % (p, s), flush=True)
    json.dump(out, open(os.path.join(HERE, "gen_eval.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

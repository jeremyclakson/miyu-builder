# -*- coding: utf-8 -*-
"""Measure current generative ability (creativity proxy) honestly.

Train the byte model on the diverse real corpus, then generate continuations
from prompts it never saw. Output quality is the honest creativity measure.
"""
import json
import os
import sys
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsmodel import BlockMoE
from train import encode_pairs


def load_items():
    items = []
    for name in ("seed_all.jsonl", "seed_bulk.jsonl"):
        p = os.path.join(HERE, name)
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8-sig"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("prompt") and r.get("response"):
                items.append((r["prompt"], r["response"]))
    return items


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
    torch.set_num_threads(4)
    torch.manual_seed(0)
    items = load_items()
    print("items", len(items), flush=True)
    X, Y = encode_pairs(items, 192)
    m = BlockMoE(257, d=192, ff=384, n_blocks=4, top_k=1, maxlen=192)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    m.train()
    t0 = time.time()
    for s in range(150):
        i = torch.randint(0, X.shape[0], (16,))
        lg = m(X[i]); loss = crit(lg.reshape(-1, 257), Y[i].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    print("trained %.0fs loss %.4f" % (time.time() - t0, loss.item()), flush=True)
    m.eval()
    prompts = ["def is_even(n):", "The Roman Empire fell because",
               "Q: What is a variable in Python?\nA:", "A black hole is"]
    for p in prompts:
        print("\n>>> %r" % p, flush=True)
        print("   ", repr(gen(m, p)))


if __name__ == "__main__":
    main()

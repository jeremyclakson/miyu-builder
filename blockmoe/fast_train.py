# -*- coding: utf-8 -*-
"""Kern custom training loop (based on torch_br ops, our own scheduling).

Implements the execution plan:
  1. fixed-length packing (no variable-shape kernel recompile)
  2. block-resident dense/scattered forward
  3. our OWN Adam (torch ops, manual state) + gradient step
  4. large batch to fill the GPU
  5. resumable checkpoint

Our model only -- no external pretrained weights.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def build_vocab():
    return 257


def encode_pairs(items, seqlen):
    """Pack (prompt, response) pairs into fixed-length blocks.
    Loss masked on prompt. Multiple pairs packed into one seq if short."""
    rows = []
    for prompt, resp in items:
        p = [b + 1 for b in prompt.encode("utf-8")]
        r = [b + 1 for b in resp.encode("utf-8")]
        rows.append((p, r))
    X, Y = [], []
    for p, r in rows:
        maxp = max(1, seqlen // 2)
        p = p[:maxp]
        ids = (p + r)[:seqlen]
        ids = ids + [0] * (seqlen - len(ids))
        lab = ids[1:] + [0]
        lab = lab[:seqlen]
        for i in range(min(len(p) - 1, seqlen)):
            lab[i] = 0
        X.append(ids); Y.append(lab)
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def load_data(paths):
    items = []
    for path in paths.split(","):
        path = path.strip()
        if not path or not os.path.exists(path):
            continue
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                r = json.loads(line)
                if r.get("prompt") and r.get("response"):
                    items.append((r["prompt"], r["response"]))
    return items


class OurAdam:
    """Our own Adam: torch ops for math, we own the step/moment state."""
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def step(self):
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        with torch.no_grad():
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue
                g = p.grad
                self.m[i].mul_(self.b1).add_(g, alpha=1 - self.b1)
                self.v[i].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                mhat = self.m[i] / bc1
                vhat = self.v[i] / bc2
                p.addcdiv_(mhat, vhat.sqrt_().add_(self.eps), value=-self.lr)

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad = None

    def state_dict(self):
        return {"m": self.m, "v": self.v, "t": self.t,
                "lr": self.lr, "b1": self.b1, "b2": self.b2}

    def load_state_dict(self, sd):
        self.m = sd["m"]; self.v = sd["v"]; self.t = sd["t"]
        self.lr = sd.get("lr", self.lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "seed_qa.jsonl"))
    ap.add_argument("--dense", action="store_true")  # benchmark showed scatter is faster; keep off
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--seqlen", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "fast_ckpt.pt"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="privateuseone")
    a = ap.parse_args()

    if a.device != "cpu":
        import torch_br  # noqa: F401
    # thread sweet spot: 128-core box is SLOWER with all threads (contention).
    # measured: nt=16 -> 0.594s, nt=64 -> 2.27s for the same model.
    import os as _os
    torch.set_num_threads(min(16, _os.cpu_count() or 4))
    dev = torch.device(a.device)
    print("device", dev, "dense" if a.dense else "scatter", flush=True)

    items = load_data(a.data)
    X, Y = encode_pairs(items, a.seqlen)
    X, Y = X.to(dev), Y.to(dev)
    print("data", len(items), "seqlen", a.seqlen, "batch", a.batch, flush=True)

    if a.dense:
        from dense_model import DenseBlockMoE
        model = DenseBlockMoE(257, d=a.d, ff=a.ff, n_blocks=a.blocks, maxlen=a.seqlen).to(dev)
    else:
        from bsmodel import BlockMoE
        model = BlockMoE(257, d=a.d, ff=a.ff, n_blocks=a.blocks, top_k=1, maxlen=a.seqlen).to(dev)
    opt = OurAdam(model.parameters(), lr=a.lr)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)

    start = 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        sd = ck.get("opt")
        if sd:
            opt.m = [torch.zeros_like(p) for p in opt.params]
            opt.v = [torch.zeros_like(p) for p in opt.params]
            opt.m = [m.to(dev) for m in sd["m"]]
            opt.v = [v.to(dev) for v in sd["v"]]
            opt.t = sd["t"]
        start = ck.get("step", 0)
        print("resumed step", start, flush=True)

    crit = nn.CrossEntropyLoss(ignore_index=0)
    model.train()
    t0 = time.time()
    for s in range(start, start + a.steps):
        idx = torch.randint(0, X.shape[0], (min(a.batch, X.shape[0]),))
        xb, yb = X[idx], Y[idx]
        logits = model(xb)
        loss = crit(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if s % a.log_every == 0:
            print("step %d loss %.4f (%.0fs)" % (s, loss.item(), time.time()-t0), flush=True)

    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                "opt": {"m": [m.cpu() for m in opt.m], "v": [v.cpu() for v in opt.v], "t": opt.t},
                "step": start + a.steps}, a.ckpt)
    print("saved", a.ckpt, "elapsed %.0fs" % (time.time()-t0), flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Stage-1 pure pretraining on the FINE-GRAINED sparse backbone.

Same total params (~114M), ~8x less per-token compute (192 small experts,
top_k=1), ~4x faster measured. Fresh checkpoint (no inherited contamination),
physically isolated heldout, EOS trained, aux load-balancing. No memory slots,
no test-time hacks -- pure pretraining to learn language first.
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
from fine_moe import FineMoE
from sparse_main import (load_items, encode_pairs, split_heldout,
                         OurAdam, heldout_loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "filtered.jsonl"))
    ap.add_argument("--heldout", default=os.path.join(HERE, "heldout_fixed.jsonl"))
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--ff", type=int, default=768)
    ap.add_argument("--blocks", type=int, default=192)
    ap.add_argument("--seqlen", type=int, default=192)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--aux", type=float, default=0.05)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "fine_ckpt.pt"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    if a.device != "cpu":
        import torch_br  # noqa: F401
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    dev = torch.device(a.device)
    print("device", dev, "FINE-GRAINED pretraining", flush=True)

    items = load_items(a.data)
    if os.path.exists(a.heldout) and os.path.getsize(a.heldout) > 100:
        ho = load_items(a.heldout)
        h_keys = set()
        for p, r in ho:
            h_keys.add((p.strip(), r[:120].strip()))
        tr = [(p, r) for p, r in items
              if (p.strip(), r[:120].strip()) not in h_keys]
        print("FIXED heldout %d (fingerprint-excluded from train)" % len(ho), flush=True)
    else:
        tr, ho = split_heldout(items)
    X, Y = encode_pairs(tr, a.seqlen)
    Xh, Yh = encode_pairs(ho, a.seqlen)
    X, Y, Xh, Yh = X.to(dev), Y.to(dev), Xh.to(dev), Yh.to(dev)
    print("items %d train %d heldout %d" % (len(items), X.shape[0], Xh.shape[0]), flush=True)

    m = FineMoE(259, a.d, a.ff, a.blocks, 1, a.seqlen, "gather").to(dev)
    start = 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location="cpu")
        sd = ck["model"]
        try:
            m.load_state_dict(sd)
            start = ck.get("step", 0)
            print("RESUMED step", start, flush=True)
        except RuntimeError:
            # vocab grew 257 -> 259: migrate emb/head rows, keep everything else
            own = m.state_dict()
            for k, v in sd.items():
                if k in own and own[k].shape == v.shape:
                    own[k].copy_(v)
                elif k in ("emb.weight", "head.weight") and own[k].shape[0] == v.shape[0] + 2:
                    own[k][:v.shape[0]].copy_(v)
            m.load_state_dict(own)
            print("MIGRATED ckpt vocab 257->259 (weights preserved)", flush=True)
    opt = OurAdam(m.parameters(), lr=a.lr)
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    print("params %.1fM | active/token %.2fM" %
          (sum(p.numel() for p in m.parameters())/1e6, 2*a.ff*a.d/1e6), flush=True)
    hl0 = heldout_loss(m, Xh, Yh, crit)
    print("HELDOUT_BEFORE %.4f" % hl0, flush=True)

    m.train(); t0 = time.time()
    for s in range(start, start + a.steps):
        idx = torch.randint(0, X.shape[0], (min(a.batch, X.shape[0]),))
        lg, aux = m(X[idx], return_aux=True)
        loss = crit(lg.reshape(-1, 259), Y[idx].reshape(-1)) + a.aux * aux
        opt.zero_grad(); loss.backward(); opt.step()
        if s % a.log_every == 0:
            print("step %d loss %.4f aux %.3f (%.0fs)" % (s, loss.item(), aux.item(), time.time()-t0), flush=True)

    hl = heldout_loss(m, Xh, Yh, crit)
    print("HELDOUT_AFTER %.4f (delta %+.4f)" % (hl, hl - hl0), flush=True)
    with torch.no_grad():
        h = m.inp(m.emb(X[:64]) + m.pos(torch.arange(a.seqlen, device=dev)[None, :]))
        used = len(set(m.router(h.mean(1)).argmax(-1).tolist()))
        print("ACTIVE_EXPERTS %d/%d" % (used, a.blocks), flush=True)
    torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()},
                "step": start + a.steps}, a.ckpt)
    print("saved", a.ckpt, "elapsed %.0fs" % (time.time()-t0), flush=True)


if __name__ == "__main__":
    main()

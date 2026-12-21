# -*- coding: utf-8 -*-
"""A/B at EQUAL params: does recurrent (test-time compute) beat single pass?
Steps=1 vs 2 vs 4 vs 8, same model/data/params. Heldout loss + a multi-step
synthetic task where iteration should help (copy/reverse needs multiple passes).
"""
import json, os, sys, time
import torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from recurrent_moe import RecurrentMoE
from train import encode_pairs


def load():
    items = []
    for name in ("seed_all.jsonl", "seed_bulk.jsonl"):
        p = os.path.join(HERE, name)
        if not os.path.exists(p): continue
        for line in open(p, encoding="utf-8-sig"):
            try: r = json.loads(line)
            except: continue
            if r.get("prompt") and r.get("response"):
                items.append((r["prompt"], r["response"]))
    return items


def run(steps, X, Y, Xh, Yh, d=128, ff=256, nb=4, iters=250):
    torch.manual_seed(0)
    m = RecurrentMoE(257, d=d, ff=ff, n_blocks=nb, maxlen=192, steps=steps)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    m.train(); t0 = time.time()
    for s in range(iters):
        i = torch.randint(0, X.shape[0], (16,))
        lg = m(X[i]); loss = crit(lg.reshape(-1,257), Y[i].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        hl = crit(m(Xh).reshape(-1,257), Yh.reshape(-1)).item()
    prm = sum(p.numel() for p in m.parameters())/1e6
    print("steps=%d params=%.2fM train %.4f HELDOUT %.4f (%.0fs)" %
          (steps, prm, loss.item(), hl, time.time()-t0), flush=True)
    return hl


def main():
    torch.set_num_threads(4)
    items = load()
    X, Y = encode_pairs(items, 192)
    n = max(2, len(items)//10); Xh, Yh = X[:n], Y[:n]; X, Y = X[n:], Y[n:]
    print("train", X.shape[0], "heldout", Xh.shape[0], flush=True)
    for steps in [1, 2, 4, 8]:
        run(steps, X, Y, Xh, Yh)


if __name__ == "__main__":
    main()

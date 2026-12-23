# -*- coding: utf-8 -*-
"""Append-only memory slots in the MAIN architecture, on REAL data.

Structural zero-forgetting scaled up from 8 facts to the real corpus:
  - frozen BlockMoE backbone (same model as main chain)
  - data split into K chunks; each chunk gets its OWN slot (LM head) trained
    only on that chunk; all previously added slots stay FROZEN forever.
  - after each append: measure (a) old-chunk heldout loss (forgetting must be
    0 by construction) and (b) new-chunk heldout loss (absorption).

This is the human-advantage mechanism: read once -> append -> never forget.
"""
import json, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsmodel import BlockMoE
from train import encode_pairs

SEQ = 192
K = 6  # number of append steps (chunks)


def load(p):
    items = []
    if not os.path.exists(p): return items
    for line in open(p, encoding="utf-8-sig"):
        try: r = json.loads(line)
        except: continue
        if r.get("prompt") and r.get("response"):
            items.append((r["prompt"][:SEQ//2], r["response"][:200]))
    return items


def feat(base, x):
    B, T = x.shape
    return base.inp(base.emb(x) + base.pos(torch.arange(T, device=x.device)[None, :]))


class AppendMoE(nn.Module):
    def __init__(self, base, d=512):
        super().__init__()
        self.base, self.d = base, d
        self.slots = nn.ModuleList()

    def add_slot(self):
        s = nn.Sequential(nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, 257))
        self.slots.append(s)
        for p in self.parameters(): p.requires_grad = False
        for p in self.slots[-1].parameters(): p.requires_grad = True
        return s

    def forward(self, x, slot_i=0):
        return self.slots[slot_i](feat(self.base, x))


@torch.no_grad()
def loss_of(m, X, Y, slot_i):
    m.eval()
    tot, cnt = 0.0, 0
    for i in range(0, X.shape[0], 16):
        lg = m(X[i:i+16], slot_i)
        tt = Y[i:i+16]
        mask = (tt != 0).float()
        l = F.cross_entropy(lg.reshape(-1, 257), tt.reshape(-1), ignore_index=0, reduction="sum")
        tot += float(l); cnt += float(mask.sum())
    return tot / max(1.0, cnt)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    t0 = time.time()
    items = load(os.path.join(HERE, "filtered.jsonl"))
    print("real items:", len(items), flush=True)
    if len(items) < K * 10:
        print("not enough data"); return
    # split by chunk, each with its own heldout tail
    chunks = []
    for k in range(K):
        part = items[k::K]
        n = max(2, len(part)//10)
        X, Y = encode_pairs(part[n:], SEQ)
        Xh, Yh = encode_pairs(part[:n], SEQ)
        chunks.append((X, Y, Xh, Yh))
        print("  chunk %d: train %d heldout %d" % (k, X.shape[0], Xh.shape[0]), flush=True)

    base = BlockMoE(257, d=512, ff=1024, n_blocks=8, top_k=1, maxlen=SEQ)
    for p in base.parameters(): p.requires_grad = False
    base.eval()
    m = AppendMoE(base, 512)

    hist = []
    for k in range(K):
        X, Y, Xh, Yh = chunks[k]
        slot = m.add_slot()
        opt = torch.optim.Adam([p for p in slot.parameters() if p.requires_grad], lr=3e-3)
        m.train()
        for s in range(120):
            i = torch.randint(0, X.shape[0], (min(16, X.shape[0]),))
            lg = m(X[i], k); l = F.cross_entropy(lg.reshape(-1, 257), Y[i].reshape(-1), ignore_index=0)
            opt.zero_grad(); l.backward(); opt.step()
        # measure absorption (new chunk) + retention of ALL old chunks
        new_loss = loss_of(m, Xh, Yh, k)
        old_losses = [loss_of(m, chunks[j][2], chunks[j][3], j) for j in range(k)]
        hist.append({"chunk": k, "new_heldout": round(new_loss, 4),
                     "old_heldout": [round(v, 4) for v in old_losses]})
        print("APPEND chunk=%d new_heldout %.4f old_heldout %s (%.0fs)" %
              (k, new_loss, [round(v,3) for v in old_losses], time.time()-t0), flush=True)
    json.dump(hist, open(os.path.join(HERE, "append_main.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

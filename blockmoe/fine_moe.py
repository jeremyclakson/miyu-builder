# -*- coding: utf-8 -*-
"""Fine-grained sparse MoE: speed + capability from ARCHITECTURE, not hacks.

Instead of 24 big experts (ff=3072,d=768, ~4.7M active params/token), use many
SMALL experts (e.g. 192 x ff=768,d=384, ~0.59M active params/token) at the SAME
total parameter count -> ~8x less per-token compute, more specialized experts,
less expert collapse. Two dispatch modes for A/B:
  - 'gather': W1[e] per sequence + one batched matmul (no sync, fast on Biren)
  - 'group' : group sequences by expert, ONE matmul per distinct expert,
              avoids reading the same expert weight B times (fast on CPU)
"""
import argparse
import hashlib
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


class FineMoE(nn.Module):
    def __init__(self, vocab=257, d=384, ff=768, n_blocks=192, top_k=1,
                 maxlen=192, dispatch="gather"):
        super().__init__()
        self.d, self.ff, self.nb, self.top_k = d, ff, n_blocks, top_k
        self.dispatch = dispatch
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(maxlen, d)
        self.inp = nn.Linear(d, d)
        self.router = nn.Linear(d, n_blocks)
        self.W1 = nn.Parameter(torch.empty(n_blocks, ff, d))
        self.b1 = nn.Parameter(torch.zeros(n_blocks, ff))
        self.W2 = nn.Parameter(torch.empty(n_blocks, d, ff))
        self.b2 = nn.Parameter(torch.zeros(n_blocks, d))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        with torch.no_grad():
            for i in range(n_blocks):
                nn.init.kaiming_uniform_(self.W1[i], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.W2[i], a=math.sqrt(5))

    def _gather(self, h, topv, topi):
        B = h.shape[0]
        out = torch.zeros_like(h)
        for k in range(self.top_k):
            e = topi[:, k]; w = topv[:, k].view(B, 1, 1)
            y = F.gelu(torch.matmul(h, self.W1[e].transpose(1, 2)) + self.b1[e][:, None, :])
            out = out + w * (torch.matmul(y, self.W2[e].transpose(1, 2)) + self.b2[e][:, None, :])
        return out

    def _group(self, h, topv, topi):
        B = h.shape[0]
        e = topi[:, 0].tolist()
        out = torch.zeros_like(h)
        for b in set(e):
            rows = [i for i, x in enumerate(e) if x == b]
            sel = torch.tensor(rows, device=h.device)
            hs = h.index_select(0, sel)
            y = F.gelu(hs @ self.W1[b].transpose(0, 1) + self.b1[b])
            o = y @ self.W2[b].transpose(0, 1) + self.b2[b]
            w = topv[sel, 0].view(-1, 1, 1)
            out.index_copy_(0, sel, w * o)
        return out

    def forward(self, x, return_aux=False):
        B, T = x.shape
        h = self.inp(self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :]))
        probs = torch.softmax(self.router(h.mean(dim=1)), dim=-1)
        topv, topi = probs.topk(self.top_k, dim=-1)
        acc = self._gather(h, topv, topi) if self.dispatch == "gather" else self._group(h, topv, topi)
        logits = self.head(self.ln(h + acc))
        if return_aux:
            load = torch.bincount(topi[:, 0], minlength=self.nb).float() / B
            aux = self.nb * (probs.mean(0) * load).sum()
            return logits, aux
        return logits


def enc_texts(texts, seq):
    X = torch.zeros(len(texts), seq, dtype=torch.long)
    for i, t in enumerate(texts):
        ids = [b + 1 for b in t.encode("utf-8")][:seq]
        X[i, :len(ids)] = torch.tensor(ids)
    return X


def bench(d, ff, nb, dispatch, seq=192, batch=32, reps=6):
    torch.manual_seed(0)
    m = FineMoE(257, d, ff, nb, 1, seq, dispatch)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    x = torch.randint(1, 257, (batch, seq))
    ts = []
    for s in range(reps):
        t0 = time.time()
        lg, aux = m(x, return_aux=True)
        loss = F.cross_entropy(lg.reshape(-1, 257), x.reshape(-1)) + 0.05 * aux
        opt.zero_grad(); loss.backward(); opt.step()
        ts.append(time.time() - t0)
    prm = sum(p.numel() for p in m.parameters()) / 1e6
    act = 2 * ff * d / 1e6
    print("d=%d ff=%d nb=%d %-6s params %.1fM active %.2fM | steady %.3fs/step"
          % (d, ff, nb, dispatch, prm, act, sum(ts[2:]) / (reps - 2)), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    # baseline (current main chain) vs fine-grained (same total params)
    bench(768, 3072, 24, "gather")
    bench(384, 768, 192, "gather")
    bench(384, 768, 192, "group")

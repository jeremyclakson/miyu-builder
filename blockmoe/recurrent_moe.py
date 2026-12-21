# -*- coding: utf-8 -*-
"""Recurrent BlockMoE: the 'different底层' -- shared weights, iterative compute.

Human brain: few parameters, recurrent loops, test-time compute (think longer =
better). Standard Transformer: fixed-depth one pass, huge params.

This model applies the SAME expert blocks repeatedly (weight sharing) for a
configurable number of steps. Parameters stay constant; test-time compute grows
with steps. This is the 'four-two拨千斤' architecture: capability from iteration,
not from parameter count.

Verifiable hypothesis: at equal params/data, recurrent >= single-pass on heldout,
especially on multi-step tasks, and more steps => better.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        return self.net(x)


class RecurrentMoE(nn.Module):
    def __init__(self, vocab, d=192, ff=384, n_blocks=4, maxlen=256, steps=4):
        super().__init__()
        self.d, self.nb, self.steps = d, n_blocks, steps
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(maxlen, d)
        self.router = nn.Linear(d, n_blocks)
        self.blocks = nn.ModuleList([Expert(d, ff) for _ in range(n_blocks)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x, steps=None, return_state=False):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        steps = steps or self.steps
        for _ in range(steps):
            w = torch.softmax(self.router(h.mean(dim=1)), dim=-1)     # B,nb
            acc = torch.zeros_like(h)
            for b in range(self.nb):
                acc = acc + w[:, None, b:b+1] * self.blocks[b](h)     # shared weights reused
            h = h + acc                                              # residual recurrence
        if return_state:
            return self.head(self.ln(h)), h
        return self.head(self.ln(h))


if __name__ == "__main__":
    m = RecurrentMoE(257, d=64, ff=128, n_blocks=4, maxlen=64, steps=4)
    x = torch.randint(1, 257, (3, 32))
    lg = m(x)
    loss = nn.CrossEntropyLoss(ignore_index=0)(lg.reshape(-1, 257), x.reshape(-1))
    loss.backward()
    print("ok", tuple(lg.shape), "loss %.3f" % loss.item(),
          "params", sum(p.numel() for p in m.parameters()),
          "(same params for steps=1 or 4)")

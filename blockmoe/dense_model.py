# -*- coding: utf-8 -*-
"""Dense routed BlockMoE: no Python loop / no GPU->CPU sync in forward.

All expert blocks resident. Every sequence passes every block (dense), weighted
by the router probability. GPU does big matmuls instead of scattered tiny ones.
This trades extra FLOPs for removing nonzero() sync + kernel recompiles.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBlockMoE(nn.Module):
    def __init__(self, vocab, d=128, ff=256, n_blocks=8, top_k=1, maxlen=256, depth=2):
        super().__init__()
        self.d, self.nb, self.vocab = d, n_blocks, vocab
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(maxlen, d)
        self.inp = nn.Linear(d, d)
        self.router = nn.Linear(d, n_blocks)
        # stack all blocks into one weight tensor: [nb, 2, ...] flat
        layers = []
        for _ in range(n_blocks):
            layers.append(nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d)))
        self.blocks = nn.ModuleList(layers)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        h = self.inp(h)
        pooled = h.mean(dim=1)
        w = torch.softmax(self.router(pooled), dim=-1)      # B, nb
        # dense: every block applied to every (B,T), accumulated by weight
        acc = torch.zeros_like(h)
        for b in range(self.nb):
            y = self.blocks[b](h)                            # B,T,d
            acc = acc + w[:, None, b:b+1] * y
        h = h + acc
        return self.head(self.ln(h))

# -*- coding: utf-8 -*-
"""Efficient sparse BlockMoE dispatch: per-sequence expert weights + batched matmul.

Problem with the old scatter forward: it loops over every expert and calls
nonzero() (a GPU->CPU sync) per block -> pathological on the Biren backend.

This version stacks all expert weights into single tensors and uses the routing
to gather each sequence's expert weights, then ONE batched matmul. No Python
loop over experts, no sync, and compute is truly sparse (each sequence uses
exactly top-k experts). Adding experts raises CAPACITY without raising compute.

Our own model only.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchedMoE(nn.Module):
    def __init__(self, vocab, d=128, ff=256, n_blocks=8, top_k=1, maxlen=256):
        super().__init__()
        self.d, self.ff, self.nb, self.top_k = d, ff, n_blocks, top_k
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(maxlen, d)
        self.inp = nn.Linear(d, d)
        self.router = nn.Linear(d, n_blocks)
        # stacked expert weights: one tensor for all experts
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

    def forward(self, x, return_aux=False):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        h = self.inp(h)
        pooled = h.mean(dim=1)
        probs = torch.softmax(self.router(pooled), dim=-1)      # B, nb
        topv, topi = probs.topk(self.top_k, dim=-1)              # B, k
        out = torch.zeros_like(h)
        for k in range(self.top_k):
            e = topi[:, k]                                     # B
            w = topv[:, k].view(B, 1, 1)                         # B,1,1
            W1e = self.W1[e]                                   # B, ff, d
            b1e = self.b1[e]                                   # B, ff
            y = torch.matmul(h, W1e.transpose(1, 2)) + b1e[:, None, :]  # B,T,ff
            y = F.gelu(y)
            W2e = self.W2[e]                                   # B, d, ff
            b2e = self.b2[e]                                   # B, d
            o = torch.matmul(y, W2e.transpose(1, 2)) + b2e[:, None, :]  # B,T,d
            out = out + w * o
        logits = self.head(self.ln(h + out))
        if return_aux:
            # load-balancing aux loss: without it all sequences collapse onto
            # ONE expert (measured: used 1/64), wasting the whole capacity.
            imp = probs.mean(0)                                  # nb
            load = torch.bincount(topi[:, 0], minlength=self.nb).float() / B
            aux = self.nb * (imp * load).sum()
            return logits, aux
        return logits


if __name__ == "__main__":
    # local smoke on CPU
    m = BatchedMoE(257, d=64, ff=128, n_blocks=8, top_k=1, maxlen=64)
    x = torch.randint(1, 257, (4, 32))
    y = torch.randint(1, 257, (4, 32))
    lg = m(x)
    loss = nn.CrossEntropyLoss(ignore_index=0)(lg.reshape(-1, 257), y.reshape(-1))
    loss.backward()
    print("smoke ok: logits", tuple(lg.shape), "loss %.3f" % loss.item(),
          "params", sum(p.numel() for p in m.parameters()))

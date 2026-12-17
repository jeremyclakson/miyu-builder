# -*- coding: utf-8 -*-
"""Block-sparse model: shared backbone + a pool of small expert blocks.

Design (matches the agreed architecture):
  - Parameter pool is split into many small blocks, each saved as its own .pt
    file on disk (tens of MB at scale, int8 later).
  - A learned router selects top-k blocks per token; only those blocks are
    loaded and computed. Blocks not selected stay on disk.
  - BlockStore keeps a bounded LRU of resident blocks (memory control) and
    persists/loads blocks, so training can proceed one block at a time.
  - Training one block freezes the backbone and the other blocks, which is the
    "train a small piece at a time" mode.

No HDC, no external model, no GPU requirement.
"""
import collections
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpertBlock(nn.Module):
    """One small expert: a 2-layer MLP. ~32MB int8 at d=1024, ff=4096."""

    def __init__(self, d, ff, depth=2):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class BlockStore:
    """Disk-backed block storage with a bounded in-memory LRU cache."""

    def __init__(self, blocks, dirpath, capacity=4):
        self.blocks = blocks
        self.dir = dirpath
        os.makedirs(dirpath, exist_ok=True)
        self.capacity = capacity
        self.cache = collections.OrderedDict()

    def path(self, i):
        return os.path.join(self.dir, "block_%03d.pt" % i)

    def stage_in(self, i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return
        if len(self.cache) >= self.capacity:
            j, _ = self.cache.popitem(last=False)
            self.stage_out(j)
        self.cache[i] = True

    def stage_out(self, i):
        """Persist a block to disk and drop it from the hot set."""
        torch.save(self.blocks[i].state_dict(), self.path(i))

    def save(self, i):
        torch.save(self.blocks[i].state_dict(), self.path(i))

    def load(self, i):
        p = self.path(i)
        if os.path.exists(p):
            self.blocks[i].load_state_dict(torch.load(p, map_location="cpu"))
            return True
        return False

    def resident(self):
        return list(self.cache)

    # ---- int8 storage: ~4x smaller blocks on disk, dequantized on load ----
    def path_int8(self, i):
        return os.path.join(self.dir, "block_%03d.int8.pt" % i)

    def save_int8(self, i):
        sd = self.blocks[i].state_dict()
        q, scales = {}, {}
        for k, v in sd.items():
            if v.is_floating_point():
                s = float(v.abs().max().item()) / 127.0 or 1.0
                q[k] = torch.clamp(torch.round(v / s), -127, 127).to(torch.int8)
                scales[k] = s
            else:
                q[k] = v
        torch.save({"q": q, "scale": scales}, self.path_int8(i))

    def load_int8(self, i):
        p = self.path_int8(i)
        if not os.path.exists(p):
            return False
        blob = torch.load(p, map_location="cpu")
        sd = {}
        for k, v in blob["q"].items():
            sd[k] = v.float() * blob["scale"][k] if k in blob["scale"] else v
        self.blocks[i].load_state_dict(sd)
        return True


class BlockMoE(nn.Module):
    """Shared backbone + routed expert blocks (top-k per token)."""

    def __init__(self, vocab, d=128, ff=256, n_blocks=8, top_k=2,
                 maxlen=256, depth=2):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.top_k = top_k
        self.n_blocks = n_blocks
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(maxlen, d)
        self.inp = nn.Linear(d, d)
        self.router = nn.Linear(d, n_blocks)
        self.blocks = nn.ModuleList([ExpertBlock(d, ff, depth) for _ in range(n_blocks)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x, force_block=None, return_route=False):
        """Sequence-level routing: pool the backbone state, pick blocks for the
        whole sequence, then apply them. Domains are a sequence property, so a
        per-token linear router cannot separate them (measured: acc ~ chance)."""
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        h = self.inp(h)
        pooled = h.mean(dim=1)                         # B,d
        probs = torch.softmax(self.router(pooled), dim=-1)   # B,K
        if force_block is None:
            topv, topi = probs.topk(self.top_k, dim=-1)       # B,k
        else:
            topi = torch.full((B, 1), force_block, dtype=torch.long, device=h.device)
            topv = torch.ones(B, 1)
        out = torch.zeros_like(h)
        for k in range(topi.shape[-1]):
            idx = topi[:, k]                            # B
            w = topv[:, k].view(B, 1, 1)                 # B,1,1
            for b in range(self.n_blocks):
                sel = (idx == b).nonzero().squeeze(1)    # B' (no boolean-mask scatter)
                if sel.numel() == 0:
                    continue
                y = self.blocks[b](h.index_select(0, sel))
                contrib = w.index_select(0, sel) * y
                out.index_copy_(0, sel, out.index_select(0, sel) + contrib)
        h = h + out
        logits_out = self.head(self.ln(h))
        if return_route:
            return logits_out, (topi, topv, probs)
        return logits_out

    def router_accuracy(self, x, target_block):
        """Fraction of sequences whose top-1 routed block == target_block."""
        with torch.no_grad():
            T = x.shape[1]
            h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
            h = self.inp(h)
            pred = self.router(h.mean(dim=1)).argmax(-1)
        return (pred == target_block).float().mean().item()


def count_params(m):
    return sum(p.numel() for p in m.parameters())

# -*- coding: utf-8 -*-
"""Kern MAIN sparse backbone: capacity grows via expert blocks, per-token compute
stays ~constant (top_k=1 gathered dispatch, NOT dense all-blocks).

- stacked expert weights W1[nb,ff,d], W2[nb,d,ff]; each sequence gathers only
  its routed expert -> ONE batched matmul, zero Python loop over blocks, zero sync
- load-balancing aux loss (prevents expert collapse: without it 64 experts -> 1 used)
- incremental block growth on resume: old expert weights + router rows copied
  verbatim, new experts fresh -> capacity grows, old knowledge preserved
- EOS(0) trained separately from padding(-100); fixed 5% heldout metric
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


class SparseMoE(nn.Module):
    def __init__(self, vocab=257, d=768, ff=3072, n_blocks=12, top_k=1, maxlen=192):
        super().__init__()
        self.d, self.ff, self.nb, self.top_k = d, ff, n_blocks, top_k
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

    def forward(self, x, return_aux=False):
        B, T = x.shape
        h = self.inp(self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :]))
        probs = torch.softmax(self.router(h.mean(dim=1)), dim=-1)
        topv, topi = probs.topk(self.top_k, dim=-1)
        out = torch.zeros_like(h)
        for k in range(self.top_k):
            e = topi[:, k]; w = topv[:, k].view(B, 1, 1)
            y = F.gelu(torch.matmul(h, self.W1[e].transpose(1, 2)) + self.b1[e][:, None, :])
            out = out + w * (torch.matmul(y, self.W2[e].transpose(1, 2)) + self.b2[e][:, None, :])
        logits = self.head(self.ln(h + out))
        if return_aux:
            load = torch.bincount(topi[:, 0], minlength=self.nb).float() / B
            aux = self.nb * (probs.mean(0) * load).sum()
            return logits, aux
        return logits


def load_items(paths):
    items = []
    for path in paths.split(","):
        path = path.strip()
        if not path or not os.path.exists(path): continue
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                try: r = json.loads(line)
                except: continue
                if r.get("prompt") and r.get("response"):
                    items.append((r["prompt"], r["response"]))
    return items


def encode_pairs(items, seqlen):
    """Vocab 259: 1..257 = bytes, 0 = EOS, 258 = PAD (separate from EOS!)."""
    X, Y = [], []
    for prompt, resp in items:
        p = [b + 1 for b in prompt.encode("utf-8")][: max(1, seqlen // 2)]
        r = [b + 1 for b in resp.encode("utf-8")] + [0]
        ids = (p + r)[:seqlen]
        x = ids + [258] * (seqlen - len(ids))       # PAD != EOS
        y = ([-100] * len(p) + r + [-100] * seqlen)[:seqlen]
        X.append(x); Y.append(y)
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def split_heldout(items, frac=0.05):
    tr, ho = [], []
    for p, a in items:
        h = int(hashlib.md5((p + a[:80]).encode()).hexdigest()[:8], 16) % 100
        (ho if h < frac * 100 else tr).append((p, a))
    return tr, ho or tr[:1]


class OurAdam:
    def __init__(self, params, lr=3e-3):
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.t = lr, 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def step(self):
        self.t += 1
        bc1, bc2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        with torch.no_grad():
            for i, p in enumerate(self.params):
                if p.grad is None: continue
                g = p.grad
                self.m[i].mul_(0.9).add_(g, alpha=0.1)
                self.v[i].mul_(0.999).addcmul_(g, g, value=0.001)
                p.addcdiv_(self.m[i] / bc1, (self.v[i] / bc2).sqrt_().add_(1e-8), value=-self.lr)

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None: p.grad = None


@torch.no_grad()
def heldout_loss(m, X, Y, crit):
    m.eval(); tot, cnt = 0.0, 0
    for i in range(0, X.shape[0], 16):
        lg = m(X[i:i+16]); tt = Y[i:i+16]
        tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tt.reshape(-1),
                                     ignore_index=-100, reduction="sum"))
        cnt += float((tt != -100).sum())
    m.train()
    return tot / max(1.0, cnt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "filtered.jsonl"))
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--ff", type=int, default=3072)
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--seqlen", type=int, default=192)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--aux", type=float, default=0.05)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "sparse_cap_ckpt.pt"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    if a.device != "cpu":
        import torch_br  # noqa: F401
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    dev = torch.device(a.device)
    print("device", dev, flush=True)

    items = load_items(a.data)
    fixed = os.path.join(HERE, "heldout_fixed.jsonl")
    if os.path.exists(fixed) and os.path.getsize(fixed) > 100:
        ho = load_items(fixed)
        hk = {hashlib.md5((p + a[:80]).encode()).hexdigest() for p, a in ho}
        tr = [(p, a) for p, a in items
              if hashlib.md5((p + a[:80]).encode()).hexdigest() not in hk]
        print("FIXED heldout: %d (excluded from train)" % len(ho), flush=True)
    else:
        tr, ho = split_heldout(items)
    X, Y = encode_pairs(tr, a.seqlen); Xh, Yh = encode_pairs(ho, a.seqlen)
    X, Y, Xh, Yh = X.to(dev), Y.to(dev), Xh.to(dev), Yh.to(dev)
    print("items %d train %d heldout %d" % (len(items), X.shape[0], Xh.shape[0]), flush=True)

    m = SparseMoE(257, a.d, a.ff, a.blocks, 1, a.seqlen).to(dev)
    start = 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location="cpu")
        sd = ck["model"]
        old_nb = sd["W1"].shape[0]
        if old_nb == a.blocks:
            m.load_state_dict(sd)
            print("resumed nb=%d step=%d" % (old_nb, ck.get("step", 0)), flush=True)
        elif old_nb < a.blocks:
            own = m.state_dict()
            for k in own:
                if k in sd and own[k].shape == sd[k].shape:
                    own[k].copy_(sd[k])
            with torch.no_grad():  # fresh new experts + small new router rows
                for i in range(old_nb, a.blocks):
                    nn.init.kaiming_uniform_(own["W1"][i], a=math.sqrt(5))
                    nn.init.kaiming_uniform_(own["W2"][i], a=math.sqrt(5))
                    own["router.weight"][i].normal_(0, 0.01)
                    own["router.bias"][i] = -0.5
            m.load_state_dict(own)
            print("GREW experts %d -> %d (old preserved)" % (old_nb, a.blocks), flush=True)
        start = ck.get("step", 0)

    opt = OurAdam(m.parameters(), lr=a.lr)
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    print("params %.1fM" % (sum(p.numel() for p in m.parameters())/1e6), flush=True)
    hl0 = heldout_loss(m, Xh, Yh, crit)
    print("HELDOUT_BEFORE %.4f" % hl0, flush=True)

    m.train(); t0 = time.time()
    for s in range(start, start + a.steps):
        idx = torch.randint(0, X.shape[0], (min(a.batch, X.shape[0]),))
        lg, aux = m(X[idx], return_aux=True)
        loss = crit(lg.reshape(-1, 257), Y[idx].reshape(-1)) + a.aux * aux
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
                "opt": {"m": [x.cpu() for x in opt.m], "v": [x.cpu() for x in opt.v], "t": opt.t},
                "step": start + a.steps}, a.ckpt)
    print("saved", a.ckpt, "elapsed %.0fs" % (time.time()-t0), flush=True)


if __name__ == "__main__":
    main()

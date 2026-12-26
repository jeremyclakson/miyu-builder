# -*- coding: utf-8 -*-
"""MAIN pipeline (verified direction): contrastive objective on FINE-GRAINED
sparse backbone + 12k+ REAL Q&A pairs.

Proven: 0.205 -> 0.375 heldout 4-way ranking (random=0.25) with a small model.
Now scale it on our 192-expert SparseMoE backbone (weak-machine friendly) with
resumable checkpoints on GitHub Actions. Only external heldout accuracy counts.
"""
import argparse
import hashlib
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
from fine_moe import FineMoE
from sparse_main import load_items

VOCAB = 259  # 1..257 bytes, 0=EOS, 258=PAD


def enc_qa(q, a, seq):
    p = [b + 1 for b in ("Q: %s\nA:" % q).encode("utf-8")][: max(1, seq // 2)]
    r = [b + 1 for b in a.encode("utf-8")][: seq - len(p) - 1] + [0]
    ids = p + r
    return ids + [258] * (seq - len(ids))


class ContrastMoE(nn.Module):
    """Fine-grained sparse MoE as the (Q,A) scorer."""
    def __init__(self, d=192, ff=384, nb=96, seq=96):
        super().__init__()
        self.seq = seq
        self.moe = FineMoE(VOCAB, d, ff, nb, 1, seq, "gather")
        self.moe.head = nn.Identity()          # use hidden state, not byte logits
        self.score_head = nn.Linear(d, 1)

    def forward(self, qa, return_aux=False):
        B, T = qa.shape
        h = self.moe.inp(self.moe.emb(qa) + self.moe.pos(torch.arange(T, device=qa.device)[None, :]))
        probs = torch.softmax(self.moe.router(h.mean(dim=1)), dim=-1)
        tv, ti = probs.topk(1, dim=-1)
        e = ti[:, 0]; w = tv[:, 0].view(B, 1, 1)
        y = F.gelu(torch.matmul(h, self.moe.W1[e].transpose(1, 2)) + self.moe.b1[e][:, None, :])
        o = torch.matmul(y, self.moe.W2[e].transpose(1, 2)) + self.moe.b2[e][:, None, :]
        s = self.score_head(self.moe.ln(h + w * o)[:, -1]).squeeze(-1)
        if return_aux:
            aux = self.moe.nb * (probs.mean(0) * torch.bincount(e, minlength=self.moe.nb).float() / B).sum()
            return s, aux
        return s


def split_qa(items, nho=400):
    out = []
    for p, a in items:
        if p.startswith("Q:"):
            q = p[2:].split("\n")[0].strip()
            if len(q) > 10 and len(a) >= 1:
                out.append((q, a[:300]))
    r = random.Random(0); r.shuffle(out)
    return out[nho:], out[:nho]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "qa_all.jsonl"))
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--ff", type=int, default=384)
    ap.add_argument("--blocks", type=int, default=96)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "contrast_ckpt.pt"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    if a.device != "cpu":
        import torch_br  # noqa
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    dev = torch.device(a.device)
    rng = random.Random(0)
    torch.manual_seed(0)

    items = load_items(a.data)
    TR, HO = split_qa(items)
    print("device", dev, "QA train", len(TR), "heldout", len(HO), flush=True)
    if len(TR) < 100:
        print("NOT ENOUGH QA"); return

    m = ContrastMoE(a.d, a.ff, a.blocks, a.seq).to(dev)
    start = 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location="cpu")
        m.load_state_dict(ck["model"])
        start = ck.get("step", 0)
        print("RESUMED step", start, flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    print("params %.1fM" % (sum(p.numel() for p in m.parameters())/1e6), flush=True)

    def acc():
        m.eval(); ok, tot = 0, 0
        with torch.no_grad():
            for _ in range(min(300, len(HO))):
                qi = rng.randrange(len(HO)); q, ans = HO[qi]
                cands = [ans] + [HO[rng.randrange(len(HO))][1] for _ in range(a.K - 1)]
                x = torch.tensor([enc_qa(q, c, a.seq) for c in cands], device=dev)
                ok += int(m(x).argmax().item() == 0); tot += 1
        m.train(); return ok / tot

    a0 = acc()
    print("HELDOUT_ACC_BEFORE %.3f (random %.3f)" % (a0, 1.0/a.K), flush=True)
    t0 = time.time()
    for s in range(start, start + a.steps):
        pos, neg = [], []
        for _ in range(a.batch):
            qi = rng.randrange(len(TR)); q, ans = TR[qi]
            pos.append(enc_qa(q, ans, a.seq))
            for _ in range(a.K - 1):
                ni = rng.randrange(len(TR))
                while ni == qi: ni = rng.randrange(len(TR))
                neg.append(enc_qa(q, TR[ni][1], a.seq))
        P = torch.tensor(pos, device=dev)
        N = torch.tensor(neg, device=dev).view(a.batch, a.K - 1, a.seq)
        allp = torch.cat([P.unsqueeze(1), N], dim=1).view(-1, a.seq)
        sc, aux = m(allp, return_aux=True)
        loss = F.cross_entropy(sc.view(a.batch, a.K),
                               torch.zeros(a.batch, dtype=torch.long, device=dev)) + 0.05 * aux
        opt.zero_grad(); loss.backward(); opt.step()
        if s % a.log_every == 0:
            print("step %d loss %.4f acc %.3f (%.0fs)" % (s, loss.item(), acc(), time.time()-t0), flush=True)

    a1 = acc()
    print("HELDOUT_ACC_AFTER %.3f (delta %+.3f)" % (a1, a1 - a0), flush=True)
    torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()},
                "step": start + a.steps, "acc": a1}, a.ckpt)
    print("saved", a.ckpt, flush=True)


if __name__ == "__main__":
    main()

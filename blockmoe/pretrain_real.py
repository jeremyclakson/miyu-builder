# -*- coding: utf-8 -*-
"""TRUE pretraining on continuous REAL long text (no prompt masking).

Key distinction from earlier failed runs: those used Q&A with the prompt
masked -> the model cheated by emitting high-frequency bytes. Here we train a
causal LM on continuous article text (Wikipedia / arXiv / HTML), loss on EVERY
token -> it must learn real language structure, not a constant byte.

Metric: heldout loss + greedy continuation from unseen prompts.
"""
import argparse
import os
import random
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sparse_main import load_items

VOCAB = 259  # 1..257 bytes, 0=EOS, 258=PAD


class CausalLM(nn.Module):
    def __init__(self, d=256, layers=4, heads=4, seq=256):
        super().__init__()
        self.seq = seq
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(seq, d)
        l = nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(l, layers)
        self.head = nn.Linear(d, VOCAB)

    def forward(self, x):
        T = x.shape[1]
        m = torch.triu(torch.ones(T, T, device=x.device), 1).bool()
        h = self.enc(self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :]), mask=m)
        return self.head(h)


def pack_bytes(texts, seq):
    """Concatenate real text into continuous fixed-length streams (true LM)."""
    raw = []
    for _, a in texts:
        b = [x + 1 for x in a.encode("utf-8")]
        if len(b) > 80:
            raw.extend(b)
    # cut into non-overlapping seq+1 windows so target = next token
    n = (len(raw) - 1) // (seq + 1)
    X = torch.tensor([raw[i*(seq+1):i*(seq+1)+seq] for i in range(n)], dtype=torch.long)
    Y = torch.tensor([raw[i*(seq+1)+1:i*(seq+1)+seq+1] for i in range(n)], dtype=torch.long)
    return X, Y


@torch.no_grad()
def gen(m, prompt, mn=60):
    raw = [b + 1 for b in prompt.encode("utf-8")]
    ids = raw[:m.seq // 2]
    for _ in range(mn):
        x = torch.tensor([ids[-m.seq:]])
        n = int(m(x)[0, -1].argmax())
        if n in (0, 258) or len(ids) >= m.seq: break
        ids.append(n)
    return bytes(max(0, b - 1) for b in ids[len(raw[:m.seq // 2]):]).decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "corpus", "wiki_docs.jsonl"))
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "lm_ckpt.pt"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    if a.device != "cpu":
        import torch_br  # noqa
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    dev = torch.device(a.device)
    torch.manual_seed(0)
    items = load_items(a.data)
    random.Random(0).shuffle(items)
    nh = max(10, len(items)//20)
    X, Y = pack_bytes(items[nh:], a.seq)
    Xh, Yh = pack_bytes(items[:nh], a.seq)
    print("device %d | text windows train %d heldout %d (continuous bytes)" %
          (0, X.shape[0], Xh.shape[0]), flush=True)
    if X.shape[0] < 100:
        print("NOT ENOUGH TEXT"); return

    m = CausalLM(a.d, a.layers, 4, a.seq).to(dev)
    start = 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location="cpu")
        m.load_state_dict(ck["model"]); start = ck.get("step", 0)
        print("RESUMED step", start, flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    print("params %.1fM" % (sum(p.numel() for p in m.parameters())/1e6), flush=True)

    def hl():
        m.eval(); tot, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, min(Xh.shape[0], 64), 8):
                l = F.cross_entropy(m(Xh[i:i+8]).reshape(-1, VOCAB), Yh[i:i+8].reshape(-1), reduction="sum")
                tot += float(l); cnt += Yh[i:i+8].numel()
        m.train(); return tot / max(1, cnt)

    print("HELDOUT_BEFORE %.4f (random ~5.56)" % hl(), flush=True)
    m.train(); t0 = time.time()
    for s in range(start, start + a.steps):
        idx = torch.randint(0, X.shape[0], (min(a.batch, X.shape[0]),))
        loss = F.cross_entropy(m(X[idx]).reshape(-1, VOCAB), Y[idx].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if s % a.log_every == 0:
            print("step %d loss %.4f heldout %.4f (%.0fs)" % (s, loss.item(), hl(), time.time()-t0), flush=True)
    h = hl()
    print("HELDOUT_AFTER %.4f" % h, flush=True)
    m.eval()
    for p in ["The Roman Empire fell because", "A black hole is", "def is_even(n):"]:
        print(">>> %r\n    %r" % (p, gen(m, p)), flush=True)
    torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()},
                "step": start + a.steps, "heldout": h}, a.ckpt)
    print("saved", a.ckpt, flush=True)


if __name__ == "__main__":
    main()

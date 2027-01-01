# -*- coding: utf-8 -*-
"""Dense causal Transformer (no MoE routing) on the clean English token rail.

Why: FineMoE sequence-level expert switching can destabilize autoregressive
generation; a plain dense decoder is the proven path to coherent small LMs.
All ops are SUPA-native (matmul/softmax/layernorm/gelu/linear).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = "/tmp/code/kern"
sys.path.insert(0, HERE)
from tok_util import vocab_size, special_id

FACTS = [
    ("What is the chemical symbol for the element tungsten?", ["W"]),
    ("In what year was Wikipedia first launched?", ["2001"]),
    ("What is the chemical symbol for the element gold?", ["Au"]),
    ("What is the atomic number of gold?", ["79"]),
    ("Which programming language was created by Guido van Rossum?", ["Python"]),
    ("What is the capital city of Australia?", ["Canberra"]),
    ("In the IPv4 protocol, how many bits are in an IP address?", ["32"]),
    ("What does the HTTP status code 418 mean (one word)?", ["teapot"]),
    ("What is the largest planet in our solar system by mass?", ["Jupiter"]),
    ("What year did the first iPhone go on sale?", ["2007"]),
    ("What is the chemical symbol for the element silver?", ["Ag"]),
    ("How many chromosomes does a typical human cell have (pairs)?", ["23"]),
]


class Block(nn.Module):
    def __init__(self, d, h, ff, seq):
        super().__init__()
        self.h, self.e = h, d // h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.w1, self.w2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.register_buffer("bias", torch.triu(torch.full((seq, seq), -1e4), 1))

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, -1)
        q = q.view(B, T, self.h, self.e).transpose(1, 2)
        k = k.view(B, T, self.h, self.e).transpose(1, 2)
        v = v.view(B, T, self.h, self.e).transpose(1, 2)
        a = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.e) + self.bias[:T, :T], -1)
        o = (a @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(o)
        x = x + self.w2(F.gelu(self.w1(self.ln2(x))))
        return x


class DenseLM(nn.Module):
    def __init__(self, vocab, d=384, layers=6, heads=6, ff=1536, seq=192):
        super().__init__()
        self.seq = seq
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList([Block(d, heads, ff, seq) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight  # tie

    def forward(self, x):
        T = x.shape[1]
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))[None]
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rail", default="/tmp/code/kern/tokens.bin")
    ap.add_argument("--tok", default="/tmp/code/kern/kern_tok.json")
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ff", type=int, default=1536)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--max-seconds", type=float, default=12000)
    ap.add_argument("--save-every", type=float, default=600)
    ap.add_argument("--ckpt", default="/tmp/output/dense_ckpt.pt")
    ap.add_argument("--resume", default="")
    ap.add_argument("--device", default="privateuseone")
    a = ap.parse_args()
    if a.device != "cpu":
        import torch_br  # noqa
    dev = torch.device(a.device)
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    tok = Tokenizer.from_file(a.tok)
    vocab = vocab_size(a.tok)
    eos = special_id(a.tok, "[EOS]"); pad = special_id(a.tok, "[PAD]")

    mm = np.memmap(a.rail, dtype=np.uint16, mode="r")
    nwin = len(mm) // (a.seq + 1)
    held = 5000
    train_n = nwin - held
    print("rail windows", nwin, "train", train_n, "heldout", held, flush=True)

    def batch_windows(n):
        idx = np.random.randint(0, train_n, size=n)
        s = idx[:, None] * (a.seq + 1) + np.arange(a.seq + 1)[None, :]
        arr = np.asarray(mm[s], dtype=np.int64)
        return (torch.from_numpy(arr[:, :-1].copy()).to(dev),
                torch.from_numpy(arr[:, 1:].copy()).to(dev))

    @torch.no_grad()
    def heldout():
        m.eval(); tot, cnt = 0.0, 0
        for i in range(0, 256, a.batch):
            idx = np.arange(train_n + i, min(train_n + i + a.batch, nwin - 1))
            s = idx[:, None] * (a.seq + 1) + np.arange(a.seq + 1)[None, :]
            arr = np.asarray(mm[s], dtype=np.int64)
            x = torch.from_numpy(arr[:, :-1].copy()).to(dev)
            y = torch.from_numpy(arr[:, 1:].copy()).to(dev)
            tot += float(F.cross_entropy(m(x).reshape(-1, vocab), y.reshape(-1), reduction="sum"))
            cnt += y.numel()
        m.train(); return tot / max(1, cnt)

    m = DenseLM(vocab, a.d, a.layers, a.heads, a.ff, a.seq).to(dev)
    start_step = 0
    if a.resume and os.path.exists(a.resume):
        ck0 = torch.load(a.resume, map_location="cpu", weights_only=False)
        m.load_state_dict(ck0["model"])
        start_step = int(ck0.get("step", 0))
        print("RESUMED dense step", start_step, flush=True)
    npar = sum(p.numel() for p in m.parameters())
    print("dense params %.1fM" % (npar / 1e6), flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.1)

    @torch.no_grad()
    def gen(prompt, n=60, rep=1.15):
        ids = tok.encode(prompt).ids[:120]; base = len(ids)
        m.eval()
        for _ in range(n):
            lg = m(torch.tensor([ids[-a.seq:]], device=dev))[0, -1]
            if rep > 1:
                seen = sorted(set(ids[-64:]))
                if seen:
                    ix = torch.tensor(seen, device=dev)
                    lg = lg.clone(); lg[ix] = lg[ix] / rep
            nx = int(lg.argmax())
            if nx in (eos, pad) or len(ids) >= a.seq:
                break
            ids.append(nx)
        m.train()
        return tok.decode(ids[base:]).replace("\n", " ")[:240]

    @torch.no_grad()
    def fact():
        ok = 0
        allans = [x[1][0] for x in FACTS]
        for i, (q, ans) in enumerate(FACTS):
            cands = [ans[0]] + [allans[(i + j + 1) % len(allans)] for j in range(3)]
            nlls = []
            for c in cands:
                try:
                    qids = tok.encode("Question: " + q + "\nAnswer:").ids[-128:]
                    aids = tok.encode(" " + c).ids[:40] + [eos]
                    ids = qids + aids
                    lg = m(torch.tensor([ids], device=dev))[0]
                    lo = len(qids) - 1
                    hi = lo + len(aids) - 1
                    tgt = torch.tensor(aids[:-1], device=dev)
                    nlls.append(float(F.cross_entropy(lg[lo:hi], tgt, reduction="sum")))
                except Exception:
                    nlls.append(1e9)
            ok += int(min(range(4), key=lambda k: nlls[k]) == 0)
        return ok

    cfg = {"d": a.d, "layers": a.layers, "heads": a.heads, "ff": a.ff,
           "seq": a.seq, "vocab": vocab, "batch": a.batch, "lr": a.lr,
           "rail": a.rail, "tok": a.tok}
    t0 = time.time(); seen = 0; nxt_save = a.save_every; step = start_step
    while time.time() - t0 < a.max_seconds:
        frac = min(1.0, (time.time() - t0) / a.max_seconds)
        for g in opt.param_groups:
            g["lr"] = a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        x, y = batch_windows(a.batch)
        loss = F.cross_entropy(m(x).reshape(-1, vocab), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        seen += y.numel(); step += 1
        if step % a.log_every == 0:
            dt = time.time() - t0
            print("step %d loss %.4f held %.4f | %.0f tok/s (%.0fs)" %
                  (step, float(loss), heldout(), seen / max(1, dt), dt), flush=True)
        if step % 2000 == 0:
            f = fact()
            print("FACT %d/%d" % (f, len(FACTS)), flush=True)
        if step % 5000 == 0:
            for q in ["The capital of Australia is", "Water boils at",
                      "Python is a programming language that",
                      "Question: What is the capital of Australia?\nAnswer:"]:
                print("  PROMPT:", repr(q), "\n   SAMPLE:", gen(q, n=40), flush=True)
        if time.time() - t0 >= nxt_save:
            torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()},
                        "step": step, "heldout": None, "cfg": cfg}, a.ckpt)
            print("SAVED step", step, flush=True)
            nxt_save += a.save_every
    torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()},
                "step": step, "cfg": cfg}, a.ckpt)
    print("DENSE DONE step", step, flush=True)


if __name__ == "__main__":
    main()

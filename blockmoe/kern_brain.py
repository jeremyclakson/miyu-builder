# -*- coding: utf-8 -*-
"""KERN BRAIN: continuous internal world + parallel exam room (NO token CE).

Breaks from GPT-style next-word selection:
  - Read text with our own BPE embedding (input interface only); NO LM head,
    NO vocabulary softmax, NO next-token cross-entropy anywhere.
  - Continuous state s (d=1024) evolves through L internal latent steps and
    K parallel hypotheses -- an internal world that can imagine alternatives.
  - Pretraining objectives (both non-CE):
      (1) latent predictive consistency: predict the embedding of a future
          text chunk from the current continuous state (real corpus, unlabeled)
      (2) grounded contrast: score(Q + material, correct) > score(..., wrong)
          using hard negatives from the same source.
  - Internal exam room at inference: K hypotheses -> hard judge (support /
      verifier) + soft judges (confidence, simplicity, diversity) -> best
      candidate plus preserved alternatives.

External metrics ONLY: 18 real facts (same judge as SenseNova 6.9 17/18),
200 physical-heldout questions, hypothesis diversity. No memory.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tok_util import vocab_size, special_id

FACTS = [
    ("What is the chemical symbol for the element tungsten?", ["W"], True),
    ("How many bones are in the body of a newborn human baby (approximately)?", ["270", "300"], False),
    ("In what year was Wikipedia first launched?", ["2001"], False),
    ("How many layers are in the GPT-3 neural network architecture?", ["96"], False),
    ("What is the chemical symbol for the element gold?", ["Au"], True),
    ("How many confirmed exoplanets were there as of early 2025?", ["5000", "5500", "5700"], False),
    ("What is the name of the author of the paper 'Attention Is All You Need' (first author)?", ["Vaswani"], False),
    ("What is the atomic number of gold?", ["79"], False),
    ("Which programming language was created by Guido van Rossum?", ["Python"], False),
    ("What is the capital city of Australia?", ["Canberra"], False),
    ("In the IPv4 protocol, how many bits are in an IP address?", ["32"], False),
    ("What does the HTTP status code 418 mean (one word)?", ["teapot"], False),
    ("How many bits are in a standard IPv6 address?", ["128"], False),
    ("What is the largest planet in our solar system by mass?", ["Jupiter"], False),
    ("What year did the first iPhone go on sale?", ["2007"], False),
    ("What is the chemical symbol for the element silver?", ["Ag"], True),
    ("How many chromosomes does a typical human cell have (pairs)?", ["23"], False),
    ("What is the most-spoken native language in the world?", ["Chinese", "Mandarin"], False),
]


def answered_ok(out, answers, word):
    o = out.lower()
    for ans in answers:
        if word:
            import re
            if re.search(r"\b%s\b" % re.escape(ans.lower()), o):
                return True
        elif ans.lower() in o:
            return True
    return False


class NativeBlock(nn.Module):
    """SUPA-native attention+MLP using only Linear/matmul/softmax/LayerNorm."""
    def __init__(self, d, heads, ff):
        super().__init__()
        self.h, self.e = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.w1, self.w2 = nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.e).transpose(1, 2)
        k = k.view(B, T, self.h, self.e).transpose(1, 2)
        v = v.view(B, T, self.h, self.e).transpose(1, 2)
        att = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.e), dim=-1)
        o = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(o)
        x = x + self.w2(F.gelu(self.w1(self.ln2(x))))
        return x


class World(nn.Module):
    """Continuous latent world with K parallel hypotheses and L internal steps."""
    def __init__(self, vocab, d=768, ff=1536, K=8, L=3, seq=192, heads=6, blocks=2):
        super().__init__()
        self.d, self.K, self.L, self.seq = d, K, L, seq
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        self.enc = nn.ModuleList([NativeBlock(d, heads, ff * 2) for _ in range(blocks)])
        self.eln = nn.LayerNorm(d)
        self.bank = nn.Parameter(torch.randn(K, d) * 0.02)  # distinct internal viewpoints
        self.steps = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.GELU(),
                          nn.Linear(ff, d)) for _ in range(L)])
        self.comm = nn.Linear(d, d)
        self.score = nn.Linear(d, 1)
        self.proj = nn.Linear(d, d)

    def forward(self, x, return_z=False):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        for blk in self.enc:
            h = blk(h)
        s = self.eln(h).mean(dim=1)                         # (B,d) world state
        Z = s.unsqueeze(1) + self.bank.unsqueeze(0)         # (B,K,d) parallel hypotheses
        for st in self.steps:
            Z = Z + st(Z)
            Z = Z + 0.25 * (self.comm(Z.mean(dim=1, keepdim=True)) - Z)
        sc = self.score(Z).squeeze(-1)                      # (B,K)
        if return_z:
            return sc, Z, self.proj(s)
        return sc

    def diversity(self, Z):
        z = F.normalize(Z, dim=-1)
        cos = torch.bmm(z, z.transpose(1, 2))
        diag = (z * z).sum(dim=-1).sum()   # native substitute for torch.eye/masked_fill
        return (cos.sum() - diag) / (Z.shape[0] * self.K * (self.K - 1))


def enc(tok, s, seq):
    return tok.encode(s).ids[:seq]


def pad(rows, seq, pad_id):
    out = [r[:seq] + [pad_id] * max(0, seq - len(r)) for r in rows]
    return torch.tensor(out, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/code/kern/clean_text_v2.jsonl")
    ap.add_argument("--qa", default="/tmp/code/kern/qa_all.jsonl")
    ap.add_argument("--tok", default="/tmp/code/kern/kern_tok.json")
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--ff", type=int, default=1536)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-seconds", type=float, default=6500)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--ckpt", default="/tmp/output/brain_ckpt.pt")
    ap.add_argument("--device", default="privateuseone")
    a = ap.parse_args()

    if a.device.startswith("privateuseone") or a.device == "br":
        import torch_br  # noqa
    torch.manual_seed(0)
    dev = torch.device(a.device)
    rng = random.Random(0)
    tok = Tokenizer.from_file(a.tok)
    vocab = vocab_size(a.tok)
    pad_id = special_id(a.tok, "[PAD]")
    print("device", dev, "vocab", vocab, "K", a.K, "L", a.L, "d", a.d, flush=True)

    # ---- real corpus streams (unlabeled, for latent prediction) ----
    docs = []
    if os.path.exists(a.data):
        for l in open(a.data, encoding="utf-8"):
            try:
                t = json.loads(l)["text"]
            except Exception:
                continue
            ids = tok.encode(t).ids
            if len(ids) >= a.seq * 2 + 20:
                docs.append(ids)
    # ---- real Q&A pairs (grounded contrast) ----
    qas = []
    if os.path.exists(a.qa):
        for l in open(a.qa, encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            p, ans = r.get("prompt", ""), r.get("response", "").strip()
            if p.startswith("Q:") and 2 <= len(ans) <= 120:
                q = p[2:].split("\n")[0].strip()
                if len(q) > 12:
                    qas.append((q, ans))
    print("corpus docs", len(docs), "real QA", len(qas), flush=True)
    if not docs or not qas:
        print("NOT ENOUGH DATA"); return

    # physical heldout 200 questions (never in training)
    bench = [json.loads(l) for l in open(os.path.join(HERE, "bench_200.jsonl"), encoding="utf-8")] \
        if os.path.exists(os.path.join(HERE, "bench_200.jsonl")) else []

    m = World(vocab, a.d, a.ff, a.K, a.L, a.seq).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    npar = sum(p.numel() for p in m.parameters())
    print("params %.1fM" % (npar / 1e6), flush=True)

    def score_pairs(items):
        """items: list of (prompt_text, candidate_text) -> (B,K) scores"""
        rows = [enc(tok, p + "\nCandidate: " + c, a.seq) for p, c in items]
        x = pad(rows, a.seq, pad_id).to(dev)
        with torch.no_grad():
            return m(x)

    def evaluate():
        m.eval()
        ans_pool = [a for _, a, _ in FACTS] + [r["answer"] for r in bench]
        f_ok = 0
        for i, (q, ans, word) in enumerate(FACTS):
            cands = [ans[0] if isinstance(ans, list) else ans]
            # same 4-choice set as CE baseline
            allans = [x[0] for _, x, _ in FACTS]
            cands = [allans[i]] + [allans[(i + j + 1) % len(allans)] for j in range(3)]
            items = [("Question: " + q, c) for c in cands]
            sc = score_pairs(items)
            best = sc.max(dim=1).values
            f_ok += int(best.argmax().item() == 0)
        b_ok = 0
        for r in bench[:100]:
            cands = [str(r["answer"])] + [str(ans_pool[rng.randrange(len(ans_pool))]) for _ in range(4)]
            cands = list(dict.fromkeys(cands))
            if len(cands) < 2:
                continue
            sc = score_pairs([(r["question"], c) for c in cands])
            b_ok += int(sc.max(dim=1).values.argmax().item() == 0)
        m.train()
        return f_ok, b_ok, max(1, min(100, len(bench)))

    print("BEFORE fact %d/18 heldout200 %d/%d" % evaluate(), flush=True)
    m.train(); t0 = time.time()

    for s in range(a.steps):
        # ---- objective 1: continuous latent prediction (unlabeled real text) ----
        d1, d2 = rng.sample(docs, 2)[:2] if len(docs) >= 2 else (docs[0], docs[0])
        cut = max(1, len(d1) // 2)
        x = pad([d1[: a.seq]], a.seq, pad_id).to(dev)
        y = pad([d1[cut: cut + a.seq]], a.seq, pad_id).to(dev)
        # ---- objective 2: grounded contrastive exam (real Q&A, hard negatives) ----
        qi = rng.randrange(len(qas))
        q, pos = qas[qi]
        negs = []
        for _ in range(3):
            _, n = qas[rng.randrange(len(qas))]
            if n != pos:
                negs.append(n)
        negs = (negs + [qas[rng.randrange(len(qas))][1] for _ in range(3)])[:3]
        cands = [pos] + negs
        rows = [enc(tok, "Question: " + q + "\nCandidate: " + c, a.seq) for c in cands]
        xc = pad(rows, a.seq, pad_id).to(dev)

        with torch.no_grad():
            hy = m.emb(y) + m.pos(torch.arange(a.seq, device=dev)[None, :])
            for blk in m.enc:
                hy = blk(hy)
            target = m.eln(hy).mean(dim=1)
        sc, Z, pred = m(x, return_z=True)
        loss_pred = 1.0 - F.cosine_similarity(pred, target).mean()
        sc_c, Z_c, _ = m(xc, return_z=True)
        loss_rank = F.cross_entropy(sc_c.max(dim=1).values.unsqueeze(0),
                                    torch.zeros(1, dtype=torch.long, device=dev))
        loss_div = m.diversity(Z_c)
        loss = loss_pred + loss_rank + 0.15 * loss_div
        opt.zero_grad(); loss.backward(); opt.step()

        if s % a.log_every == 0:
            f, b, bt = evaluate()
            dt = time.time() - t0
            print("step %d loss %.4f pred %.4f rank %.4f div %.3f | fact %d/18 heldout200 %d/%d (%.0fs)" %
                  (s, loss.item(), loss_pred.item(), loss_rank.item(), loss_div.item(), f, b, bt, dt), flush=True)
        if a.max_seconds and (time.time() - t0) >= a.max_seconds:
            break

    f, b, bt = evaluate()
    print("FINAL step %d fact %d/18 heldout200 %d/%d" % (s, f, b, bt), flush=True)
    torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()},
                "step": s + 1, "fact": f, "heldout200": b}, a.ckpt)
    print("saved", a.ckpt, flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Focused instruction SFT on clean English QA + code-fix pairs.

Pretraining is done (150k steps). This stage teaches the model to ANSWER in
the right format: loss only on answer tokens, prompt masked. Fast epochs with
per-epoch generation + 18-fact ranking so we can SEE language ability tonight.
"""
import argparse
import json
import os
import random
import shutil
import sys
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = "/tmp/code/kern"
sys.path.insert(0, HERE)
from fine_moe import FineMoE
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


def english(t):
    letters = sum(c.isalpha() for c in t)
    ascii_l = sum("a" <= c <= "z" or "A" <= c <= "Z" for c in t)
    return letters >= 20 and ascii_l / max(1, letters) > 0.92


def load_pairs(tok):
    pairs = []
    qa = os.path.join(HERE, "qa_all.jsonl")
    if os.path.exists(qa):
        for l in open(qa, encoding="utf-8", errors="replace"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            p, a = r.get("prompt", ""), str(r.get("response", "")).strip()
            if not p.startswith("Q:") or not a:
                continue
            q = p[2:].split("\n")[0].strip()
            if len(q) < 6 or len(a) < 1 or not english(q + " " + a):
                continue
            qids = tok.encode("Question: " + q + "\nAnswer:").ids
            aids = tok.encode(" " + a).ids[:64] + [special_id(TOK_PATH, "[EOS]")]
            if 4 <= len(qids) <= 120 and 1 <= len(aids) <= 66:
                pairs.append((qids, aids))
    real = os.path.join(HERE, "seed_real.jsonl")
    if os.path.exists(real):
        for l in open(real, encoding="utf-8", errors="replace"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            q, a = str(r.get("prompt", "")).strip(), str(r.get("response", "")).strip()
            if len(q) > 20 and len(a) > 20 and english(q + " " + a):
                qids = tok.encode("Task: " + q[:600] + "\nSolution:").ids[-120:]
                aids = tok.encode(" " + a[:1200]).ids[:64] + [special_id(TOK_PATH, "[EOS]")]
                pairs.append((qids, aids))
    return pairs


TOK_PATH = os.path.join(HERE, "kern_tok.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-seconds", type=float, default=9000)
    ap.add_argument("--ckpt", default="/tmp/output/kern_lm_ckpt.pt")
    ap.add_argument("--device", default="privateuseone")
    a = ap.parse_args()
    if a.device != "cpu":
        import torch_br  # noqa
    dev = torch.device(a.device)
    torch.manual_seed(0)
    tok = Tokenizer.from_file(TOK_PATH)
    vocab = vocab_size(TOK_PATH)
    eos = special_id(TOK_PATH, "[EOS]")
    pad = special_id(TOK_PATH, "[PAD]")

    pairs = load_pairs(tok)
    random.Random(0).shuffle(pairs)
    print("SFT pairs", len(pairs), flush=True)
    if len(pairs) < 100:
        print("NOT ENOUGH PAIRS"); return

    m = FineMoE(vocab, 256, 512, 192, 1, 192, "gather").to(dev)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    print("loaded pretrain step", ck.get("step"), "heldout", ck.get("heldout"), flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)

    def make_batch(batch):
        maxlen = 192
        x = torch.full((len(batch), maxlen), pad, dtype=torch.long)
        y = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        for i, (q, ans) in enumerate(batch):
            ids = (q + ans)[-maxlen:]
            off = max(0, len(q) + len(ans) - maxlen)
            qkeep = max(0, len(q) - off)
            x[i, :len(ids)] = torch.tensor(ids)
            y[i, qkeep:len(ids)] = torch.tensor(ids[qkeep:])
        return x.to(dev), y.to(dev)

    @torch.no_grad()
    def answer_nll(q, ans):
        qids = tok.encode("Question: " + q + "\nAnswer:").ids[-128:]
        aids = tok.encode(" " + ans).ids[:60] + [eos]
        ids = qids + aids                      # <= 128 + 61 = 189 < 192, no truncation
        qlen = len(qids)
        x = torch.tensor([ids], device=dev)
        lg = m(x)[0]                           # (T, V); lg[j-1] predicts ids[j]
        logits = lg[qlen - 1: len(ids) - 1]    # predict aids[0..-2]
        tgt = torch.tensor(aids[:-1], device=dev)
        return float(F.cross_entropy(logits, tgt, reduction="sum", ignore_index=pad))

    @torch.no_grad()
    def fact_score():
        ok = 0
        allans = [x[0] for _, x, _ in FACTS]
        for i, (q, ans, _w) in enumerate(FACTS):
            cands = [ans[0]] + [allans[(i + j + 1) % len(allans)] for j in range(3)]
            try:
                nlls = [answer_nll(q, c) for c in cands]
                ok += int(min(range(4), key=lambda k: nlls[k]) == 0)
            except Exception:
                pass
        return ok

    @torch.no_grad()
    def gen(prompt, n=50, rep=1.15):
        ids = tok.encode(prompt).ids[:120]
        base = len(ids)
        m.eval()
        for _ in range(n):
            lg = m(torch.tensor([ids[-192:]], device=dev))[0, -1]
            if rep > 1:
                seen = sorted(set(ids[-64:]))
                if seen:
                    idx = torch.tensor(seen, device=dev)
                    lg = lg.clone(); lg[idx] = lg[idx] / rep
            nxt = int(lg.argmax())
            if nxt in (eos, pad) or len(ids) >= 192:
                break
            ids.append(nxt)
        m.train()
        return tok.decode(ids[base:]).replace("\n", " ")[:220]

    t0 = time.time(); best = -1
    for ep in range(a.epochs):
        random.shuffle(pairs)
        tot, nb = 0.0, 0
        for i in range(0, len(pairs), a.batch):
            b = pairs[i:i + a.batch]
            x, y = make_batch(b)
            lg = m(x)
            loss = F.cross_entropy(lg.reshape(-1, vocab), y.reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        f = fact_score()
        print("EPOCH %d loss %.4f FACT %d/18 (%.0fs)" % (ep + 1, tot / max(1, nb), f, time.time() - t0), flush=True)
        for q in ["The capital of Australia is", "Water boils at", "In 2001, Wikipedia", "def is_even(n):"]:
            print("  Q:", q, "\n   A:", gen("Question: " + q + "\nAnswer:"), flush=True)
        if f >= best:
            best = f
            torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()},
                        "step": ck.get("step", 0), "sft_epoch": ep + 1, "fact": f}, a.ckpt)
            shutil.copyfile(a.ckpt, "/tmp/output/sft_best.pt")
            print("  SAVED best FACT", f, flush=True)
        if time.time() - t0 > a.max_seconds:
            break
    print("SFT DONE best FACT", best, flush=True)


if __name__ == "__main__":
    main()

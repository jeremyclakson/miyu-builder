# -*- coding: utf-8 -*-
"""KERN REAL PRETRAINING: self-owned BPE translator + continuous-state backbone.

Everything is ours: tokenizer trained on our clean corpus, backbone (192
fine-grained sparse experts), LM head (the 'translator' from continuous hidden
state to symbols). No external/base model, no paid API, no distillation.

Training is TRUE continuous-text LM (loss on every token, no prompt mask) at
real scale: packed streams from 75k clean Wikipedia / Q&A documents, resumable
optimizer + LR state, long runs on GitHub Actions.

External judges only: greedy continuation from unseen prompts + exact-match on
18 real world facts (same set where SenseNova 6.8 scored 17/18).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fine_moe import FineMoE
from tok_util import vocab_size, special_id

# Same 18 objective fact questions used for the SenseNova baseline (explore_hard.FACTS)
# Defined inline so no external/runtime imports are needed in CI.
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


def _enc_chunk(args):
    tok_path, lines = args
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tok_path)
    out = []
    for l in lines:
        try:
            text = json.loads(l)["text"]
        except Exception:
            continue
        out.extend(t.encode(text).ids)
    return out


def load_stream(path, tok, seq, eos, limit=None, tok_path=None):
    """Pack clean text into continuous fixed-length BPE token streams (parallel)."""
    import concurrent.futures
    import multiprocessing as mp
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    if limit:
        lines = lines[:limit]
    chunks = [lines[i:i + 2000] for i in range(0, len(lines), 2000)]
    tp = tok_path or os.path.join(HERE, "kern_tok.json")
    raw = []
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=12, mp_context=ctx) as ex:
        for ids in ex.map(_enc_chunk, [(tp, c) for c in chunks]):
            if len(ids) > 40:
                raw.extend(ids)
                raw.append(eos)
    n = max(0, (len(raw) - 1) // (seq + 1))
    X = torch.tensor([raw[j*(seq+1):j*(seq+1)+seq] for j in range(n)], dtype=torch.long)
    Y = torch.tensor([raw[j*(seq+1)+1:j*(seq+1)+seq+1] for j in range(n)], dtype=torch.long)
    return X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "clean_text.jsonl"))
    ap.add_argument("--tok", default=os.path.join(HERE, "kern_tok.json"))
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=192)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--save-every-seconds", type=float, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "kern_lm_ckpt.pt"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast on GPU")
    ap.add_argument("--anneal", action="store_true", help="cosine LR decay over max-seconds")
    ap.add_argument("--rep-penalty", type=float, default=1.0, help="repetition penalty in gen()")
    a = ap.parse_args()

    if a.device.startswith("privateuseone") or a.device == "br":
        import torch_br  # noqa
    if a.device == "npu":
        import torch_npu  # noqa
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    dev = torch.device(a.device)
    torch.manual_seed(0)
    tok = Tokenizer.from_file(a.tok)
    vocab = vocab_size(a.tok)
    eos = special_id(a.tok, "[EOS]")
    pad = special_id(a.tok, "[PAD]")

    # token-window cache keyed by (data path, size, mtime, seq): avoids re-tokenizing
    # hundreds of MB on every checkpoint refresh/restart.
    cache = os.path.join(HERE, "lang_cache.pt")
    key = (os.path.abspath(a.data), os.path.getsize(a.data),
           int(os.path.getmtime(a.data)), a.seq)
    if os.path.exists(cache):
        try:
            ck = torch.load(cache, map_location="cpu", weights_only=False)
            if ck.get("key") == key:
                X, Y, Xh, Yh = ck["X"], ck["Y"], ck["Xh"], ck["Yh"]
                print("TOKEN CACHE HIT", X.shape[0], "windows", flush=True)
        except Exception:
            pass
    if "X" not in locals():
        # physical heldout: last 1500 docs never packed into training stream
        with open(a.data, encoding="utf-8") as f:
            ndocs = sum(1 for _ in f)
        nh = min(1500, max(100, ndocs // 20))
        train_part = os.path.join(HERE, "train_part.jsonl")
        tail = os.path.join(HERE, "heldout_tail.jsonl")
        with open(a.data, encoding="utf-8") as fin, \
             open(train_part, "w", encoding="utf-8") as ftr, \
             open(tail, "w", encoding="utf-8") as fho:
            for i, line in enumerate(fin):
                (ftr if i < ndocs - nh else fho).write(line)
        X, Y = load_stream(train_part, tok, a.seq, eos, tok_path=a.tok)
        Xh, Yh = load_stream(tail, tok, a.seq, eos, tok_path=a.tok)
        torch.save({"key": key, "X": X, "Y": Y, "Xh": Xh, "Yh": Yh}, cache)
        print("TOKEN CACHE SAVED", flush=True)

    print("device %s | vocab %d | train windows %d | heldout windows %d | %.1fM train tokens" %
          (dev, vocab, X.shape[0], Xh.shape[0], X.numel()/1e6), flush=True)

    m = FineMoE(vocab, a.d, a.ff, a.blocks, 1, a.seq, "gather").to(dev)
    start = 0
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location="cpu")
        m.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start = ck.get("step", 0)
        print("RESUMED step", start, "heldout", ck.get("heldout"), flush=True)
    total = sum(p.numel() for p in m.parameters())
    active = a.d * a.ff * 2 + vocab * a.d + a.blocks * a.d
    print("params %.1fM total / %.2fM active per sequence" % (total/1e6, active/1e6), flush=True)

    def lr_at(step):
        warm = min(200, max(1, a.steps // 20))
        if step < warm:
            return a.lr * (step + 1) / warm
        p = (step - warm) / max(1, a.steps - warm)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    def heldout():
        m.eval(); tot, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, min(Xh.shape[0], 32), a.batch):
                x, y = Xh[i:i+a.batch].to(dev), Yh[i:i+a.batch].to(dev)
                l = F.cross_entropy(m(x).reshape(-1, vocab), y.reshape(-1), reduction="sum")
                tot += float(l); cnt += y.numel()
        m.train(); return tot / max(1, cnt)

    def gen(prompt, n=90):
        m.eval()
        ids = tok.encode(prompt).ids[:a.seq // 2]
        with torch.no_grad():
            for _ in range(n):
                x = torch.tensor([ids[-a.seq:]], device=dev)
                logits = m(x)[0, -1]
                if a.rep_penalty > 1.0:
                    seen = sorted(set(ids[-64:]))
                    if seen:
                        idx = torch.tensor(seen, device=dev)
                        logits = logits.clone()
                        logits[idx] = logits[idx] / a.rep_penalty
                nxt = int(logits.argmax())
                if nxt in (eos, pad) or len(ids) >= a.seq:
                    break
                ids.append(nxt)
        return tok.decode(ids[len(tok.encode(prompt).ids[:a.seq // 2]):])

    def fact_acc():
        m.eval(); ok = 0
        with torch.no_grad():
            for q, answers, word in FACTS:
                prompt = "Question: %s\nAnswer:" % q
                ids = tok.encode(prompt).ids
                bs = len(ids)
                for _ in range(24):
                    x = torch.tensor([ids[-a.seq:]], device=dev)
                    nxt = int(m(x)[0, -1].argmax())
                    if nxt in (eos, pad) or len(ids) >= a.seq:
                        break
                    ids.append(nxt)
                out = tok.decode(ids[bs:])
                if answered_ok(out, answers, word):
                    ok += 1
        m.train(); return ok

    print("HELDOUT_BEFORE %.4f | FACT ExactMatch %d/%d" %
          (heldout(), fact_acc(), len(FACTS)), flush=True)
    m.train()
    t0 = time.time(); seen = 0
    next_save = a.save_every_seconds
    for s in range(start, start + a.steps):
        for g in opt.param_groups:
            if a.anneal and a.max_seconds > 0:
                frac = min(1.0, (time.time() - t0) / a.max_seconds)
                g["lr"] = a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            else:
                g["lr"] = lr_at(s)
        idx = torch.randint(0, X.shape[0], (min(a.batch, X.shape[0]),))
        x, y = X[idx].to(dev), Y[idx].to(dev)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (a.amp and dev.type == "cuda") else __import__("contextlib").nullcontext()
        with ctx:
            logits, aux = m(x, return_aux=True)
            loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1)) + 0.02 * aux
        opt.zero_grad(); loss.backward(); opt.step()
        seen += y.numel()
        if s % a.log_every == 0:
            dt = time.time() - t0
            print("step %d loss %.4f heldout %.4f fact %d/%d | %.0f tok/s (%.0fs)" %
                  (s, loss.item(), heldout(), fact_acc(), len(FACTS), seen/max(1, dt), dt), flush=True)
        if a.save_every_seconds and (time.time() - t0) >= next_save:
            torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()},
                        "opt": opt.state_dict(), "step": s + 1,
                        "heldout": heldout(), "fact": fact_acc()}, a.ckpt)
            print("PERIODIC_SAVE step %d" % (s + 1), flush=True)
            next_save += a.save_every_seconds
        if a.max_seconds and (time.time() - t0) >= a.max_seconds:
            break

    h = heldout(); f = fact_acc()
    print("FINAL step %d heldout %.4f FACT ExactMatch %d/%d" % (s, h, f, len(FACTS)), flush=True)
    for p in ["The capital of Australia is", "In 2001, Wikipedia", "def is_even(n):"]:
        print(">>> %r\n    %r" % (p, gen(p)), flush=True)
    ck = {"model": {k: v.cpu() for k, v in m.state_dict().items()},
          "opt": opt.state_dict(), "step": s + 1, "heldout": h, "fact": f}
    torch.save(ck, a.ckpt)
    print("saved", a.ckpt, flush=True)


if __name__ == "__main__":
    main()

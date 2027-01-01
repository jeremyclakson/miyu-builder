# -*- coding: utf-8 -*-
"""Final honest evaluation for the Kern dense checkpoint.

- heldout CE on the same 256 windows the trainer uses + a 1024-window number
- 12 factual candidates: SUM nll (trainer-comparable, length biased) and
  MEAN per-token nll (fair), per-question chosen answer
- prompts x three decodings:
    greedy-raw  : exact trainer decoding (rep 1.15 only) -- honest baseline
    greedy-anti : frequency penalty + no-repeat trigram blocking
    sample      : temp 0.8 top_p 0.95 + same anti-loop penalties

Usage:
  python final_eval.py [ckpt_path] [--cpu] [--quick] [--n 60]
Writes /tmp/output/final_eval.txt and /tmp/output/final_metrics.json.
"""
import argparse
import json
import math
import sys
import time
from collections import Counter

sys.path.insert(0, "/tmp/code/kern")

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from dense_train import DenseLM, FACTS
from tok_util import vocab_size, special_id

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default="/tmp/output/dense_ckpt.pt")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--rail", default="/tmp/code/kern/tokens_clean.bin")
a = ap.parse_args()

if a.cpu:
    dev = torch.device("cpu")
else:
    try:
        import torch_br  # noqa: F401
        dev = torch.device("privateuseone")
    except Exception as e:  # pragma: no cover
        print("torch_br unavailable, falling back to CPU:", repr(e), flush=True)
        dev = torch.device("cpu")

TOK_PATH = "/tmp/code/kern/kern_tok.json"
RAIL = a.rail
OUT_TXT = "/tmp/output/final_eval.txt"
OUT_JSON = "/tmp/output/final_metrics.json"

_lines = []
_metrics = {"ckpt": a.ckpt, "quick": a.quick, "decoded_n": a.n}


def log(*xs):
    s = " ".join(str(x) for x in xs)
    print(s, flush=True)
    _lines.append(s)


tok = Tokenizer.from_file(TOK_PATH)
vocab = vocab_size(TOK_PATH)
eos = special_id(TOK_PATH, "[EOS]")
pad = special_id(TOK_PATH, "[PAD]")

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
cfg = ck.get("cfg") or {}
d = int(cfg.get("d", 384))
layers = int(cfg.get("layers", 6))
heads = int(cfg.get("heads", 6))
ff = int(cfg.get("ff", 1536))
seq = int(cfg.get("seq", 192))

m = DenseLM(vocab, d, layers, heads, ff, seq).to(dev)
m.load_state_dict(ck["model"])
m.eval()
npar = sum(p.numel() for p in m.parameters())

log("=== KERN DENSE FINAL EVAL ===")
log("time_utc", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
log("ckpt", a.ckpt)
log("ckpt_step", ck.get("step"), "ckpt_held", ck.get("heldout"))
log("cfg", cfg)
log("params_M %.2f" % (npar / 1e6), "device", str(dev))
_metrics["step"] = ck.get("step")
_metrics["params_M"] = round(npar / 1e6, 3)

mm = np.memmap(RAIL, dtype=np.uint16, mode="r")
nwin = len(mm) // (seq + 1)
HELD = 5000
train_n = nwin - HELD
log("rail_windows", nwin, "train", train_n, "held", HELD)


def heldout(n_eval, batch=64):
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, n_eval, batch):
            idx = np.arange(train_n + i, min(train_n + i + batch, nwin - 1))
            s = idx[:, None] * (seq + 1) + np.arange(seq + 1)[None, :]
            arr = np.asarray(mm[s], dtype=np.int64)
            x = torch.from_numpy(arr[:, :-1].copy()).to(dev)
            y = torch.from_numpy(arr[:, 1:].copy()).to(dev)
            out = m(x)
            tot += float(F.cross_entropy(out.reshape(-1, vocab), y.reshape(-1),
                                         reduction="sum"))
            cnt += y.numel()
    return tot / max(1, cnt)


if a.quick:
    h128 = heldout(128)
    log("HELDOUT_CE_128_QUICK %.4f | ppl %.2f" % (h128, math.exp(min(20.0, h128))))
    _metrics["held128"] = h128
else:
    t = time.time()
    h256 = heldout(256)
    h1024 = heldout(1024)
    log("HELDOUT_CE_256 %.4f | ppl %.2f  (trainer parity)" % (h256, math.exp(min(20.0, h256))))
    log("HELDOUT_CE_1024 %.4f | ppl %.2f | %.1fs" % (h1024, math.exp(min(20.0, h1024)),
                                                     time.time() - t))
    _metrics["held256"] = h256
    _metrics["held1024"] = h1024

# ---------------- factual likelihood ----------------
log("=== FACT LIKELIHOOD ===")
log("sum_nll = trainer metric (length biased); mean_nll = per-token (fair)")
allans = [x[1][0] for x in FACTS]
facts = FACTS[:3] if a.quick else FACTS
fact_rows = []
ok_sum = ok_mean = 0
for i, (q, ans) in enumerate(facts):
    cands = [ans[0]] + [allans[(i + j + 1) % len(allans)] for j in range(3)]
    rows = []
    with torch.no_grad():
        for c in cands:
            qids = tok.encode("Question: " + q + "\nAnswer:").ids[-128:]
            aids = tok.encode(" " + c).ids[:40] + [eos]
            ids = qids + aids
            lg = m(torch.tensor([ids], device=dev))[0]
            lo = len(qids) - 1
            hi = lo + len(aids) - 1
            tgt = torch.tensor(aids[:-1], device=dev)
            nll_sum = float(F.cross_entropy(lg[lo:hi], tgt, reduction="sum"))
            n_tok = max(1, hi - lo)
            rows.append((c, nll_sum, nll_sum / n_tok, n_tok))
    pred_sum = min(rows, key=lambda r: r[1])[0]
    pred_mean = min(rows, key=lambda r: r[2])[0]
    good_sum = pred_sum == ans[0]
    good_mean = pred_mean == ans[0]
    ok_sum += int(good_sum)
    ok_mean += int(good_mean)
    fact_rows.append({"q": q, "correct": ans[0], "chosen_sum": pred_sum,
                      "chosen_mean": pred_mean,
                      "cands": [{"ans": c, "sum": round(s, 3), "mean": round(mn, 3),
                                 "ntok": nt} for c, s, mn, nt in rows]})
    log(("OK " if good_mean else "MISS"), q)
    log("     correct=%r chosen_sum=%r chosen_mean=%r" % (ans[0], pred_sum, pred_mean))
    log("     cands=", [(c, "sum %.2f" % s, "mean %.2f" % mn, "n%d" % nt)
                        for c, s, mn, nt in rows])
log("FACT_SUM_SCORE %d/%d (trainer口径)" % (ok_sum, len(facts)))
log("FACT_MEAN_SCORE %d/%d (长度归一)" % (ok_mean, len(facts)))
_metrics["fact_sum"] = [ok_sum, len(facts)]
_metrics["fact_mean"] = [ok_mean, len(facts)]
_metrics["facts"] = fact_rows

# ---------------- generations ----------------
PROMPTS = [
    "The capital of Australia is",
    "Water boils at",
    "Python is a programming language that",
    "The largest planet in the solar system is",
    "The chemical symbol for gold is",
    "Australia, officially the Commonwealth of Australia, is",
    "Question: What is the capital of Australia?\nAnswer:",
    "Question: Who wrote the play Hamlet?\nAnswer:",
    "The history of the Roman Empire begins",
    "In machine learning, a neural network is",
]
if a.quick:
    PROMPTS = PROMPTS[:2]


@torch.no_grad()
def generate(prompt, n=None, mode="anti", temp=0.8, top_p=0.95,
             rep=1.15, freq=0.6, ngram=3):
    n = n or a.n
    ids = tok.encode(prompt).ids[:120]
    base = len(ids)
    for _ in range(n):
        if len(ids) >= seq:
            break
        lg = m(torch.tensor([ids], device=dev))[0, -1].float()

        if mode == "raw":
            # exact trainer decoding: divide logits of context tokens by rep
            seen = sorted(set(ids[-64:]))
            if rep and rep > 1.0 and seen:
                lg[torch.tensor(seen, device=dev)] /= rep
        else:
            # HF-style presence repetition penalty
            if rep and rep != 1.0:
                for t in set(ids[-128:]):
                    if lg[t] < 0:
                        lg[t] *= rep
                    else:
                        lg[t] /= rep
            # additive frequency penalty, scales with occurrence count
            if freq:
                for t, c in Counter(ids[-128:]).items():
                    lg[t] -= freq * c
            # hard block on completing an already-seen (ngram)-gram
            if ngram and len(ids) >= ngram - 1:
                prefix = tuple(ids[-(ngram - 1):])
                banned = []
                for i in range(len(ids) - ngram + 1):
                    if tuple(ids[i:i + ngram - 1]) == prefix:
                        banned.append(ids[i + ngram - 1])
                if banned:
                    lg[torch.tensor(sorted(set(banned)), device=dev)] = -1e9

        if mode == "sample":
            lg = lg / temp
            sl, si = torch.sort(lg, descending=True)
            probs = torch.softmax(sl, -1)
            cum = probs.cumsum(-1)
            remove = cum > top_p
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            sl = sl.masked_fill(remove, -1e9)
            probs = torch.softmax(sl, -1)
            k = int(torch.multinomial(probs, 1))
            nx = int(si[k])
        else:
            nx = int(lg.argmax())
        if nx in (eos, pad):
            break
        ids.append(nx)
    return tok.decode(ids[base:]).replace("\n", " ").strip()


log("=== GENERATIONS ===")
gen_rows = []
for j, p in enumerate(PROMPTS):
    row = {"prompt": p}
    g_raw = generate(p, mode="raw")
    log("PROMPT:", repr(p))
    log("  GREEDY_RAW :", g_raw)
    row["greedy_raw"] = g_raw
    if not a.quick:
        g_anti = generate(p, mode="anti")
        log("  GREEDY_ANTI:", g_anti)
        row["greedy_anti"] = g_anti
        g_smp = generate(p, mode="sample")
        log("  SAMPLE    :", g_smp)
        row["sample"] = g_smp
    else:
        g_anti = generate(p, mode="anti", n=12)
        log("  GREEDY_ANTI:", g_anti)
        row["greedy_anti"] = g_anti
    gen_rows.append(row)
_metrics["generations"] = gen_rows

with open(OUT_TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(_lines))
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(_metrics, f, ensure_ascii=False, indent=1)
log("WROTE", OUT_TXT, "and", OUT_JSON)
log("EVAL DONE")

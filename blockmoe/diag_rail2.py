# -*- coding: utf-8 -*-
"""Measure actual English composition across tokens.bin buckets + tokenizer speed."""
import json
import time

import numpy as np
from tokenizers import Tokenizer

TOK = "/tmp/code/kern/kern_tok.json"
RAIL = "/tmp/code/kern/tokens.bin"
STOP = (" the ", " of ", " and ", " in ", " to ", " is ")

tok = Tokenizer.from_file(TOK)
mm = np.memmap(RAIL, dtype=np.uint16, mode="r")
n = len(mm)
W = 193
nwin = n // W
rng = np.random.default_rng(0)


def text_of(win_idx):
    s = int(win_idx) * W
    return tok.decode([int(x) for x in mm[s:s + W]])


print("total tokens", n, "windows", nwin)
print("=== bucket composition (60 random windows each) ===")
for b in range(10):
    lo = b * nwin // 10
    hi = (b + 1) * nwin // 10
    idxs = rng.integers(lo, hi, size=60)
    ars, sts, fffd = [], [], 0
    for i in idxs:
        t = text_of(i)
        letters = sum(c.isalpha() for c in t)
        ascii_l = sum(("a" <= c <= "z") or ("A" <= c <= "Z") for c in t)
        ars.append(ascii_l / max(1, letters))
        low = t.lower()
        sts.append(sum(low.count(w) for w in STOP))
        fffd += int("\ufffd" in t)
    print("bucket %d win %8d..%8d | ascii_ratio %.3f | stops/win %.1f | fffd %.0f%%"
          % (b, lo, hi, float(np.mean(ars)), float(np.mean(sts)), 100.0 * fffd / len(idxs)))

print("=== sample windows ===")
for name, i in [("prefix_0", 1000), ("prefix_mid", nwin // 2),
                ("tail_clean_start", nwin - 6000), ("tail_last", nwin - 10)]:
    print(name, "win", i, ":", repr(text_of(i)[:260]))

print("=== clean_dense2 tokenizer speed probe ===")
p = "/tmp/code/kern/clean_dense2.jsonl"
lines = []
with open(p, encoding="utf-8", errors="replace") as f:
    for _ in range(400):
        l = f.readline()
        if not l:
            break
        try:
            lines.append(json.loads(l)["text"])
        except Exception:
            pass
chars = sum(len(x) for x in lines)
t0 = time.time()
toks = 0
for x in lines:
    toks += len(tok.encode(x).ids)
dt = time.time() - t0
print("probe lines", len(lines), "chars", chars, "tokens", toks,
      "tok/s(1proc) %.0f" % (toks / max(1e-6, dt)),
      "chars/tok %.2f" % (chars / max(1, toks)))
print("DIAG2 DONE")

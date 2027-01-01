# -*- coding: utf-8 -*-
"""Quality check for tokens_clean.bin: EOS density + per-bucket English composition."""
import numpy as np
from tokenizers import Tokenizer

TOK = "/tmp/code/kern/kern_tok.json"
RAIL = "/tmp/code/kern/tokens_clean.bin"
STOP = (" the ", " of ", " and ", " in ", " to ", " is ")

tok = Tokenizer.from_file(TOK)
mm = np.memmap(RAIL, dtype=np.uint16, mode="r")
n = len(mm)
W = 193
nwin = n // W
rng = np.random.default_rng(0)
print("tokens", n, "windows", nwin)
# EOS density
eos = 0
CH = 16_000_000
for i in range(0, n, CH):
    eos += int((mm[i:i + CH] == 1).sum())
print("EOS count", eos, "density 1 per %.0f tokens" % (n / max(1, eos)))
print("=== bucket composition (40 windows each) ===")
for b in range(10):
    lo = b * nwin // 10
    hi = (b + 1) * nwin // 10
    idxs = rng.integers(lo, hi, size=40)
    ars, sts, fffd = [], [], 0
    for i in idxs:
        s = int(i) * W
        t = tok.decode([int(x) for x in mm[s:s + W]])
        letters = sum(c.isalpha() for c in t)
        ascii_l = sum(("a" <= c <= "z") or ("A" <= c <= "Z") for c in t)
        ars.append(ascii_l / max(1, letters))
        low = t.lower()
        sts.append(sum(low.count(w) for w in STOP))
        fffd += int("\ufffd" in t)
    print("bucket %d | ascii %.3f | stops/win %.1f | fffd %.0f%%"
          % (b, float(np.mean(ars)), float(np.mean(sts)), 100.0 * fffd / len(idxs)))
for name, i in [("start", 1000), ("mid", nwin // 2), ("heldout_first", nwin - 5000),
                ("last", nwin - 10)]:
    s = int(i) * W
    print(name, "win", i, ":", repr(tok.decode([int(x) for x in mm[s:s + W]])[:220]))
print("DIAG CLEAN RAIL DONE")

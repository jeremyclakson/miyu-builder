# -*- coding: utf-8 -*-
"""Diagnose special-token density / distribution inside tokens.bin."""
import numpy as np
from tokenizers import Tokenizer

TOK = "/tmp/code/kern/kern_tok.json"
RAIL = "/tmp/code/kern/tokens.bin"

tok = Tokenizer.from_file(TOK)
mm = np.memmap(RAIL, dtype=np.uint16, mode="r")
n = len(mm)
print("n_tokens", n)
for i in range(3):
    print("id", i, "->", repr(tok.id_to_token(i)))

V = 8192
cnt = np.zeros(V, dtype=np.int64)
CH = 8_000_000
pos1 = []
for i in range(0, n, CH):
    blk = mm[i:i + CH]
    cnt += np.bincount(blk, minlength=V)
    if len(pos1) < 10:
        j = np.nonzero(blk == 1)[0]
        for x in j[:10 - len(pos1)]:
            pos1.append(i + int(x))

print("counts UNK0/EOS1/PAD2 =", int(cnt[0]), int(cnt[1]), int(cnt[2]))
top = np.argsort(-cnt)[:15]
print("top ids:", [(int(t), int(cnt[t]), repr(tok.id_to_token(int(t)))) for t in top])
print("first EOS positions:", pos1[:10])
for p in pos1[:3]:
    a, b = max(0, p - 8), min(n, p + 9)
    ids = [int(x) for x in mm[a:b]]
    print("around", p, ids)
    print("   decode:", repr(tok.decode(ids)))

for name, lo, hi in [("prefix_803M", 0, 803105424), ("tail_appended", 803105424, n)]:
    c = 0
    for i in range(lo, hi, CH):
        c += int((mm[i:min(i + CH, hi)] == 1).sum())
    print(name, "range", lo, hi, "EOS", c)
print("DIAG DONE")

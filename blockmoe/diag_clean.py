# -*- coding: utf-8 -*-
"""Quality/composition probe for the clean candidate corpora."""
import hashlib
import json

from tokenizers import Tokenizer

TOK = "/tmp/code/kern/kern_tok.json"
STOP = (" the ", " of ", " and ", " in ", " to ", " is ")
tok = Tokenizer.from_file(TOK)

FILES = [
    ("clean_dense2.jsonl", 535486),
    ("clean_lang_v2.jsonl", 465442),
    ("clean_dense.jsonl", 963519),
]

for fn, nlines in FILES:
    p = "/tmp/code/kern/" + fn
    K = 1500
    want = set(int(i * (nlines - 1) / (K - 1)) for i in range(K))
    rows = []
    with open(p, encoding="utf-8", errors="replace") as f:
        for idx, l in enumerate(f):
            if idx in want:
                try:
                    t = json.loads(l).get("text", "")
                except Exception:
                    continue
                rows.append((idx, t))
            if idx > max(want):
                break
    chars, ars, sts, fffd, short = [], [], [], 0, 0
    hashes = set()
    toks = 0
    enc_rows = rows[:200]
    for idx, t in rows:
        chars.append(len(t))
        letters = sum(c.isalpha() for c in t)
        ascii_l = sum(("a" <= c <= "z") or ("A" <= c <= "Z") for c in t)
        ars.append(ascii_l / max(1, letters))
        low = t.lower()
        sts.append(1000.0 * sum(low.count(w) for w in STOP) / max(1, len(t)))
        fffd += int("\ufffd" in t)
        short += int(len(t) < 180)
        hashes.add(hashlib.md5(t[:200].encode("utf-8", "replace")).hexdigest())
    for _i, t in enc_rows:
        toks += len(tok.encode(t).ids)
    ch_enc = sum(len(t) for _i, t in enc_rows)
    ratio = toks / max(1, ch_enc)
    est_tok = int(sum(chars) / len(chars) * nlines * ratio)
    print("=== %s (lines %d) ===" % (fn, nlines))
    print(" sample rows", len(rows), "| avg chars %.0f | duplicates_in_sample %d/%d"
          % (sum(chars) / max(1, len(chars)), len(rows) - len(hashes), len(rows)))
    print(" ascii_ratio mean %.3f | <0.92 %.0f%% | stops/1kch %.1f | fffd %.0f%% | <180ch %.0f%%"
          % (sum(ars) / len(ars), 100.0 * sum(a < 0.92 for a in ars) / len(ars),
             sum(sts) / len(sts), 100.0 * fffd / len(rows), 100.0 * short / len(rows)))
    print(" tok/char %.3f -> est total tokens %.0fM" % (ratio, est_tok / 1e6))
    for tag, pos in [("start", 0), ("mid", len(rows) // 2), ("end", len(rows) - 1)]:
        idx, t = rows[pos]
        print("  %s line %d: %r" % (tag, idx, t[:200]))
print("DIAG CLEAN DONE")

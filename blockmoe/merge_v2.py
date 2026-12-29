# -*- coding: utf-8 -*-
"""Merge + dedupe all v2 sources into clean_text_v2.jsonl (heldout excluded)."""
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw_v2")
OUT = os.path.join(HERE, "clean_text_v2.jsonl")


def shingles(t):
    w = re.findall(r"\w+", t.lower())[:400]
    return hashlib.md5(" ".join(w).encode()).hexdigest() if len(w) > 30 else None


def main():
    heldout = set()
    hp = os.path.join(HERE, "heldout_fixed.jsonl")
    if os.path.exists(hp):
        for l in open(hp, encoding="utf-8"):
            try:
                r = json.loads(l)
                heldout.add(hashlib.md5(r.get("response", "")[:250].encode()).hexdigest())
            except Exception:
                pass

    seen_exact, seen_near = set(), set()
    stats = {}
    out = []
    paths = sorted(glob.glob(os.path.join(RAW, "*.jsonl")))
    base = os.path.join(HERE, "clean_text.jsonl")
    if os.path.exists(base):
        paths.append(base)

    for p in paths:
        src = os.path.basename(p)
        n = 0
        for l in open(p, encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            t = r["text"]
            if len(t) < 180:
                continue
            h = hashlib.sha1(t[:300].encode()).digest()
            if h in seen_exact:
                continue
            sh = shingles(t)
            if sh and sh in seen_near:
                continue
            if hashlib.md5(t[:250].encode()).hexdigest() in heldout:
                continue
            seen_exact.add(h)
            if sh:
                seen_near.add(sh)
            r["src"] = r.get("src", src)
            out.append(r)
            n += 1
        stats[src] = n

    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chars = sum(len(r["text"]) for r in out)
    print("MERGED docs", len(out), "chars %.1fM" % (chars/1e6),
          "MB %.1f" % (os.path.getsize(OUT)/1e6), stats, flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Create a FIXED heldout set isolated from all future training data.

Problem: corpus grows every hour -> hash-based split changes -> resumed ckpts
have already seen the "heldout" -> fake near-zero heldout loss (0.0004).

Fix: freeze a heldout set ONCE, persist it, and exclude its exact keys from
training data on every round (here + sparse_main reads heldout_fixed.jsonl).
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
FIXED = os.path.join(HERE, "heldout_fixed.jsonl")
N = 1000


def key(r):
    return hashlib.md5(((r.get("prompt", "") + r.get("response", "")[:80]).encode())).hexdigest()


def gather():
    rows = []
    for f in sorted(os.listdir(CORPUS)) if os.path.isdir(CORPUS) else []:
        if not f.endswith(".jsonl"):
            continue
        for line in open(os.path.join(CORPUS, f), encoding="utf-8-sig"):
            try: r = json.loads(line)
            except: continue
            if r.get("prompt") and r.get("response"):
                rows.append(r)
    return rows


def main():
    if os.path.exists(FIXED):
        held = [json.loads(l) for l in open(FIXED, encoding="utf-8") if l.strip()]
        print("heldout already fixed:", len(held))
    else:
        rows = gather()
        seen = set(); uniq = []
        for r in rows:
            k = key(r)
            if k in seen: continue
            seen.add(k); uniq.append(r)
        step = max(1, len(uniq) // N)
        held = uniq[::step][:N]
        with open(FIXED, "w", encoding="utf-8") as f:
            for r in held:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("created fixed heldout:", len(held), "from", len(uniq), "unique corpus rows")

    hk = {key(r) for r in held}
    kept = dropped = 0
    src = os.path.join(HERE, "filtered.jsonl")
    out = os.path.join(HERE, "train_clean.jsonl")
    if os.path.exists(src):
        with open(out, "w", encoding="utf-8") as f:
            for line in open(src, encoding="utf-8-sig"):
                try: r = json.loads(line)
                except: continue
                if key(r) in hk:
                    dropped += 1; continue
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                kept += 1
    print("train_clean:", kept, "heldout excluded:", dropped)


if __name__ == "__main__":
    main()

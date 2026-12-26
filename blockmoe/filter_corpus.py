# -*- coding: utf-8 -*-
"""Dedupe + quality-filter the real corpus before training.

- exact dedupe (hash of prompt+head of response)
- near dup via MinHash + LSH banding (catches paraphrased/reposted items)
- quality: length, alnum ratio, not error placeholders
Writes blockmoe/filtered.jsonl and prints stats. No external deps.
"""
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NB, BAND = 32, 4          # 32 minhash values, 8 bands of 4


def _h(b):
    return int(hashlib.md5(b).hexdigest()[:8], 16)


SEEDS = [_h(b"seed%d" % i) for i in range(NB)]


def toks(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def sig(t):
    sh = set(" ".join(t[i:i + 5]) for i in range(max(1, len(t) - 4)))
    if not sh:
        return tuple([0] * NB)
    return tuple(min(_h(("%d" % sd).encode() + x.encode()) % (1 << 31) for x in sh) for sd in SEEDS)


def bands(sg):
    return [tuple(sg[i:i + BAND]) for i in range(0, NB, BAND)]


def quality(prompt, resp):
    if len(resp) < 80:
        return False
    if len(prompt) < 5:
        return False
    alnum = sum(c.isalnum() for c in resp) / max(1, len(resp))
    if alnum < 0.5:
        return False
    low = resp.lower()
    for bad in ("fetch failed", "rate limit", "error 5", "captcha", "404 not found"):
        if bad in low:
            return False
    return True


def main():
    files = sorted(glob.glob(os.path.join(HERE, "corpus", "*.jsonl")))
    # PHYSICAL heldout isolation: never read these files for training
    hlist = os.path.join(HERE, "heldout_files.txt")
    if os.path.exists(hlist):
        held = set(l.strip() for l in open(hlist) if l.strip())
        files = [f for f in files if os.path.basename(f) not in held]
        print("excluded heldout files:", len(held))
    for extra in ("seed_all.jsonl", "seed_qa.jsonl", "seed_bulk.jsonl", "seed_cloze.jsonl"):
        p = os.path.join(HERE, extra)
        if os.path.exists(p):
            files.append(p)
    # Fixed heldout content fingerprints (stable across rounds; prevents
    # cross-file duplicates of heldout articles leaking into training).
    hf = os.path.join(HERE, "heldout_fixed.jsonl")
    held_p, held_r = set(), set()
    if os.path.exists(hf):
        for line in open(hf, encoding="utf-8-sig"):
            try: r = json.loads(line)
            except: continue
            held_p.add(r.get("prompt", "").strip())
            held_r.add(r.get("response", "")[:120].strip())
    print("heldout fingerprints:", len(held_p), "prompts,", len(held_r), "responses")

    seen_exact, seen_bands = set(), set()
    kept = dup_e = dup_n = lowq = total = leaked = 0
    out = open(os.path.join(HERE, "filtered.jsonl"), "w", encoding="utf-8")
    for f in files:
        for line in open(f, encoding="utf-8-sig"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            p, q = r.get("prompt", ""), r.get("response", "")
            if not p or not q:
                continue
            total += 1
            eh = _h((p + q[:200]).encode())
            if eh in seen_exact:
                dup_e += 1
                continue
            seen_exact.add(eh)
            is_q = p.strip().startswith("Q:")
            # MinHash near-dup ONLY for doc passages. Questions share boilerplate
            # technical words -> global MinHash mass-killed unique Q&A pairs
            # (29k raw -> 776 kept), starving the model of actual questions.
            if not is_q:
                sg = sig(toks(p + " " + q))
                bs = bands(sg)
                if any(b in seen_bands for b in bs):
                    dup_n += 1
                    continue
                seen_bands.update(bs)
            # exclude any cross-file duplicate of the fixed heldout set
            if p.strip() in held_p or q[:120].strip() in held_r:
                leaked += 1
                continue
            if not quality(p, q):
                lowq += 1
                continue
            # task-oriented mix: keep ALL unique Q&A, cap docs later
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            kept += 1
    out.close()
    # cap doc passages to at most 1x the number of Q&A pairs so pure text
    # cannot drown out task data again
    rows = [json.loads(l) for l in open(os.path.join(HERE, "filtered.jsonl"), encoding="utf-8") if l.strip()]
    qa = [r for r in rows if r.get("prompt", "").strip().startswith("Q:")]
    docs = [r for r in rows if not r.get("prompt", "").strip().startswith("Q:")]
    import random as _rnd
    _rnd.seed(0); _rnd.shuffle(docs)
    docs = docs[:max(200, len(qa))]
    final = qa + docs
    _rnd.shuffle(final)
    with open(os.path.join(HERE, "filtered.jsonl"), "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("files=%d total=%d kept_qa=%d kept_doc=%d dup_exact=%d dup_near=%d low_quality=%d heldout_leak_removed=%d"
          % (len(files), total, len(qa), len(docs), dup_e, dup_n, lowq, leaked))


if __name__ == "__main__":
    main()

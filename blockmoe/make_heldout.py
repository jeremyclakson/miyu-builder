# -*- coding: utf-8 -*-
"""Physical FILE-LEVEL heldout isolation (hash-based exclusion leaked 3 times).

Picks the last 5 corpus part_*.jsonl files as PERMANENT heldout. Those files are
listed in heldout_files.txt and NEVER read by filter_corpus.py, so no answer can
leak into training regardless of dedupe/key quirks. Also writes heldout_fixed.jsonl
for direct evaluation.
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
LIST = os.path.join(HERE, "heldout_files.txt")
FIXED = os.path.join(HERE, "heldout_fixed.jsonl")
N_FILES = 5


def main():
    files = sorted(glob.glob(os.path.join(CORPUS, "part_*.jsonl")))
    if len(files) < N_FILES + 5:
        print("not enough corpus files:", len(files))
        return
    held_files = files[-N_FILES:]
    with open(LIST, "w", encoding="utf-8") as f:
        for p in held_files:
            f.write(os.path.basename(p) + "\n")
    rows = []
    for p in held_files:
        for line in open(p, encoding="utf-8-sig"):
            try: rows.append(json.loads(line))
            except: continue
    with open(FIXED, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("HELD_OUT_FILES", [os.path.basename(p) for p in held_files])
    print("heldout rows:", len(rows), "train files:", len(files) - N_FILES)


if __name__ == "__main__":
    main()

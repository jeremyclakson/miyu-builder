# -*- coding: utf-8 -*-
"""Assemble the personalized training set I judged most useful:

  1. real public fixes      (seed_real.jsonl: StackExchange Q/A + docs)
  2. project corpus         (our own code + docs -> the model learns this project)
  3. user preferences       (USER_PREFERENCES.md)

All real text; no template prompts. Output: seed_personal.jsonl
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MAXCH = 1800


def chunk(path, domain):
    try:
        t = open(path, encoding="utf-8", errors="replace").read()
    except Exception:
        return []
    out = []
    for i in range(0, len(t), MAXCH):
        piece = t[i:i + MAXCH].strip()
        if len(piece) > 120:
            out.append({"domain": domain, "prompt": "", "response": piece,
                        "source": os.path.relpath(path, HERE)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "seed_personal.jsonl"))
    ap.add_argument("--real", default=os.path.join(HERE, "seed_real.jsonl"))
    a = ap.parse_args()
    rows = []
    if os.path.exists(a.real):
        rows += [json.loads(l) for l in open(a.real, encoding="utf-8") if l.strip()]
    code_files = sorted(glob.glob(os.path.join(HERE, "*.py")))
    for p in code_files:
        rows += chunk(p, "proj_code")
    for p in [os.path.join(HERE, "README.md"), os.path.join(HERE, "USER_PREFERENCES.md")]:
        if os.path.exists(p):
            rows += chunk(p, "proj_doc")
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    c = Counter(r["domain"] for r in rows)
    print("wrote %d samples -> %s" % (len(rows), a.out))
    print(dict(c))


if __name__ == "__main__":
    main()

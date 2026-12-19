# -*- coding: utf-8 -*-
"""Real cloze extraction data from Wikipedia passages (incremental write).

For each real passage: pick a content word in a sentence as answer, blank it,
ask to fill the blank GIVEN the passage. Teaches read->locate->copy.
Writes after each query so a timeout never loses earlier work.
"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import retrieval as R

QUERIES = ["Python programming language", "World Wide Web", "machine learning",
           "black hole", "photosynthesis", "Industrial Revolution", "DNA",
           "solar system", "quantum mechanics", "World War II", "internet",
           "gravity", "vaccine", "telescope", "battery", "neural network",
           "operating system", "compiler", "database", "rocket", "electricity",
           "ocean", "climate", "virus", "protein", "satellite"]

def make_cloze(text, title):
    rows = []
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if 20 < len(s) < 280]
    for s in sents:
        cands = re.findall(r"\b\d{1,4}\b|\b[A-Z][a-z]{2,}\b|\b[a-z]{5,}\b", s[1:])
        cands = [c for c in cands if c.lower() not in ("which", "that", "this", "there", "their", "these", "being")]
        if not cands:
            continue
        ans = max(cands, key=len)
        q = s.replace(ans, "____", 1)
        if "____" not in q:
            continue
        ctx = text[:200]
        prompt = "Context: %s\nQ: Fill the blank: %s\nA:" % (ctx, q)
        rows.append({"domain": "extract", "prompt": prompt, "response": ans,
                     "source": title})
    return rows

def main():
    out = os.path.join(HERE, "seed_extract.jsonl")
    f = open(out, "w", encoding="utf-8")
    total = 0
    for q in QUERIES:
        docs = R.wikipedia(q, k=3)
        got = 0
        for d in docs:
            if len(d["text"]) < 60:
                continue
            for r in make_cloze(d["text"], d["title"]):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                got += 1; total += 1
        f.flush()
        print("%s -> %d rows (total %d)" % (q, got, total), flush=True)
    f.close()
    print("wrote %d to %s" % (total, out))

if __name__ == "__main__":
    main()

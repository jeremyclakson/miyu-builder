# -*- coding: utf-8 -*-
"""Precompute retrieval material for the 18 eval facts (no rank_bm25 needed).
Uses R.gather only. Output: qa_contexts.json {question: context_string}.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import retrieval as R
import explore_hard as EH   # only FACT list; but it imports retrieval (has rank_bm25 locally)

def main():
    out = {}
    for q, ans, word in EH.FACTS:
        docs = R.gather(q, k_each=2, sources=("wikipedia", "arxiv", "stackexchange"))
        seen, picked = set(), []
        for d in docs:
            key = d.get("url") or d["title"]
            if key in seen: continue
            seen.add(key); picked.append(d)
        ctx = " ".join("[%d] %s %s" % (i+1, d["title"][:50], d["text"][:240])
                       for i, d in enumerate(picked[:3]))
        out[q] = ctx
        print("%s -> %d docs, %d chars" % (q[:45], len(picked), len(ctx)), flush=True)
    p = os.path.join(HERE, "qa_contexts.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", p)

if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Harvest REAL data from free public sources (no templates).

- StackExchange: real broken code in questions, real fixes in answers
- Wikipedia / arXiv: real prose for language modelling

Output: JSONL {"domain", "prompt", "response", "source"}.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "streamllm"))
import retrieval as R

SE_QUERIES = [
    "java NullPointerException stack trace",
    "python list index out of range",
    "unity coroutine never finishes",
    "sql join returns duplicate rows",
    "c++ segmentation fault vector",
    "javascript async await returns undefined",
    "react state not updating",
    "git merge conflict resolve",
    "regex match email python",
    "docker container exits immediately",
]
DOC_QUERIES = ["cache replacement policy", "graph neural network", "garbage collection",
               "distributed consensus", "compiler optimization"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="seed_real.jsonl")
    ap.add_argument("--se-queries", type=int, default=5)
    ap.add_argument("--docs", type=int, default=3)
    args = ap.parse_args()
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for q in SE_QUERIES[:args.se_queries]:
            docs = R.stackexchange(q, k=3)
            questions = [d for d in docs if d["source"] == "stackoverflow"]
            answers = [d for d in docs if d["source"] == "stackoverflow_answer"]
            for qd in questions:
                match = [a for a in answers if a["title"] == qd["title"]]
                if not match or len(qd["text"]) < 80:
                    continue
                rec = {"domain": "se_fix",
                       "prompt": "Fix the problem in this code/question:\n" + qd["text"][:1500],
                       "response": match[0]["text"][:1500],
                       "source": qd["url"]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                print("[%d] se_fix %s" % (n, qd["title"][:60]), flush=True)
        for q in DOC_QUERIES[:args.docs]:
            for d in R.wikipedia(q, k=1) + R.arxiv(q, k=1):
                if len(d["text"]) < 200:
                    continue
                rec = {"domain": "doc_lm", "prompt": "",
                       "response": d["title"] + "\n" + d["text"][:1500], "source": d["url"]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                print("[%d] doc_lm %s" % (n, d["title"][:60]), flush=True)
    print("wrote %d real samples to %s" % (n, args.out))


if __name__ == "__main__":
    main()

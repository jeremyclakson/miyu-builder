# -*- coding: utf-8 -*-
"""Generate grounded instruction data for the small model.

For each question: retrieve free public material, ask the teacher to answer
ONLY from it with citations (cross-domain transfer allowed but labelled), and
store {"domain":"grounded_qa", "prompt": <question+material>, "response": <answer>}.
The small model is trained to produce the answer given the material - that is
the "read then answer" skill, not memorised knowledge.

Key from environment only. 35 rpm respected by retrieval's polite sleeps plus a
simple gap between teacher calls.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grounded as G

QUESTIONS = [
    "java exception handling game bug",
    "how to fix a null pointer in a game update loop",
    "python list vs tuple performance",
    "why does my unity coroutine never finish",
    "how to avoid memory leak when loading assets in a game engine",
    "difference between mutex and semaphore",
    "how to debug a segmentation fault in c++",
    "what causes stack overflow in recursive parser",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="grounded_data.jsonl")
    ap.add_argument("--questions", default=None, help="file with one question per line")
    ap.add_argument("--limit", type=int, default=8)
    args = ap.parse_args()
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        print("ERROR: NVIDIA_API_KEY not set", file=sys.stderr)
        return 2
    qs = QUESTIONS
    if args.questions:
        qs = [l.strip() for l in open(args.questions, encoding="utf-8") if l.strip()]
    qs = qs[:args.limit]
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for q in qs:
            docs = G.gather_expanded(q, key, k_each=2)
            if not docs:
                print("skip (no docs):", q, flush=True)
                continue
            ans = G.generative(q, docs, key)
            fallback = False
            if ans.startswith("[EMPTY_CONTENT") or ans.startswith("[API_UNAVAILABLE"):
                ans = G.generative(q, docs, key)   # one retry
            if ans.startswith("[EMPTY_CONTENT") or ans.startswith("[API_UNAVAILABLE"):
                # our own deterministic extractive answer (not another model) as fallback
                ans, _ = G.extractive(q, docs)
                fallback = True
                if not ans or ans.startswith("No sufficiently"):
                    print("skip (no material): %s" % q, flush=True)
                    continue
            rec = {"domain": "grounded_qa", "question": q,
                   "prompt": G.prompt_text(q, docs, max_chars=100, max_docs=3),
                   "response": ans, "fallback_extractive": fallback}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            print("[%d] %s -> %d chars" % (n, q, len(ans)), flush=True)
            time.sleep(2)
    print("wrote %d grounded samples to %s" % (n, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

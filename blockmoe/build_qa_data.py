# -*- coding: utf-8 -*-
"""Build REAL instruction-following QA data from free public sources.

Two sample types (no templates):
  A) question -> short answer        (learn instruction following + facts)
  B) question + material -> answer   (learn to extract from context = retrieval skill)

Source: StackExchange API (real questions + accepted answers), Wikipedia.
Output: seed_qa.jsonl with {"domain": "qa", "prompt":..., "response":...}
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import retrieval as R

QUERIES = [
    "python list comprehension", "java exception", "javascript async await",
    "sql join", "c++ vector", "react state", "git merge", "docker container",
    "regex python", "html css layout", "numpy array", "pandas dataframe",
    "linux shell command", "algorithm complexity", "database index",
    "machine learning overfit", "network tcp", "compiler error",
    "json parse", "api rest", "cache memory", "sort algorithm",
]


def clean(s):
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"https?://\S+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def short_answer(text, maxlen=180):
    """First sentence / first ~maxlen chars of the real accepted answer."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = ""
    for p in parts:
        if len(out) + len(p) > maxlen and out:
            break
        out += p + " "
    return out.strip()[:maxlen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "seed_qa.jsonl"))
    ap.add_argument("--per-query", type=int, default=3)
    a = ap.parse_args()
    rows = []
    seen_q = set()
    for qi, q in enumerate(QUERIES):
        docs = R.stackexchange(q, k=a.per_query)
        # pair each question with its top answer (same title)
        qs = [d for d in docs if d["source"] == "stackoverflow"]
        ans = {d["title"]: d["text"] for d in docs if d["source"] == "stackoverflow_answer"}
        for d in qs:
            title = d["title"]
            if title in seen_q or not title:
                continue
            seen_q.add(title)
            answer = short_answer(ans.get(title, d["text"]))
            if len(answer) < 30:
                continue
            question = clean(title)
            prompt = "Q: %s\nA:" % question
            rows.append({"domain": "qa", "prompt": prompt, "response": answer,
                         "source": d.get("url", "")})
            # type B: question + a related real passage -> answer
            mat = clean(d["text"])[:300]
            if len(mat) > 60:
                prompt2 = "Context: %s\nQ: %s\nA:" % (mat, question)
                rows.append({"domain": "qa_ctx", "prompt": prompt2, "response": answer,
                             "source": d.get("url", "")})
        print("query %d/%d '%s': %d rows" % (qi + 1, len(QUERIES), q, len(rows)), flush=True)
        time.sleep(0.5)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("wrote %d to %s" % (len(rows), a.out))
    print(dict(Counter(r["domain"] for r in rows)))


if __name__ == "__main__":
    main()

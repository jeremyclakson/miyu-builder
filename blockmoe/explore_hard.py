# -*- coding: utf-8 -*-
"""Discriminative test of the retrieval bet.

Method (data-driven, not guessed):
  1. BARE: ask sensenova 6.8 each short fact question. Find the ones it gets WRONG.
  2. RAG : for each wrong question, retrieve REAL free-source material, recombine,
          and ask again.
  3. Report how many bare-wrong questions retrieval RESCUED. That rescue count
     is the measurable gain -- the thing simple tasks could not show (ceiling).

Short-answer facts with exact checks, so the judge is objective.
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
import rag_experiment as S  # S.chat not present; use S.reader below

MODEL = "sensenova/sensenova-6.8-flash-lite"

# (question, [acceptable short answers], word-boundary-required?)
FACTS = [
    ("What is the chemical symbol for the element tungsten?", ["W"], True),
    ("How many bones are in the body of a newborn human baby (approximately)?", ["270", "300"], False),
    ("In what year was Wikipedia first launched?", ["2001"], False),
    ("How many layers are in the GPT-3 neural network architecture?", ["96"], False),
    ("What is the chemical symbol for the element gold?", ["Au"], True),
    ("How many confirmed exoplanets were there as of early 2025?", ["5000", "5500", "5700"], False),
    ("What is the name of the author of the paper 'Attention Is All You Need' (first author)?", ["Vaswani"], False),
    ("What is the atomic number of gold?", ["79"], False),
    ("Which programming language was created by Guido van Rossum?", ["Python"], False),
    ("What is the capital city of Australia?", ["Canberra"], False),
    ("In the IPv4 protocol, how many bits are in an IP address?", ["32"], False),
    ("What does the HTTP status code 418 mean (one word)?", ["teapot"], False),
    ("How many bits are in a standard IPv6 address?", ["128"], False),
    ("What is the largest planet in our solar system by mass?", ["Jupiter"], False),
    ("What year did the first iPhone go on sale?", ["2007"], False),
    ("What is the chemical symbol for the element silver?", ["Ag"], True),
    ("How many chromosomes does a typical human cell have (pairs)?", ["23"], False),
    ("What is the most-spoken native language in the world?", ["Chinese", "Mandarin"], False),
]


def normalize(s):
    return re.sub(r"\s+", " ", s.strip())


def answered_ok(out, answers, word):
    o = out.lower()
    for a in answers:
        if word:
            if re.search(r"\b%s\b" % re.escape(a.lower()), o):
                return True
        elif a.lower() in o:
            return True
    return False


def bare_answer(q):
    prompt = "Answer with only the short fact, no explanation: %s" % q
    return S.reader(prompt)


def rag_answer(q, k_each=2):
    docs, seen = [], set()
    for d in R.gather(q, k_each=k_each, sources=("wikipedia", "arxiv", "stackexchange")):
        key = d.get("url") or d["title"]
        if key not in seen:
            seen.add(key); docs.append(d)
    ranker = R.Retriever(docs)
    ranked = ranker.search(q, topk=min(4, len(docs)))
    docs = [d for d, s in ranked] or docs
    ascii = lambda s: s.encode("ascii", "replace").decode("ascii").replace("\n", " ")
    ctx = " ".join("[%d] %s %s" % (i + 1, ascii(d["title"])[:40], ascii(d["text"])[:220])
                   for i, d in enumerate(docs[:3]))
    prompt = ("Using only the following real reference material, answer the fact with only the short answer, no explanation. "
              "Material: %s Question: %s" % (ctx, q))
    out = S.reader(prompt)
    return out, len(docs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=18)
    a = ap.parse_args()
    facts = FACTS[:a.limit]
    rows = []
    t0 = time.time()
    for i, (q, ans, word) in enumerate(facts):
        b = bare_answer(q)
        bok = answered_ok(b, ans, word)
        print("[%02d] BARE %s | %s" % (i, "OK " if bok else "WRONG", normalize(b)[:80]), flush=True)
        rows.append({"q": q, "answers": ans, "bare_ok": bok, "bare": normalize(b)[:200]})
    wrongs = [r for r in rows if not r["bare_ok"]]
    print("\nBARE correct %d/%d; wrong %d" % (len(rows) - len(wrongs), len(rows), len(wrongs)), flush=True)

    rescued = 0
    for r in wrongs:
        out, ndocs = rag_answer(r["q"])
        ok = answered_ok(out, r["answers"], False)
        r["rag_ok"] = ok; r["rag"] = normalize(out)[:200]; r["n_docs"] = ndocs
        if ok:
            rescued += 1
        print("    RAG  %s (docs=%d) | %s" % ("RESCUE" if ok else "no   ", ndocs, normalize(out)[:80]), flush=True)

    summary = {
        "total": len(rows),
        "bare_correct": sum(1 for r in rows if r["bare_ok"]),
        "bare_wrong": len(wrongs),
        "rescued_by_rag": rescued,
        "rescue_rate_of_wrong": round(rescued / len(wrongs), 3) if wrongs else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("\nSUMMARY", json.dumps(summary), flush=True)
    out = os.path.join(HERE, "explore_hard.json")
    json.dump({"summary": summary, "rows": rows}, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()

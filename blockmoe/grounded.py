# -*- coding: utf-8 -*-
"""Grounded answering over retrieved documents + support checking.

Two answer modes:
  - extractive (no API): quote the best-supported passage, always cite source.
  - generative (Nvidia API, optional): ask the teacher to answer from the
    passages with citations, allow cross-domain inference but LABEL it.

Support check (hallucination proxy): each answer sentence must share enough
content tokens with the retrieved context; otherwise it is counted unsupported.
This is a heuristic, not a proof - reported as such.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retrieval as R

STOP = set("the a an of to and or is are in on for with that this it as be by "
           "you your we our can not no if then from at".split())


def content(toks):
    return [t for t in toks if t not in STOP and len(t) > 1]


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", text) if s.strip()]


def support_ratio(sentence, context_tokens):
    ct = set(content(R.tok(sentence)))
    if not ct:
        return 1.0
    hit = sum(1 for t in ct if t in context_tokens)
    return hit / len(ct)


def strip_citation(s):
    return re.sub(r"\[source:[^\]]*\]|\[\d+\]|\(inference\)", "", s).strip()


def check(answer, docs, thr=0.5):
    ctx = set()
    for d in docs:
        ctx |= set(content(R.tok(d["title"] + " " + d["text"])))
    rows = []
    for s in split_sentences(answer):
        body = strip_citation(s)
        if not body:
            continue
        rows.append((s, round(support_ratio(body, ctx), 3), support_ratio(body, ctx) >= thr))
    unsupported = sum(1 for _, _, ok in rows if not ok)
    return rows, unsupported


def idf_map(docs):
    import math
    df = {}
    for d in docs:
        for t in set(content(R.tok(d["title"] + " " + d["text"]))):
            df[t] = df.get(t, 0) + 1
    n = max(1, len(docs))
    return {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}


def extractive(question, docs, topk=2):
    rt = R.Retriever(docs)
    hits = rt.search(question, topk=topk)
    if not hits:
        return "No sufficiently related material found.", []
    idf = idf_map(docs)
    qterms = set(content(R.tok(question)))
    out = []
    for d, s in hits:
        sents = [x for x in split_sentences(d["text"]) if len(x) > 20]
        if not sents:
            continue
        def score(x):
            toks = set(content(R.tok(x)))
            return sum(idf.get(t, 0.1) for t in (toks & qterms)) + 0.01 * len(toks)
        best = max(sents, key=score)
        out.append("%s [source: %s %s]" % (best[:300], d["source"], d["url"]))
    return " ".join(out), hits


API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


def _post_chat(payload, key, attempts=4):
    """POST with retry/backoff on 429/5xx (quota contention with training)."""
    import requests
    import time
    last = None
    for a in range(attempts):
        try:
            r = requests.post(API_URL, headers={"Authorization": "Bearer " + key},
                              json=payload, timeout=180)
            if r.status_code in (429, 500, 502, 503, 504):
                last = RuntimeError("HTTP %d" % r.status_code)
                time.sleep(5 * (a + 1))
                continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]
        except Exception as e:
            last = e
            time.sleep(5 * (a + 1))
    raise last


def expand_queries(question, key, n=3):
    """Use the API model as a QUERY REWRITER (tool use, not distillation).
    Fallback to keyword queries when no key is available or the API fails."""
    terms = content(R.tok(question))
    fallback = [question] + [" ".join(terms[i:i + 3]) for i in range(0, min(6, len(terms)), 3)]
    if not key:
        return fallback
    try:
        m = _post_chat({"model": os.environ.get("NVIDIA_MODEL", "moonshotai/kimi-k3.1-pro"),
                        "messages": [{"role": "user", "content":
                                      "Rewrite this into %d short web-search queries, one per line, "
                                      "no numbering, no extra text:\n%s" % (n, question)}],
                        "temperature": 0.2, "max_tokens": 120}, key)
    except Exception:
        return fallback
    txt = m.get("content") or ""
    qs = [q.strip(" -0123456789.") for q in txt.splitlines() if q.strip()]
    return ([question] + qs)[:n + 1]


def gather_expanded(question, key, k_each=2):
    """Multiple rewritten queries -> dedupe by url -> keep BM25-relevant docs."""
    docs, seen = [], set()
    for q in expand_queries(question, key):
        for d in R.gather(q, k_each=k_each, sources=("stackexchange", "arxiv", "wikipedia")):
            u = d.get("url") or d.get("title")
            if u in seen:
                continue
            seen.add(u)
            docs.append(d)
    if not docs:
        return docs
    rt = R.Retriever(docs)
    ranked = rt.search(question, topk=min(6, len(docs)))
    return [d for d, s in ranked] or docs


def prompt_text(question, docs, max_chars=1200, max_docs=None):
    ds = docs[:max_docs] if max_docs else docs
    ctx = "\n\n".join("[%d] (%s) %s\n%s" % (i + 1, d["source"], d["title"], d["text"][:max_chars])
                      for i, d in enumerate(ds))
    return "Question: %s\n\nMaterial:\n%s\n\nAnswer:" % (question, ctx)


def generative(question, docs, key):
    import requests
    ctx = "\n\n".join("[%d] (%s) %s\n%s" % (i + 1, d["source"], d["title"], d["text"][:1200])
                     for i, d in enumerate(docs))
    sysmsg = ("Answer ONLY from the numbered material. Cite like [1]. You MAY transfer "
              "knowledge across domains (e.g. Java patterns to a game bug) but mark any "
              "sentence not directly supported by the material with '(inference)'. "
              "If the material is insufficient, say what is missing instead of guessing.")
    try:
        m = _post_chat({"model": os.environ.get("NVIDIA_MODEL", "moonshotai/kimi-k3.1-pro"),
                        "messages": [{"role": "system", "content": sysmsg},
                                     {"role": "user", "content": "Question: %s\n\nMaterial:\n%s" % (question, ctx)}],
                        "temperature": 0.3, "max_tokens": 2000}, key)
    except Exception as e:
        return "[API_UNAVAILABLE: %s]" % str(e)[:120]
    # only the final answer counts; reasoning_content is not an answer
    return m.get("content") or "[EMPTY_CONTENT: model used the budget on reasoning]"


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "java exception handling game bug"
    key0 = os.environ.get("NVIDIA_API_KEY")
    docs = gather_expanded(q, key0, k_each=2)
    print("docs:", len(docs))
    ans, hits = extractive(q, docs)
    print("\n[extractive]\n", ans[:500])
    rows, uns = check(ans, docs)
    print("\nsupport (heuristic): %d/%d sentences supported" % (len(rows) - uns, len(rows)))
    for s, ratio, ok in rows[:6]:
        print("  %.2f %s %s" % (ratio, "OK " if ok else "UNSUP", s[:80]))
    key = os.environ.get("NVIDIA_API_KEY")
    if key:
        g = generative(q, docs, key)
        print("\n[generative]\n", g[:800])
        rows, uns = check(g, docs)
        print("\nsupport: %d/%d supported" % (len(rows) - uns, len(rows)))
    else:
        print("\n(no NVIDIA_API_KEY: generative mode skipped)")

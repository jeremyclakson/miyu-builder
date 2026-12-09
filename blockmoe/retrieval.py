# -*- coding: utf-8 -*-
"""Free public retrieval: StackExchange, arXiv, Wikipedia (+ BM25 index).

No API keys. Fetched documents are cached on disk. The model is meant to read
these passages and answer from them (knowledge lives outside the weights).
"""
import json
import os
import re
import time
import xml.etree.ElementTree as ET

import requests
from rank_bm25 import BM25Okapi

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "retrieval_cache")
os.makedirs(CACHE, exist_ok=True)
UA = {"User-Agent": "blockmoe-research/0.1"}


def _get(url, params, timeout=20):
    r = requests.get(url, params=params, headers=UA, timeout=timeout)
    r.raise_for_status()
    return r


def _cache_get(name):
    p = os.path.join(CACHE, name + ".json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    return None


def _cache_put(name, obj):
    json.dump(obj, open(os.path.join(CACHE, name + ".json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    return obj


def _key(prefix, q):
    return prefix + "_" + re.sub(r"[^a-zA-Z0-9]+", "_", q)[:80]


def stackexchange(query, k=3):
    ck = _key("se", query)
    hit = _cache_get(ck)
    if hit:
        return hit
    docs = []
    try:
        r = _get("https://api.stackexchange.com/2.3/search/advanced",
                 {"order": "desc", "sort": "relevance", "q": query,
                  "site": "stackoverflow", "pagesize": k, "filter": "withbody"})
        for it in r.json().get("items", [])[:k]:
            body = re.sub(r"<[^>]+>", " ", it.get("body", ""))
            docs.append({"source": "stackoverflow", "title": it.get("title", ""),
                         "url": it.get("link", ""), "text": re.sub(r"\s+", " ", body)[:2000]})
            # top answer
            try:
                ar = _get("https://api.stackexchange.com/2.3/questions/%s/answers" % it["question_id"],
                          {"order": "desc", "sort": "votes", "site": "stackoverflow",
                           "pagesize": 1, "filter": "withbody"})
                for a in ar.json().get("items", [])[:1]:
                    ab = re.sub(r"<[^>]+>", " ", a.get("body", ""))
                    docs.append({"source": "stackoverflow_answer", "title": it.get("title", ""),
                                 "url": it.get("link", ""), "text": re.sub(r"\s+", " ", ab)[:2000]})
            except Exception:
                pass
        time.sleep(0.5)
    except Exception as e:
        docs.append({"source": "error", "title": "stackexchange", "url": "",
                     "text": "fetch failed: %s" % str(e)[:200]})
    return _cache_put(ck, docs)


def arxiv(query, k=3):
    ck = _key("ax", query)
    hit = _cache_get(ck)
    if hit:
        return hit
    docs = []
    try:
        r = _get("http://export.arxiv.org/api/query",
                 {"search_query": "all:%s" % query, "max_results": k})
        ns = {"a": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(r.text)
        for e in root.findall("a:entry", ns):
            title = (e.findtext("a:title", "", ns) or "").strip()
            summ = (e.findtext("a:summary", "", ns) or "").strip()
            link = e.findtext("a:id", "", ns) or ""
            docs.append({"source": "arxiv", "title": re.sub(r"\s+", " ", title),
                         "url": link, "text": re.sub(r"\s+", " ", summ)[:2000]})
        time.sleep(0.5)
    except Exception as e:
        docs.append({"source": "error", "title": "arxiv", "url": "",
                     "text": "fetch failed: %s" % str(e)[:200]})
    return _cache_put(ck, docs)


def wikipedia(query, k=3, lang="en"):
    ck = _key("wp_%s" % lang, query)
    hit = _cache_get(ck)
    if hit:
        return hit
    docs = []
    try:
        base = "https://%s.wikipedia.org/w/api.php" % lang
        r = _get(base, {"action": "query", "list": "search", "srsearch": query,
                        "format": "json", "srlimit": k})
        for it in r.json().get("query", {}).get("search", [])[:k]:
            title = it["title"]
            ex = _get(base, {"action": "query", "prop": "extracts", "explaintext": 1,
                             "exsectionformat": "plain", "titles": title, "format": "json"})
            pages = ex.json().get("query", {}).get("pages", {})
            text = " ".join(re.sub(r"\s+", " ", p.get("extract", ""))[:2000] for p in pages.values())
            docs.append({"source": "wikipedia", "title": title,
                         "url": "https://%s.wikipedia.org/wiki/%s" % (lang, title.replace(" ", "_")),
                         "text": text})
        time.sleep(0.5)
    except Exception as e:
        docs.append({"source": "error", "title": "wikipedia", "url": "",
                     "text": "fetch failed: %s" % str(e)[:200]})
    return _cache_put(ck, docs)


def gather(query, k_each=3, sources=("stackexchange", "arxiv", "wikipedia")):
    docs = []
    for s in sources:
        if s == "stackexchange":
            docs += stackexchange(query, k_each)
        elif s == "arxiv":
            docs += arxiv(query, k_each)
        elif s == "wikipedia":
            docs += wikipedia(query, k_each)
    return [d for d in docs if d.get("source") != "error" and d.get("text")]


def tok(s):
    return [w.lower() for w in re.findall(r"[A-Za-z_]+|\d+|[\u4e00-\u9fff]", s)]


class Retriever:
    """BM25 over a set of gathered documents."""

    def __init__(self, docs):
        self.docs = docs
        self.bm = BM25Okapi([tok(d["title"] + " " + d["text"]) for d in docs]) if docs else None

    def search(self, query, topk=3):
        if not self.bm:
            return []
        scores = self.bm.get_scores(tok(query))
        order = scores.argsort()[-topk:][::-1]
        return [(self.docs[i], float(scores[i])) for i in order if scores[i] > 0]


if __name__ == "__main__":
    q = "java exception handling game bug"
    docs = gather(q, k_each=2, sources=("stackexchange", "arxiv"))
    print("gathered", len(docs), "docs")
    for d in docs[:4]:
        print("-", d["source"], "|", d["title"][:70], "|", d["text"][:110])
    rt = Retriever(docs)
    print("\nBM25 top for 'NullPointerException':")
    for d, s in rt.search("NullPointerException", topk=2):
        print("  [%.1f] %s: %s" % (s, d["source"], d["title"][:60]))

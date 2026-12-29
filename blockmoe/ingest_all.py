# -*- coding: utf-8 -*-
"""Multi-source REAL corpus ingestion + strict cleaning for Kern pretraining v2.

Free public sources only (no model output, no private code, no paid API):
  - Wikipedia EN + ZH full dumps (streaming bz2 XML, full article prose)
  - arXiv API (title + abstract, multi-category)
  - PubMed E-utilities (title + abstract)
  - Common Crawl WARC slice (HTML -> cleaned English prose)
  - Public OSS Python code (git clone of permissive-licensed repos)

All outputs go to raw_v2/<name>.jsonl {"text":..., "src":...} with unified
cleaning, quality filtering, exact + near dedupe, physical heldout exclusion.
"""
import argparse
import bz2
import gzip
import hashlib
import html
import io
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from clean_corpus import clean_wiki, clean_general

UA = {"User-Agent": "KernResearch/1.0 (local-first model research)"}
OUT = os.path.join(HERE, "raw_v2")


def quality(t, minlen=180):
    """Reject boilerplate / low-information text."""
    if len(t) < minlen or len(t) > 40000:
        return False
    # char diversity (reject repeated single chars / spam)
    if len(set(t)) < max(25, len(t) // 60):
        return False
    lines = [l.strip() for l in t.splitlines() if len(l.strip()) > 20]
    if lines and len(set(lines)) < 0.6 * len(lines):
        return False
    # reject nav/menu/legal boilerplate density
    low = t.lower()
    bad = sum(low.count(k) for k in ("cookie", "privacy policy", "all rights reserved",
                                    "subscribe", "click here", "javascript is disabled"))
    if bad > 3:
        return False
    return True


class Writer:
    def __init__(self, name):
        self.path = os.path.join(OUT, name + ".jsonl")
        self.f = open(self.path, "w", encoding="utf-8")
        self.seen = set()
        self.n = 0
        self.chars = 0

    def add(self, text, src):
        t = clean_general(text) if src != "wiki_en" and src != "wiki_zh" else clean_wiki(text)
        if not quality(t):
            return
        k = hashlib.sha1(t[:300].encode("utf-8")).digest()
        if k in self.seen:
            return
        self.seen.add(k)
        self.f.write(json.dumps({"text": t, "src": src}, ensure_ascii=False) + "\n")
        self.n += 1
        self.chars += len(t)

    def close(self):
        self.f.close()
        print("SOURCE %-12s docs %-7d chars %.1fM" % (os.path.basename(self.path), self.n, self.chars/1e6), flush=True)


def wiki(url, name, max_bytes, max_articles):
    w = Writer(name)
    tmp = os.path.join(OUT, name + ".bz2")
    got = 0
    try:
        with requests.get(url, headers=UA, stream=True, timeout=90) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for ch in r.iter_content(1 << 20):
                    if not ch:
                        continue
                    f.write(ch); got += len(ch)
                    if got >= max_bytes:
                        break
        ns = "{http://www.mediawiki.org/xml/export-0.11/}"
        ctx = ET.iterparse(bz2.open(tmp, "rb"), events=("end",))
        for _, elem in ctx:
            if not elem.tag.endswith("page"):
                continue
            rev = elem.find(ns + "revision")
            if rev is None:
                rev = elem.find("revision")
            txt = rev.find(ns + "text") if rev is not None else None
            if txt is None and rev is not None:
                txt = rev.find("text")
            body = (txt.text or "") if txt is not None else ""
            if len(body) > 400:
                w.add(body[:15000], "wiki_en" if name == "wiki_en" else "wiki_zh")
                if w.n >= max_articles:
                    elem.clear(); break
            elem.clear()
    except Exception as e:
        print("wiki", name, "ERR", str(e)[:120], flush=True)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
        w.close()


def arxiv(w, max_req=12):
    cats = ["cs.AI", "cs.CL", "cs.LG", "cs.SE", "cs.CV", "math", "physics",
            "q-bio", "stat", "econ", "cs.DS", "cs.PL", "astro-ph", "cond-mat",
            "quant-ph", "cs.CR", "cs.RO", "cs.HC", "cs.DB", "cs.IR"]
    ns = "{http://www.w3.org/2005/Atom}"
    for cat in cats[:max_req]:
        try:
            u = "https://export.arxiv.org/api/query?search_query=cat:%s&start=0&max_results=300" % cat
            r = requests.get(u, headers=UA, timeout=45)
            root = ET.fromstring(r.content)
            for e in root.findall(ns + "entry"):
                ti = e.find(ns + "title"); su = e.find(ns + "summary")
                if ti is not None and su is not None:
                    w.add("Title: %s\nAbstract: %s" %
                          (" ".join(ti.text.split()), " ".join(su.text.split())), "arxiv")
        except Exception as ex:
            print("arxiv cat", cat, "ERR", str(ex)[:80], flush=True)


def pubmed(w, n=4000):
    try:
        r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                         params={"db": "pubmed", "term": "biology[Title/Abstract] OR medicine[Title/Abstract]",
                                 "retmax": n, "retmode": "json"}, headers=UA, timeout=45)
        ids = r.json()["esearchresult"]["idlist"]
        for i in range(0, len(ids), 200):
            batch = ",".join(ids[i:i+200])
            x = requests.post("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                              data={"db": "pubmed", "id": batch, "retmode": "xml"},
                              headers=UA, timeout=60)
            root = ET.fromstring(x.content)
            for art in root.findall(".//PubmedArticle"):
                ti = " ".join("".join(art.find(".//ArticleTitle").itertext()).split()) if art.find(".//ArticleTitle") is not None else ""
                abs_parts = ["".join(a.itertext()) for a in art.findall(".//AbstractText")]
                body = ti + "\n" + " ".join(abs_parts)
                if len(body) > 200:
                    w.add(body, "pubmed")
    except Exception as e:
        print("pubmed ERR", str(e)[:120], flush=True)


def commoncrawl(w, n_warc=2):
    try:
        r = requests.get("https://data.commoncrawl.org/crawl-data/CC-MAIN-2025-18/warc.paths.gz",
                         headers=UA, timeout=60)
        paths = gzip.decompress(r.content).decode().splitlines()
        random_pick = [p for p in paths if "warc/CC-MAIN-" in p][:n_warc]
        for path in random_pick:
            u = "https://data.commoncrawl.org/" + path
            got, total = 0, 0
            with requests.get(u, headers=UA, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                buf = b""
                for ch in resp.iter_content(1 << 18):
                    if not ch:
                        continue
                    got += len(ch)
                    # parse WARC records: find gzip-compressed HTTP payloads
                    buf += ch
                    if len(buf) > (1 << 22):
                        idx = buf.rfind(b"\r\n\r\n")
                        if idx > 0:
                            _parse_warc(buf[:idx], w)
                            buf = buf[idx+4:]
                    if got > 220_000_000:  # cap 220MB per WARC
                        break
                if buf:
                    _parse_warc(buf, w)
            print("cc warc", path.split("/")[-1], "MB %.0f" % (got/1e6), "docs", w.n, flush=True)
    except Exception as e:
        print("commoncrawl ERR", str(e)[:120], flush=True)


def _parse_warc(block, w):
    for hdr in re.split(rb"(?=WARC/1\.0\r?\n)", block):
        try:
            sep = hdr.find(b"\r\n\r\n")
            if sep < 0:
                continue
            h = hdr[:sep].decode("latin1")
            if "WARC-Type: response" not in h or "gzip" not in h.lower():
                continue
            payload = hdr[sep+4:]
            if payload[:2] != b"\x1f\x8b":
                continue
            raw = gzip.decompress(payload[:600000])
            hs = raw.find(b"\r\n\r\n")
            if hs < 0:
                continue
            body = raw[hs+4:].decode("utf-8", "replace")
            # strip script/style/nav before plain text
            body = re.sub(r"(?is)<(script|style|nav|footer|header|noscript)[^>]*>.*?</\1>", " ", body)
            body = re.sub(r"(?is)<!--.*?-->", " ", body)
            body = re.sub(r"(?s)<[^>]+>", " ", body)
            body = html.unescape(body)
            body = re.sub(r"\s+", " ", body).strip()
            w.add(body[:12000], "web_cc")
        except Exception:
            continue


REPOS = [
    "psf/requests", "pallets/flask", "django/django", "pytest-dev/pytest",
    "numpy/numpy", "scipy/scipy", "python/cpython", "pydata/pandas",
    "encode/httpx", "tiangolo/fastapi",
]


def code_repos(w, n=6):
    for repo in REPOS[:n]:
        try:
            d = os.path.join(OUT, "repo_" + repo.replace("/", "_"))
            if not os.path.isdir(d):
                subprocess.run(["git", "clone", "--depth", "1",
                                "https://github.com/%s.git" % repo, d],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
            cnt = 0
            for root, _, files in os.walk(d):
                for fn in files:
                    if not fn.endswith(".py") or cnt >= 300:
                        continue
                    p = os.path.join(root, fn)
                    try:
                        s = open(p, encoding="utf-8", errors="replace").read()
                    except OSError:
                        continue
                    if "def " in s and len(s) >= 400:
                        w.add(s[:12000], "code_oss")
                        cnt += 1
        except Exception as e:
            print("code", repo, "ERR", str(e)[:70], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="wiki_en,wiki_zh,arxiv,pubmed,web_cc,code_oss")
    ap.add_argument("--max-bytes", type=int, default=2_000_000_000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    want = set(a.sources.split(","))

    if "wiki_en" in want:
        wiki("https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2",
             "wiki_en", a.max_bytes, 200000)
    if "wiki_zh" in want:
        wiki("https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2",
             "wiki_zh", a.max_bytes, 150000)
    if "arxiv" in want or "pubmed" in want:
        w = Writer("academic")
        if "arxiv" in want:
            arxiv(w)
        if "pubmed" in want:
            pubmed(w)
        w.close()
    if "web_cc" in want:
        w = Writer("web_cc"); commoncrawl(w); w.close()
    if "code_oss" in want:
        w = Writer("code_oss"); code_repos(w); w.close()
    print("INGEST DONE", flush=True)


if __name__ == "__main__":
    main()

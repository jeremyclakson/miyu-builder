# -*- coding: utf-8 -*-
"""Fetch a REAL large-scale public corpus (Wikipedia full dump) in Actions.

Streams a bounded slice of the free 26GB Wikipedia dump, parses it with a
STREAMING XML parser (handles multi-line <text> and truncated bz2 tails), and
emits JSONL chunks for the existing filter/train pipeline.
"""
import argparse
import bz2
import json
import os
import re
import xml.etree.ElementTree as ET

import requests

WIKI = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2"
UA = {"User-Agent": "KernResearch/1.0 (local-first model research)"}


def stream_download(url, max_bytes, out):
    r = requests.get(url, headers=UA, stream=True, timeout=60)
    r.raise_for_status()
    written = 0
    with open(out, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            if not chunk:
                continue
            f.write(chunk)
            written += len(chunk)
            if written >= max_bytes:
                break
    return written


def extract_texts(bz2_path, out, max_articles=100000):
    """Streaming XML parse, tolerant of truncated bz2 tail."""
    n = 0
    fout = open(out, "w", encoding="utf-8")
    ctx = ET.iterparse(bz2.open(bz2_path, "rb"), events=("end",))
    try:
        for _, elem in ctx:
            if elem.tag.endswith("page"):
                t = elem.find("{http://www.mediawiki.org/xml/export-0.11/}title")
                if t is None:
                    t = elem.find("title")
                rev = elem.find("{http://www.mediawiki.org/xml/export-0.11/}revision")
                if rev is None:
                    rev = elem.find("revision")
                txt = rev.find("{http://www.mediawiki.org/xml/export-0.11/}text") if rev is not None else None
                if txt is None and rev is not None:
                    txt = rev.find("text")
                title = (t.text or "") if t is not None else ""
                body = (txt.text or "") if txt is not None else ""
                if len(body) > 200:
                    body = re.sub(r"\s+", " ", body)[:1200]
                    fout.write(json.dumps({"domain": "doc", "prompt": "Topic: %s\n" % title,
                                           "response": body, "source": "wiki_dump"},
                                          ensure_ascii=False) + "\n")
                    n += 1
                elem.clear()
                if n >= max_articles:
                    break
    except (EOFError, OSError) as e:
        print("  (truncated dump tail ignored: %s)" % str(e)[:60], flush=True)
    fout.close()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-bytes", type=int, default=500_000_000)
    ap.add_argument("--articles", type=int, default=50000)
    ap.add_argument("--workdir", default="/tmp/dump")
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    raw = os.path.join(a.workdir, "wiki.bz2")
    print("downloading up to %.1f MB from Wikipedia dump..." % (a.max_bytes / 1e6), flush=True)
    got = stream_download(WIKI, a.max_bytes, raw)
    print("downloaded %.1f MB" % (got / 1e6), flush=True)
    out = os.path.join(a.workdir, "wiki_docs.jsonl")
    n = extract_texts(raw, out, a.articles)
    print("extracted %d articles -> %s" % (n, out), flush=True)


if __name__ == "__main__":
    main()

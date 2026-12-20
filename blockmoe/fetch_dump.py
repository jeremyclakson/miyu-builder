# -*- coding: utf-8 -*-
"""Fetch a REAL large-scale public corpus (Wikipedia full dump) in Actions.

Goal: break the 5000-sample bottleneck. Wikipedia full dump is 26GB compressed
and FREE. We stream-download a bounded slice, extract plaintext via bz2, and
emit JSONL chunks that enter the existing filter/train pipeline.

Run in GitHub Actions (good network, enough disk). Supports --max-bytes to cap
the download and --out for incremental output.
"""
import argparse
import bz2
import os
import sys

import requests

WIKI = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2"
UA = {"User-Agent": "KernResearch/1.0 (local-first model research)"}


def stream_download(url, max_bytes, out):
    """Stream download with a byte cap. Returns bytes written."""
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


def extract_texts(bz2_path, out, max_articles=200000):
    """Parse bz2 XML dump into (title, text) JSONL. Lightweight regex parser."""
    import json
    import re
    n = 0
    buf = b""
    title, text = None, None
    fout = open(out, "w", encoding="utf-8")
    with bz2.open(bz2_path, "rb") as f:
        for line in f:
            if b"<title>" in line:
                m = re.search(rb"<title>(.*?)</title>", line)
                title = m.group(1).decode("utf-8", "replace") if m else None
            if b"<text" in line:
                m = re.search(rb"<text[^>]*>(.*?)</text>", line, re.S)
                text = m.group(1).decode("utf-8", "replace") if m else None
                if title and text and len(text) > 200:
                    text = re.sub(r"\s+", " ", text)[:1200]
                    fout.write(json.dumps({"domain": "doc", "prompt": "Topic: %s\n" % title,
                                           "response": text, "source": "wiki_dump"},
                                          ensure_ascii=False) + "\n")
                    n += 1
                    title = text = None
                    if n >= max_articles:
                        break
            if n >= max_articles:
                break
    fout.close()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-bytes", type=int, default=2_000_000_000)  # 2GB slice
    ap.add_argument("--articles", type=int, default=100000)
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

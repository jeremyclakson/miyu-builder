# -*- coding: utf-8 -*-
"""Stream a large slice of the REAL Wikipedia dump into full-text clean corpus.

Unlike fetch_dump.py (1200-char stubs), this keeps full article prose up to
15k chars, cleaned of wiki markup, for genuine language-model pretraining.
Cumulative & idempotent: title dedupe via wiki_big_seen.txt; each run can raise
--max-bytes to cover more of the 26GB dump. Tolerates truncated bz2 tail.
"""
import argparse
import bz2
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from clean_corpus import clean_wiki

URL = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2"
UA = {"User-Agent": "KernResearch/1.0 (local-first model research)"}
NS = "{http://www.mediawiki.org/xml/export-0.11/}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-bytes", type=int, default=4_000_000_000)
    ap.add_argument("--max-chars", type=int, default=15000)
    ap.add_argument("--max-chars-total", type=int, default=1_200_000_000)
    a = ap.parse_args()

    tmp = os.path.join(HERE, "corpus", "wiki_slice.bz2")
    out = os.path.join(HERE, "corpus", "wiki_big.jsonl")
    seenp = os.path.join(HERE, "corpus", "wiki_big_seen.txt")
    t0 = time.time()
    r = requests.get(URL, headers=UA, stream=True, timeout=120)
    r.raise_for_status()
    got = 0
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            if not chunk:
                continue
            f.write(chunk); got += len(chunk)
            if got >= a.max_bytes:
                break
    print("downloaded %.2f GB in %.0fs" % (got/1e9, time.time()-t0), flush=True)

    seen = set(open(seenp, encoding="utf-8").read().splitlines()) if os.path.exists(seenp) else set()
    added, chars = 0, 0
    if os.path.exists(out) and os.path.getsize(out) >= a.max_chars_total * 0.9:
        print("wiki_big corpus already large enough", flush=True)
        return
    with open(out, "a", encoding="utf-8") as fout, \
         open(seenp, "a", encoding="utf-8") as fseen:
        try:
            ctx = ET.iterparse(bz2.open(tmp, "rb"), events=("end",))
            for _, elem in ctx:
                if not elem.tag.endswith("page"):
                    continue
                t = elem.find(NS + "title")
                if t is None:
                    t = elem.find("title")
                rev = elem.find(NS + "revision")
                if rev is None:
                    rev = elem.find("revision")
                txt = rev.find(NS + "text") if rev is not None else None
                if txt is None and rev is not None:
                    txt = rev.find("text")
                title = (t.text or "").strip() if t is not None else ""
                body = (txt.text or "") if txt is not None else ""
                if title and title not in seen and len(body) > 500:
                    clean = clean_wiki(body)[:a.max_chars]
                    if len(clean) >= 400:
                        fout.write(json.dumps({"text": clean, "src": "wiki_big"}, ensure_ascii=False) + "\n")
                        fseen.write(title + "\n")
                        added += 1; chars += len(clean)
                        if chars >= a.max_chars_total:
                            break
                elem.clear()
        except (EOFError, OSError) as e:
            print("truncated bz2 tail ignored:", str(e)[:80], flush=True)
    try:
        os.remove(tmp)
    except OSError:
        pass
    print("added %d full articles, %.1fM chars (total seen %d) in %.0fs" %
          (added, chars/1e6, len(seen) + added, time.time()-t0), flush=True)


if __name__ == "__main__":
    main()

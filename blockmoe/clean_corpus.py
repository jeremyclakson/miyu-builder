# -*- coding: utf-8 -*-
"""Build clean CONTINUOUS real text for true from-scratch pretraining.

Sources (all free public, no model-generated text, no private code):
  - Wikipedia dump articles (cleaned of wiki markup)
  - Incrementally harvested StackExchange Q&A / Wikipedia snippets
  - Locally generated cloze Q&A from real Wikipedia sentences
Physical heldout is respected: excluded corpus files are never read, and
heldout Wikipedia titles are filtered out by exact title.

Output: clean_text.jsonl  {"text": "...", "src": "..."}
"""
import glob
import html
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sparse_main import load_items

CORPUS = os.path.join(HERE, "corpus")


def clean_wiki(s):
    s = html.unescape(s or "")
    s = re.sub(r"<ref[^>]*>.*?</ref>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<ref[^>]*/>", " ", s, flags=re.I)
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.S)
    for _ in range(3):
        s = re.sub(r"\{\{[^{}]*\}\}", " ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[https?://[^\]]+\]", " ", s)
    s = re.sub(r"'''|''", "", s)
    # strip leftover infobox / gallery key=value fragments and file links
    s = re.sub(r"(?:^|\s)\|\s*[A-Za-z_][A-Za-z0-9_ -]{0,30}\s*=", " ", s)
    s = re.sub(r"(?:^|\s)\|\s*[0-9]+\s*\|", " ", s)
    s = re.sub(r"\bFile:[^\s|]+", " ", s, flags=re.I)
    s = re.sub(r"(?:\s*=\s*){2,}", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def clean_general(s):
    s = html.unescape(s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def main():
    heldout_files = set()
    hp = os.path.join(HERE, "heldout_files.txt")
    if os.path.exists(hp):
        for l in open(hp, encoding="utf-8"):
            heldout_files.add(os.path.basename(l.strip()))

    heldout_titles = set()
    hfp = os.path.join(HERE, "heldout_fixed.jsonl")
    if os.path.exists(hfp):
        for l in open(hfp, encoding="utf-8"):
            try:
                p = json.loads(l).get("prompt", "")
                if p.startswith("Topic:"):
                    heldout_titles.add(p[6:].strip())
            except Exception:
                pass

    out = []
    stats = {}
    # 1. Wikipedia articles -> continuous prose
    wp = os.path.join(CORPUS, "wiki_docs.jsonl")
    if os.path.exists(wp):
        n = 0
        for p, a in load_items(wp):
            title = p[6:].strip() if p.startswith("Topic:") else ""
            if title in heldout_titles:
                continue
            t = clean_wiki(a)
            if len(t) >= 300:
                out.append({"text": t, "src": "wiki"})
                n += 1
        stats["wiki"] = n

    # 1b. Full-length clean Wikipedia articles from big-dump stream
    bp = os.path.join(CORPUS, "wiki_big.jsonl")
    if os.path.exists(bp):
        n = 0
        with open(bp, encoding="utf-8") as f:
            for l in f:
                t = json.loads(l)["text"]
                if len(t) >= 300:
                    out.append({"text": t, "src": "wiki_big"})
                    n += 1
        stats["wiki_big"] = n

    # 2. Harvested real Q&A parts (physical heldout file exclusion)
    n = 0
    for path in sorted(glob.glob(os.path.join(CORPUS, "part_*.jsonl"))):
        if os.path.basename(path) in heldout_files:
            continue
        for p, a in load_items(path):
            q = clean_general(p[2:].split("\n")[0] if p.startswith("Q:") else p)
            ans = clean_general(a)
            if len(q) >= 15 and len(ans) >= 80:
                out.append({"text": "Question: %s\nAnswer: %s" % (q, ans), "src": "qa"})
                n += 1
    stats["harvest_qa"] = n

    # 3. Clean Wikipedia cloze -> restore into NATURAL filled-in sentences.
    #    (Repeating "In the article about X, complete the sentence:" 12k times
    #     taught the model a boilerplate loop instead of real language.)
    cp = os.path.join(HERE, "qa_all.jsonl")
    if os.path.exists(cp):
        n = 0
        for p, a in load_items(cp):
            if a.strip() in heldout_titles:
                continue
            q = clean_wiki(p[2:].split("\n")[0] if p.startswith("Q:") else p)
            ans = clean_general(a)
            if "complete the sentence:" in q and "____" in q and len(ans) >= 1:
                sent = q.split("complete the sentence:", 1)[1].strip().replace("____", ans)
                if len(sent) >= 30:
                    out.append({"text": sent, "src": "wiki_filled"})
                    n += 1
            elif len(q) >= 15 and len(ans) >= 1:
                out.append({"text": "Question: %s\nAnswer: %s" % (q, ans), "src": "cloze"})
                n += 1
        stats["natural_filled"] = n

    op = os.path.join(HERE, "clean_text.jsonl")
    with open(op, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chars = sum(len(r["text"]) for r in out)
    print("clean docs:", len(out), "chars %.1fM (%.1f MB)" % (chars/1e6, os.path.getsize(op)/1e6),
          stats, flush=True)


if __name__ == "__main__":
    main()

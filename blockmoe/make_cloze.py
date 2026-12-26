# -*- coding: utf-8 -*-
"""Turn the 39,774 REAL Wikipedia dump articles into tens of thousands of
unique question->short-answer pairs (cloze), no templates for answers.

Each sample: pick a factual sentence containing a proper noun / number,
blank that exact entity, question = topic + sentence with ____, answer = entity.
Excludes the physical heldout articles by title to prevent leakage.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "corpus", "wiki_docs.jsonl")
OUT = os.path.join(HERE, "seed_cloze.jsonl")
PER_ARTICLE = 2

STOP = {"the","and","for","that","with","from","this","have","were","are","was",
        "but","not","they","its","his","her","their","which","who","when","where",
        "into","over","after","before","between","during","under","about","also",
        "first","second","third","one","two","three","new","old","year","years"}


def clean_wiki(s):
    # [[link|label]] -> label ; [[link]] -> link ; remove italics/bold markup
    s = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\{\{[^{}]*\}\}", " ", s)          # drop wiki templates
    s = s.replace("''", "").replace("<sub>", "").replace("</sub>", "")
    s = re.sub(r"\s+", " ", s).strip()
    # drop lines with leftover broken markup from truncated dumps
    if "[[" in s or "{{" in s or "}}" in s:
        return ""
    return s


def candidates(sentence):
    # proper nouns and 4-digit years/numbers
    words = re.findall(r"\b[A-Z][a-z]{2,}\b|\b1[0-9]{3}\b|\b20[0-2][0-9]\b", sentence)
    return [w for w in words if w.lower() not in STOP and len(w) >= 3]


def main():
    if not os.path.exists(SRC):
        print("no wiki_docs.jsonl"); return
    # titles of heldout articles (from heldout_fixed "Topic: <title>\n")
    held_titles = set()
    hf = os.path.join(HERE, "heldout_fixed.jsonl")
    if os.path.exists(hf):
        for l in open(hf, encoding="utf-8-sig"):
            try: r = json.loads(l)
            except: continue
            p = r.get("prompt", "")
            if p.startswith("Topic:"):
                held_titles.add(p[6:].strip().lower())

    n = 0; skipped = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for line in open(SRC, encoding="utf-8-sig"):
            try: r = json.loads(line)
            except: continue
            topic = r.get("prompt", "")[6:].strip()
            if topic.lower() in held_titles:
                skipped += 1; continue
            text = clean_wiki(r.get("response", ""))
            if not text:
                continue
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text)
                     if 45 < len(s) < 260 and "[[" not in s and "{{" not in s]
            made = 0
            for s in sents:
                cands = candidates(s)
                if not cands:
                    continue
                # prefer a distinctive (longest) entity, never the article topic
                # (topic already appears in the question -> would leak the answer)
                cands = [w for w in cands if w.lower() != topic.lower()]
                if not cands:
                    continue
                ans = max(cands, key=len)
                q = s.replace(ans, "____", 1)
                if "____" not in q or ans.lower() in q.lower():
                    continue
                prompt = "Q: In the article about %s, complete the sentence: %s\nA:" % (topic, q)
                f.write(json.dumps({"domain": "cloze", "prompt": prompt,
                                    "response": ans, "source": "wiki_cloze"},
                                   ensure_ascii=False) + "\n")
                n += 1; made += 1
                if made >= PER_ARTICLE:
                    break
    print("wrote %d cloze Q&A pairs, skipped %d heldout articles" % (n, skipped))


if __name__ == "__main__":
    main()

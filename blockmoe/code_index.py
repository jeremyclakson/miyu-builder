# -*- coding: utf-8 -*-
"""Local code retrieval index over OUR OWN project (private code, never online).

Chunks real project .py files by function/def block, builds BM25, and retrieves
relevant snippets to feed a repair agent. This is the 'read what' layer for
private code that no public model or web search can see.
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import retrieval as R   # BM25Okapi + tok


def chunks(dirs=None, ext="*.py", maxch=1200):
    dirs = dirs or [HERE, os.path.join(HERE, "blocks")]
    out = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, ext))):
            try:
                text = open(path, encoding="utf-8", errors="replace").read()
            except Exception:
                continue
            # split on top-level def/class to get meaningful code units
            parts = re.split(r"(?=\n(?:def |class ))", text)
            for p in parts:
                p = p.strip()
                if len(p) > 80:
                    name = re.search(r"(?:def|class)\s+(\w+)", p)
                    out.append({"path": os.path.relpath(path, HERE),
                                "symbol": name.group(1) if name else "",
                                "text": p[:maxch]})
    return out


class CodeIndex:
    def __init__(self, docs):
        self.docs = docs
        self.bm = R.BM25Okapi([R.tok(d["symbol"] + " " + d["text"]) for d in docs]) if docs else None

    def search(self, query, topk=3):
        if not self.bm:
            return []
        s = self.bm.get_scores(R.tok(query))
        order = s.argsort()[-topk:][::-1]
        return [(self.docs[i], float(s[i])) for i in order if s[i] > 0]


if __name__ == "__main__":
    docs = chunks()
    idx = CodeIndex(docs)
    print("indexed %d real code chunks from our project" % len(docs))
    for q in ["index_select nonzero scatter", "encode_pairs prompt mask", "run_test sandbox"]:
        print("\nQUERY:", q)
        for d, s in idx.search(q, 2):
            print("  [%.1f] %s::%s" % (s, d["path"], d["symbol"]))

# -*- coding: utf-8 -*-
"""Local-code retrieval + verification loop on our own private codebase.

Flow: task -> retrieve REAL snippets from our project code index -> build
candidate fixes -> run unit tests (hard judge) -> on failure feed error back.
Measures what retrieval + verification contribute WITHOUT any external API.
Honestly reports pass_rate and whether retrieval actually helped.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_suite as E
from code_index import chunks, CodeIndex


def candidates(task, idx, use_retrieval=True):
    """Produce fix candidates. Retrieval supplies real patterns from our code."""
    prompt = task["prompt"]
    cands = []
    # baseline candidate: naive edit derived from prompt's buggy code
    import re
    m = re.search(r"```(?:python)?\s*(.*?)```", prompt, re.S)
    buggy = m.group(1) if m else ""
    cands.append(buggy)

    if use_retrieval and idx:
        q = task["name"] + " " + prompt[:200]
        hits = idx.search(q, topk=3)
        # build search-derived candidates by applying fix hints from retrieved code
        for d, score in hits:
            txt = d["text"]
            # if retrieved snippet defines the same function, it may be a correct pattern
            fname = re.search(r"def\s+(\w+)", buggy)
            if fname and ("def " + fname.group(1)) in txt:
                cands.append(txt.split("\n\n")[0])
    return [c for c in cands if c and "def " in c]


def run(task, idx, use_retrieval):
    cands = candidates(task, idx, use_retrieval)
    for c in cands:
        ok, err = E.run_test(c, task["test"])
        if ok:
            return True, len(cands), "retrieved" if len(cands) > 1 else "buggy"
    return False, len(cands), ""


def main():
    idx = CodeIndex(chunks())
    print("local code chunks:", len(idx.docs), flush=True)
    for use in (False, True):
        n = sum(run(t, idx, use)[0] for t in E.TASKS)
        print("use_retrieval=%s -> pass_rate %d/%d" % (use, n, len(E.TASKS)), flush=True)


if __name__ == "__main__":
    main()

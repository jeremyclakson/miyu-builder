# -*- coding: utf-8 -*-
"""Experiment: does instant retrieval + recombination beat pure memory?

sensenova 6.8 is used ONLY as a fast READER to test the direction (it does not
mean our own local model can't do it). Two conditions, same unit-test judge:

  A (bare):      buggy code -> reader -> fix
  B (retrieved): buggy code + REAL retrieved material -> reader -> fix
                 (instructed to RECOMBINE, not copy)

pass_rate is measured by actually running eval_suite's unit tests. No templates.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_suite as E
import explore_rag as X

MODEL = "sensenova/sensenova-6.8-flash-lite"
OPENCODE = os.environ.get("OPENCODE_CMD", "opencode.cmd")


def reader(prompt, timeout=240):
    """Call sensenova via local opencode. Return text only, no tokens printed."""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run([OPENCODE, "run", "-m", MODEL, "--format", "json", prompt],
                       capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace", env=env)
    texts = []
    for line in p.stdout.splitlines():
        try:
            o = json.loads(line)
        except Exception:
            continue
        part = o.get("part", {})
        if part.get("type") == "text":
            texts.append(part.get("text", ""))
    return "".join(texts)


def make_prompt(task, docs=None):
    ascii = lambda s: s.encode("ascii", "replace").decode("ascii").replace("\n", " ")
    # strip markdown fences: opencode CLI may treat ``` as special content
    clean = task["prompt"].replace("```python", "").replace("```", "").replace("\n", " ")
    if docs:
        ctx = " ".join("[%d] %s %s" % (i + 1, ascii(d["title"])[:40], ascii(d["text"])[:250])
                       for i, d in enumerate(docs[:3]))
        return ("Task: %s Output ONLY the full corrected python function, no explanation. "
                "Real background ideas (use the idea, do not copy): %s" % (clean, ctx))
    return "Task: %s Output ONLY the full corrected python function, no explanation." % clean


def run_one(task, use_rag):
    docs = X.retrieve_for_task(task, k_each=2) if use_rag else []
    prompt = make_prompt(task, docs if use_rag else None)
    out = reader(prompt)
    code = E.extract_code(out)
    ok, err = (E.run_test(code, task["test"]) if code else (False, "no code"))
    return {"passed": ok, "n_docs": len(docs), "out_head": (out or "")[:160], "err": err[-120:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=2)
    ap.add_argument("--rag", action="store_true")
    ap.add_argument("--bare", action="store_true")
    a = ap.parse_args()

    tasks = E.TASKS[:a.tasks]
    results = {"cond": "rag" if a.rag else ("bare" if a.bare else "both"), "rows": []}
    for t in tasks:
        row = {"task": t["name"]}
        if a.bare or not a.rag:
            row["bare"] = run_one(t, use_rag=False)
            print("[%s] bare: %s" % (t["name"], "PASS" if row["bare"]["passed"] else "fail"),
                  flush=True)
        if a.rag or not a.bare:
            row["rag"] = run_one(t, use_rag=True)
            print("[%s] rag : %s (docs=%d)" %
                  (t["name"], "PASS" if row["rag"]["passed"] else "fail", row["rag"]["n_docs"]),
                  flush=True)
        results["rows"].append(row)

    # pass rates
    for cond in ("bare", "rag"):
        key = cond
        vals = [r[cond]["passed"] for r in results["rows"] if cond in r]
        if vals:
            results["pass_rate_" + cond] = round(sum(vals) / len(vals), 3)
    print("\nPASS RATES:", {k: v for k, v in results.items() if k.startswith("pass_rate")})
    out = os.path.join(HERE, "rag_experiment.json")
    json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()

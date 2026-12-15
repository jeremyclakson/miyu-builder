# -*- coding: utf-8 -*-
"""Executable evaluation for Kern: does generated code actually pass tests?

Not loss - real pass/fail by running unit tests in a temp dir. Supports pass@1
and pass@N (sample several candidates, keep any that passes) which is how a
small model competes with a big one on verifiable tasks.

Usage:
  python eval_suite.py --ckpt ckpt.pt [--samples 4] [--out eval.json]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TASKS = [
    {"name": "sumsq",
     "prompt": "This function has a bug (it should return the sum of squares):\n```python\ndef sumsq(xs):\n    s = 0\n    for x in xs:\n        s += x * 2\n    return s\n```\nFix the bug only.",
     "test": "from sol import sumsq\nassert sumsq([1,2,3])==14\nassert sumsq([])==0\nassert sumsq([-2,2])==8"},
    {"name": "is_sorted",
     "prompt": "This checks if a list is sorted, but it is wrong:\n```python\ndef is_sorted(xs):\n    for i in range(len(xs)):\n        if xs[i] > xs[i+1]:\n            return False\n    return True\n```\nIt crashes or gives wrong results. Fix only the bug.",
     "test": "from sol import is_sorted\nassert is_sorted([1,2,3])\nassert not is_sorted([3,1,2])\nassert is_sorted([])\nassert is_sorted([1])"},
    {"name": "factorial",
     "prompt": "Fix this factorial (it should return 1 for n<=1):\n```python\ndef fact(n):\n    r = 0\n    for i in range(1, n+1):\n        r *= i\n    return r\n```\nFix the bug only.",
     "test": "from sol import fact\nassert fact(0)==1\nassert fact(1)==1\nassert fact(5)==120"},
    {"name": "count_vowels",
     "prompt": "This counts vowels but returns wrong values:\n```python\ndef count_vowels(s):\n    return sum(1 for c in s if c in 'aeiou')\n```\nIt must be case-insensitive. Fix only the bug.",
     "test": "from sol import count_vowels\nassert count_vowels('AEiou')==5\nassert count_vowels('xyz')==0"},
    {"name": "reverse",
     "prompt": "This should reverse a string but does not:\n```python\ndef rev(s):\n    return s\n```\nFix only the bug.",
     "test": "from sol import rev\nassert rev('abc')=='cba'\nassert rev('')==''"},
    {"name": "max_idx",
     "prompt": "This returns the max value, but it should return its index:\n```python\ndef max_idx(xs):\n    return max(xs)\n```\nFix only the bug.",
     "test": "from sol import max_idx\nassert max_idx([3,9,4])==1\nassert max_idx([7])==0"},
]


def extract_code(text):
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    code = m.group(1) if m else text
    if "def " not in code:
        return None
    return code


def run_test(code, test):
    """Return (passed, output) so the failure message can be fed back."""
    d = tempfile.mkdtemp(prefix="ev_")
    try:
        open(os.path.join(d, "sol.py"), "w", encoding="utf-8").write(code)
        open(os.path.join(d, "t.py"), "w", encoding="utf-8").write(test)
        r = subprocess.run([sys.executable, "t.py"], cwd=d, capture_output=True, text=True, timeout=30)
        return r.returncode == 0, (r.stdout + r.stderr)[-800:]
    except Exception as e:
        return False, str(e)
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


def eval_task(policy, task, samples=1, repair_rounds=0):
    """generate -> test -> on failure feed the error back -> retry.
    Returns (passed, rounds_used, attempts)."""
    prompt = task["prompt"]
    attempts = 0
    err = ""
    for rnd in range(repair_rounds + 1):
        for _ in range(samples):
            out = policy(prompt)
            attempts += 1
            code = extract_code(out)
            if not code:
                err = "no code block found"
                continue
            ok, err = run_test(code, task["test"])
            if ok:
                return True, rnd, attempts
        prompt = (task["prompt"] + "\n\nThe test failed with:\n" + err[-500:] +
                  "\nFix it, output the full corrected code.")
    return False, repair_rounds, attempts


def infer_cfg(sd):
    d = sd["blocks.0.net.0.weight"].shape[1]
    ff = sd["blocks.0.net.0.weight"].shape[0]
    nblocks = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    return d, ff, nblocks


def load_model(ckpt):
    from bsmodel import BlockMoE
    ck = torch.load(ckpt, map_location="cpu")
    sd = ck["model"]
    d, ff, nblocks = infer_cfg(sd)
    vocab = sd["emb.weight"].shape[0]
    maxlen = sd["pos.weight"].shape[0]
    model = BlockMoE(vocab, d=d, ff=ff, n_blocks=nblocks, top_k=1, maxlen=maxlen)
    model.load_state_dict(sd)
    model.eval()
    return model, maxlen


@torch.no_grad()
def generate(model, prompt, max_new=200):
    ids = [b + 1 for b in prompt.encode("utf-8")][-max(1, model.pos.num_embeddings // 2):]
    for _ in range(max_new):
        x = torch.tensor([ids[-model.pos.num_embeddings:]])
        logits = model(x)
        nxt = int(logits[0, -1].argmax())
        if nxt == 0:
            break
        ids.append(nxt)
    out = bytes(max(0, i - 1) for i in ids)
    return out.decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--repair-rounds", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model, maxlen = load_model(a.ckpt)
    policy = lambda p: generate(model, p)
    res = []
    for t in TASKS:
        ok, rnd, att = eval_task(policy, t, samples=a.samples, repair_rounds=a.repair_rounds)
        res.append({"task": t["name"], "passed": ok, "rounds": rnd, "attempts": att})
        print("%-14s passed=%s rounds=%d attempts=%d" % (t["name"], ok, rnd, att), flush=True)
    summary = {"pass_rate": sum(r["passed"] for r in res) / len(res),
               "with_repair": True, "tasks": res}
    print(json.dumps({"pass_rate": summary["pass_rate"]}))
    if a.out:
        json.dump(summary, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

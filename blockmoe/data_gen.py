# -*- coding: utf-8 -*-
"""Generate multi-domain training data from the Nvidia API (OpenAI-compatible).

- Key is read ONLY from the environment: NVIDIA_API_KEY (never written to disk).
- Hard rate limit: 35 requests / minute (token bucket), per the agreed quota.
- Domain quotas keep one domain from eating the whole budget.
- The teacher model is given explicit tool/format constraints; we keep its raw
  answer (no silent rewrite) and validate structured domains locally.

Usage:
  set NVIDIA_API_KEY=...        (or export in bash)
  python data_gen.py --out data.jsonl --per-domain 20
"""
import argparse
import collections
import json
import os
import sys
import time

import requests

API = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = os.environ.get("NVIDIA_MODEL", "moonshotai/kimi-k3.1-pro")
RPM = 35


class RateLimiter:
    """Token bucket: at most `rpm` requests in any rolling 60s window."""

    def __init__(self, rpm):
        self.rpm = rpm
        self.stamps = collections.deque()

    def wait(self):
        now = time.time()
        while self.stamps and now - self.stamps[0] > 60:
            self.stamps.popleft()
        if len(self.stamps) >= self.rpm:
            sleep = 60 - (now - self.stamps[0]) + 0.05
            if sleep > 0:
                time.sleep(sleep)
            return self.wait()
        self.stamps.append(time.time())


# Uses a fixed-fraction of the budget per domain (agreed split).
DOMAINS = [
    {
        "name": "instruct", "share": 0.25,
        "system": "You are a concise, precise assistant. Follow the instruction exactly.",
        "user": "Explain in 2-3 sentences why a user's request can be ambiguous, "
                "and give one concrete clarifying question you would ask.",
    },
    {
        "name": "code", "share": 0.20,
        "system": "You write correct, minimal code and nothing else.",
        "user": "Write a Python function `chunk(xs, n)` that splits a list into "
                "consecutive chunks of size n (last may be shorter). Include a docstring.",
    },
    {
        "name": "math", "share": 0.15,
        "system": "You solve step by step, then give the final answer after 'ANSWER:'.",
        "user": "Compute 37*48 - 19*21 showing the arithmetic.",
    },
    {
        "name": "qa", "share": 0.20,
        "system": "Answer briefly and factually. If unsure, say so.",
        "user": "What is the difference between a list and a tuple in Python?",
    },
    {
        "name": "tool_json", "share": 0.15,
        "system": "You are a tool-calling planner. Respond with STRICT JSON only, "
                  "matching exactly {\"tool\": <one of t0..t4>, \"args\": {\"<field>\": \"<value>\"}} "
                  "where field is one of city,date,lang,mode,user and value must be a valid "
                  "string. No prose, no markdown.",
        "user": "User says: 'book me a flight to Beijing today'. Emit the tool call JSON.",
    },
    {
        "name": "vision_caption", "share": 0.05,
        "system": "Describe a synthetic 16x16 black/white shape image in one sentence. "
                  "Use only: circle, square, triangle, rectangle, cross, diamond, ring, hline; "
                  "plus small/large and a position left/center/right.",
        "user": "Image: a ring shape, large, centered. Describe it.",
    },
]


def call_once(limiter, key, system, user, attempts=3):
    last = None
    for a in range(attempts):
        try:
            return _call_once(limiter, key, system, user)
        except Exception as e:
            last = e
            time.sleep(2 * (a + 1))
    raise last


def _call_once(limiter, key, system, user):
    limiter.wait()
    r = requests.post(
        API,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.8,
            "max_tokens": 512,
        },
        timeout=120,
    )
    r.raise_for_status()
    msg = r.json()["choices"][0]["message"]
    # reasoning models may leave 'content' empty and put text in reasoning_content
    return msg.get("content") or msg.get("reasoning_content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data.jsonl")
    ap.add_argument("--per-domain", type=int, default=20,
                    help="requests per domain (capped by the 35 rpm budget)")
    ap.add_argument("--max-total", type=int, default=120)
    args = ap.parse_args()

    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        print("ERROR: set NVIDIA_API_KEY in the environment", file=sys.stderr)
        return 2

    limiter = RateLimiter(RPM)
    total = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for dom in DOMAINS:
            want = int(args.per_domain * dom["share"] / 0.25)  # scale relative to 25% base
            want = max(1, want)
            for i in range(want):
                if total >= args.max_total:
                    break
                try:
                    resp = call_once(limiter, key, dom["system"], dom["user"])
                except Exception as e:  # keep going, log the failure
                    rec = {"domain": dom["name"], "error": str(e)[:300]}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    print("  %s FAILED: %s" % (dom["name"], str(e)[:120]), flush=True)
                    continue
                rec = {"domain": dom["name"], "model": MODEL,
                       "prompt": dom["user"], "response": resp}
                if dom["name"] == "tool_json":
                    try:
                        obj = json.loads(resp)
                        rec["json_valid"] = isinstance(obj, dict) and "tool" in obj and "args" in obj
                    except Exception:
                        rec["json_valid"] = False
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                total += 1
                print("[%d] %s ok" % (total, dom["name"]), flush=True)
    print("wrote %d samples to %s" % (total, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

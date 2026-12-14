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
# rotation list: first one that answers wins; a failing model is skipped
MODELS = [m.strip() for m in os.environ.get(
    "NVIDIA_MODELS",
    "stepfun-ai/step-5-preview,minimaxai/minimax-m3.1-flash,"
    "nvidia/nemotron-3.5-lightning-30b-a3b,mistralai/mistral-large-4-1t-a52b").split(",") if m.strip()]
MODEL = os.environ.get("NVIDIA_MODEL", MODELS[0] if MODELS else "")
_cur = {"i": 0}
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


# CORRECTION-ONLY tasks: the model may fix errors but must NOT rewrite the text.
# Each record stores the original so "did not touch the original" is auditable.
FIX_RULE = ("Fix ONLY the errors. Do NOT rewrite, rephrase, shorten or restyle anything else. "
            "Keep every correct part byte-for-byte identical. Output only the corrected text.")
DOMAINS = [
    {
        "name": "fix_code", "share": 0.25,
        "system": "You fix exactly one bug in code. " + FIX_RULE,
        "user": "This function has a bug (it should return the sum of squares):\n"
                "```python\ndef sumsq(xs):\n    s = 0\n    for x in xs:\n        s += x * 2\n    return s\n```\n"
                "Fix the bug only.",
    },
    {
        "name": "fix_json", "share": 0.25,
        "system": "You repair malformed JSON. " + FIX_RULE +
                  " Target shape: {\"tool\": <t0..t4>, \"args\": {\"city|date|lang|mode|user\": <string>}}.",
        "user": "Repair this into valid JSON of the target shape, keeping valid values:\n"
                "{\"tool\": t2, \"args\": {\"city\": \"Beijing\", \"date\": \"today\",}}",
    },
    {
        "name": "fix_text", "share": 0.25,
        "system": "You correct spelling and grammar only. " + FIX_RULE,
        "user": "The code have a bug and it dont works when the list are empty. "
                "It should returns zero insted of crash.",
    },
    {
        "name": "fix_logic", "share": 0.25,
        "system": "You find and fix the one logical error. " + FIX_RULE,
        "user": "This checks if a list is sorted, but it is wrong:\n"
                "```python\ndef is_sorted(xs):\n    for i in range(len(xs)):\n        if xs[i] > xs[i+1]:\n            return False\n    return True\n```\n"
                "It crashes or gives wrong results. Fix only the bug.",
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
    """Try the rotation list starting at the current model; advance on failure."""
    last = None
    for _ in range(len(MODELS)):
        m = MODELS[_cur["i"] % len(MODELS)]
        limiter.wait()
        try:
            r = requests.post(
                API,
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                json={"model": m,
                      "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": user}],
                      "temperature": 0.8, "max_tokens": 2048},
                timeout=180,
            )
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            txt = msg.get("content") or ""
            if not txt.strip():
                raise RuntimeError("empty content from %s" % m)
            return txt, m
        except Exception as e:
            last = e
            _cur["i"] += 1          # rotate to the next model
    raise last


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
                    resp, used = call_once(limiter, key, dom["system"], dom["user"])
                except Exception as e:  # keep going, log the failure
                    rec = {"domain": dom["name"], "error": str(e)[:300]}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    print("  %s FAILED: %s" % (dom["name"], str(e)[:120]), flush=True)
                    continue
                rec = {"domain": dom["name"], "model": used,
                       "prompt": dom["user"], "original": dom["user"],
                       "response": resp}
                if dom["name"] == "fix_json":
                    try:
                        obj = json.loads(resp)
                        rec["json_valid"] = isinstance(obj, dict) and "tool" in obj and "args" in obj
                    except Exception:
                        rec["json_valid"] = False
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                total += 1
                print("[%d] %s ok (%s)" % (total, dom["name"], used), flush=True)
    print("wrote %d samples to %s" % (total, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""Generate correction-only data with opencode FREE models (no API key).

Runs each prompt in an EMPTY temp dir (so the agent cannot wander the repo),
uses --format json, extracts only text parts, rotates models on failure.
Writes the same JSONL format as data_gen.py.

Usage: python data_gen_opencode.py --out data.jsonl --per-domain 2
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_gen import DOMAINS

MODELS = [m.strip() for m in os.environ.get(
    "OPENCODE_MODELS",
    "opencode/hy4-flash-free,opencode/big-pickle,opencode/nemotron-3.5-lightning-free,"
    "opencode/glm-5.3-flash-free,sensenova/sensenova-6.8-flash-lite").split(",") if m.strip()]

BAD_START = ("please provide", "please paste", "i need", "i don't", "i do not",
             "could you", "sure,", "here is", "here's", "explanation")


def validate(dom, text):
    """Reject weak-model non-answers so the rotation tries another model."""
    t = (text or "").strip()
    if len(t) < 8 or t.lower().startswith(BAD_START):
        return False
    if dom == "fix_json":
        try:
            import json as _j
            _j.loads(t[t.find("{"): t.rfind("}") + 1])
            return True
        except Exception:
            return False
    if dom in ("fix_code", "fix_logic"):
        return ("def " in t) or ("```" in t)
    return True


def _argv(model, prompt, auto=False):
    exe = shutil.which("opencode") or "opencode"
    base = ["run", "-m", model, "--format", "json"] + (["--auto"] if auto else []) + [prompt]
    if os.name == "nt" and exe.lower().endswith((".cmd", ".bat")):
        return ["cmd", "/c", exe] + base
    return [exe] + base


def call_in(prompt, model, cwd, auto=False, timeout=600):
    """Run opencode in a GIVEN directory (lets the agent edit files there)."""
    r = subprocess.run(_argv(model, prompt, auto), cwd=cwd, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=timeout)
    texts = []
    for line in (r.stdout or "").splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("type") == "text":
            texts.append(ev.get("part", {}).get("text", ""))
    return "".join(texts).strip(), r.returncode


_failed = set()


def call(prompt, model, timeout=120):
    d = tempfile.mkdtemp(prefix="oc_")
    try:
        r = subprocess.run(_argv(model, prompt), cwd=d, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=timeout)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    texts = []
    for line in (r.stdout or "").splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("type") == "text":
            texts.append(ev.get("part", {}).get("text", ""))
    txt = "".join(texts).strip()
    if not txt:
        raise RuntimeError("empty output (%s) rc=%d %s" % (model, r.returncode, (r.stderr or "")[:120]))
    return txt


def _safe(s):
    return str(s).encode("ascii", "replace").decode()


def call_rotating(prompt, dom="fix_text"):
    """Try live models; a model that failed is skipped for the rest of the run
    (so we don't pay its timeout on every sample). If all are cooling down,
    clear the cooldown and try once more."""
    last = None
    order = [m for m in MODELS if m not in _failed]
    if not order:
        _failed.clear()
        order = list(MODELS)
    for m in order:
        try:
            txt = call(prompt, m)
            if not validate(dom, txt):
                raise RuntimeError("output rejected by validator (%s)" % m)
            return txt, m
        except Exception as e:
            last = e
            _failed.add(m)
            print("  model failed: %s" % _safe(str(e))[:100], flush=True)
    raise last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data.jsonl")
    ap.add_argument("--per-domain", type=int, default=2)
    ap.add_argument("--max-total", type=int, default=20)
    args = ap.parse_args()
    # domain plan written by planner.py (if any) instead of the hardcoded list
    plan_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PLAN_next.json")
    if os.path.exists(plan_path):
        plan = json.load(open(plan_path, encoding="utf-8"))
        byname = {d["name"]: d for d in DOMAINS}
        doms = [(byname[x["name"]], int(x.get("samples", args.per_domain)))
                for x in plan.get("domains", []) if x.get("name") in byname]
        print("using plan:", ", ".join("%s x%d" % (d["name"], c) for d, c in doms), flush=True)
    else:
        doms = [(d, args.per_domain) for d in DOMAINS]
    total = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for dom, count in doms:
            for _ in range(count):
                if total >= args.max_total:
                    break
                try:
                    resp, used = call_rotating(
                        dom["system"] + "\n\n" + dom["user"] +
                        "\n\nExample of the expected format:\n"
                        "INPUT: <the text above>\nOUTPUT: <the same text with only the errors fixed>\n\n"
                        "Now output ONLY the corrected text. No explanation, no preamble, "
                        "do not ask for the input - it is already given above.",
                        dom["name"])
                except Exception as e:
                    f.write(json.dumps({"domain": dom["name"], "error": str(e)[:300]}, ensure_ascii=False) + "\n")
                    print("  %s FAILED: %s" % (dom["name"], _safe(str(e))[:100]), flush=True)
                    continue
                rec = {"domain": dom["name"], "model": used,
                       "prompt": dom["user"], "original": dom["user"], "response": resp}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                total += 1
                print("[%d] %s ok (%s)" % (total, dom["name"], used), flush=True)
                time.sleep(1)
    print("wrote %d samples to %s" % (total, args.out))
    if total == 0:
        # quota/API exhausted: leave a marker so the relay stops instead of looping
        open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "STOP"), "w").write(
            "data generation produced 0 samples (quota or API failure)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

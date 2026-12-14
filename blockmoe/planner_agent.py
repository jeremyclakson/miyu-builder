# -*- coding: utf-8 -*-
"""Agentic planner: the free model ACTS in a sandbox container (writes files)
instead of returning JSON to parse.

It gets a scratch dir with results.json + TASK.md, is told to create
PLAN_next.json and HANDOFF.md using its tools (--auto), and we then VALIDATE
what it wrote before accepting it. Guards:
  - domain whitelist, samples clamped to 2..64
  - reset only allowed when generalization_gap is large (no drift into retraining)
  - bounded attempts (one per model) so it cannot burn quota
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data_gen import DOMAINS
from data_gen_opencode import MODELS, call_in
from planner import NAMES, load_metrics

CATALOG = "\n".join("- %s: %s" % (d["name"], d["user"][:110]) for d in DOMAINS)

TASK = """You are an autonomous agent in a container. Use your file tools to DO the job,
do not just explain.

Available training domains:
%s

Last round metrics (may be empty):
%s

Create these two files in the current directory:
1) PLAN_next.json  exactly like:
   {"domains":[{"name":"fix_code","samples":40}],"reset":false}
   - name must be one of: %s
   - samples 2..64; give more to weak domains
   - reset=true only if the model is clearly not learning (heldout much worse than train)
2) HANDOFF.md  a short note: what you chose and why (3-6 lines).

Do not touch other files. When both files exist, stop.
""" % (CATALOG, "%METRICS%", NAMES)


def validate(plan, metrics_txt):
    if not isinstance(plan, dict) or not isinstance(plan.get("domains"), list):
        return None
    out = []
    for x in plan["domains"]:
        if isinstance(x, dict) and x.get("name") in NAMES:
            try:
                s = int(x.get("samples", 20))
            except Exception:
                s = 20
            out.append({"name": x["name"], "samples": max(2, min(64, s))})
    if not out:
        return None
    reset = bool(plan.get("reset", False))
    # drift guard: only allow a reset when there is a real generalization gap
    try:
        gap = float(json.loads(metrics_txt).get("generalization_gap", 0) or 0)
    except Exception:
        gap = 0.0
    if reset and gap <= 0.3:
        reset = False
    return {"domains": out, "reset": reset}


def main():
    metrics = load_metrics()
    work = tempfile.mkdtemp(prefix="plan_")
    try:
        if os.path.exists(os.path.join(HERE, "results.json")):
            shutil.copy(os.path.join(HERE, "results.json"), work)
        open(os.path.join(work, "TASK.md"), "w", encoding="utf-8").write(
            TASK.replace("%METRICS%", metrics))
        task = TASK.replace("%METRICS%", metrics)
        accepted = None
        used = None
        for m in MODELS:                      # bounded: one attempt per model
            try:
                call_in(task, m, work, auto=True)
            except Exception as e:
                print("planner agent failed on %s: %s" % (m, str(e)[:100]), flush=True)
                continue
            pp = os.path.join(work, "PLAN_next.json")
            if os.path.exists(pp):
                try:
                    accepted = validate(json.load(open(pp, encoding="utf-8")), metrics)
                except Exception:
                    accepted = None
            if accepted:
                used = m
                break
        if not accepted:
            accepted = {"domains": [{"name": n, "samples": 40} for n in NAMES], "reset": False}
            used = "fallback"
        accepted["model"] = used
        json.dump(accepted, open(os.path.join(HERE, "PLAN_next.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        hp = os.path.join(work, "HANDOFF.md")
        handoff = open(hp, encoding="utf-8").read() if os.path.exists(hp) else "(planner wrote no handoff)"
        open(os.path.join(HERE, "HANDOFF.md"), "w", encoding="utf-8").write(
            "# Handoff (agent-planned)\n\n- model: %s\n- reset: %s\n- domains: %s\n\n%s\n\n## metrics\n```json\n%s\n```\n"
            % (used, accepted["reset"], ", ".join("%s x%d" % (d["name"], d["samples"]) for d in accepted["domains"]),
               handoff[:1500], metrics))
        if accepted["reset"]:
            open(os.path.join(HERE, "RESET"), "w").write("1")
        print("plan:", json.dumps(accepted, ensure_ascii=False)[:300], flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""Let a free model plan the next training round and write the handoff doc.

Inputs: last results.json (heldout per domain, if present) + the domain catalog.
Output: blockmoe/PLAN_next.json  {domains:[{name,samples}], reset:bool, handoff:str}
        blockmoe/HANDOFF.md
If the model fails or returns junk, a safe default plan is written instead.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_gen import DOMAINS
from data_gen_opencode import call_rotating

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "PLAN_next.json")
HANDOFF = os.path.join(HERE, "HANDOFF.md")
RESULT = os.path.join(HERE, "results.json")

NAMES = [d["name"] for d in DOMAINS]
CATALOG = "\n".join("- %s: %s" % (d["name"], d["user"][:120]) for d in DOMAINS)

def build_prompt(metrics):
    return ("""You are the training planner for a small block-sparse model.
Available domains:
%s

Last round metrics (may be empty):
%s

Decide next round:
- keep a domain only if it is useful (heldout loss falling or unknown)
- drop a domain whose heldout loss is clearly worse than its train loss and not improving
- if nothing is improving, set reset=true to retrain from scratch
- choose samples per domain between 2 and 64 (more data for weak domains)

Reply with ONLY this json (no markdown), names must be one of %s:
{"domains":[{"name":"<domain>","samples":<2-64>}],"reset":<true|false>,"handoff":"<3-6 lines: what was decided and why>"}
""" % (CATALOG, metrics, NAMES))


def load_metrics():
    if not os.path.exists(RESULT):
        return "{}"
    d = json.load(open(RESULT, encoding="utf-8"))
    keep = {k: d.get(k) for k in ("heldout_per_domain_loss", "train_per_domain_loss",
                                 "routing_accuracy", "forgetting_delta", "heldout_mean",
                                 "train_mean", "generalization_gap") if k in d}
    return json.dumps(keep, ensure_ascii=False)


def parse_json(txt):
    """Robust: scan every '{' and keep the first decodable object with 'domains'.
    Weak models wrap JSON in prose/markdown, so a greedy regex is not enough."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(txt):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(txt[i:])
        except Exception:
            continue
        if isinstance(obj, dict) and "domains" in obj:
            return obj
    return None


def plan_from_prose(txt):
    """If the model only chats, still use what it said: which domains, how many
    samples, whether to reset. Returns None if it mentions no domain."""
    found = [n for n in NAMES if n in txt]
    if not found:
        return None
    nums = re.findall(r"\b(\d{1,2})\s*(?:samples|examples|条|per domain)", txt)
    s = int(nums[0]) if nums else 40
    low = txt.lower()
    reset = ("reset" in low or "from scratch" in low or "retrain" in low) and "not reset" not in low
    return {"domains": [{"name": n, "samples": max(2, min(64, s))} for n in found],
            "reset": reset, "handoff": txt[:600]}


def main():
    metrics = load_metrics()
    plan = None
    try:
        txt, used = call_rotating(build_prompt(metrics), "fix_text")
        plan = parse_json(txt)
        if not plan:
            print("planner raw output (retrying as json):", txt[:200].replace("\n", " "), flush=True)
            fix = ("Convert the following into ONLY the required JSON object, no words before or after.\n"
                   "Required shape (example):\n"
                   '{"domains":[{"name":"fix_code","samples":20},{"name":"fix_json","samples":20}],'
                   '"reset":false,"handoff":"kept all domains; 20 samples each"}\n'
                   "Allowed domain names: %s\nOriginal answer:\n%s" % (NAMES, txt[:1500]))
            txt2, used = call_rotating(fix, "fix_text")
            plan = parse_json(txt2) or plan_from_prose(txt2) or plan_from_prose(txt)
    except Exception as e:
        print("planner model failed:", str(e)[:120], flush=True)
        used = "fallback"
    valid = []
    if plan and isinstance(plan.get("domains"), list):
        for x in plan["domains"]:
            if x.get("name") in NAMES:
                valid.append({"name": x["name"],
                              "samples": max(2, min(64, int(x.get("samples", 20))))})
    if not valid:
        valid = [{"name": n, "samples": 40} for n in NAMES]
        plan = {"reset": False,
                "handoff": "fallback: all domains, 40 samples each (planner model returned no usable JSON)"}
    out = {"domains": valid, "reset": bool(plan.get("reset", False)), "model": used}
    json.dump(out, open(PLAN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    handoff = plan.get("handoff", "")
    open(HANDOFF, "w", encoding="utf-8").write(
        "# Handoff (auto-planned)\n\n"
        "- planner model: %s\n- reset: %s\n- domains: %s\n\n## Notes\n%s\n\n## Last metrics\n```json\n%s\n```\n"
        % (used, out["reset"], ", ".join("%s x%d" % (d["name"], d["samples"]) for d in valid),
           handoff, metrics))
    if out["reset"]:
        open(os.path.join(HERE, "RESET"), "w").write("1")
    print("plan:", json.dumps(out, ensure_ascii=False)[:300], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

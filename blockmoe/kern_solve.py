# -*- coding: utf-8 -*-
"""Persistent, non-destructive problem solving.

Rules encoded here:
  - never edit the user's files directly: work on a sandbox copy
  - keep trying with STRATEGIES (reproduce -> locate -> hypothesis -> verify),
    not random destructive commands
  - a bounded number of rounds, then a HANDOFF report (what was tried, evidence,
    what is blocking, next concrete step). It never says "go ask an API model".
  - destructive commands are blocked.

`solve()` takes a `policy(context)->str` so the trained model can be plugged in;
the selftest uses a fake policy to prove the loop does not give up early.
"""
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile

STRATEGIES = ["reproduce the failure", "locate the responsible code",
              "form one hypothesis and patch it", "verify and refine"]
BLOCK = ("rm -rf", "del /s", "format ", "shutdown", "mkfs", "diskpart")


def run(cmd, cwd, timeout=60):
    if any(b in cmd.lower() for b in BLOCK):
        return 1, "BLOCKED destructive command"
    try:
        r = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr)[-2000:]
    except Exception as e:
        return 1, str(e)


def snapshot(root):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            out[os.path.relpath(p, root)] = open(p, "rb").read()
    return out


def diff(before, after):
    out = []
    for k in sorted(set(before) | set(after)):
        a = before.get(k, b"").decode("utf-8", "replace").splitlines(True)
        b = after.get(k, b"").decode("utf-8", "replace").splitlines(True)
        if a != b:
            out += list(difflib.unified_diff(a, b, "a/" + k, "b/" + k))[:40]
    return "".join(out)


def context(task, log):
    parts = ["TASK: %s" % task]
    for e in log[-3:]:
        parts.append("[round %d | %s]\naction: %s\nobservation: %s"
                     % (e["round"], e["strategy"], json.dumps(e["action"], ensure_ascii=False)[:300],
                        e["observation"][:600]))
    return "\n\n".join(parts)


def solve(workdir, task, policy, test_cmd, rounds=4):
    sand = tempfile.mkdtemp(prefix="solve_")
    src = os.path.join(sand, "repo")
    shutil.copytree(workdir, src)
    before = snapshot(src)
    log = []
    solved = False
    try:
        for i in range(rounds):
            rc, err = run(test_cmd, src)
            if rc == 0:
                solved = True
                break
            out = policy(context(task, log))
            try:
                act = json.loads(out)
            except Exception:
                act = {"tool": "note", "args": {"text": out[:400]}}
            tool, args = act.get("tool"), act.get("args", {})
            if tool == "write":
                p = os.path.join(src, args.get("path", ""))
                if os.path.abspath(p).startswith(os.path.abspath(src)):
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    open(p, "w", encoding="utf-8").write(args.get("content", ""))
                    obs = "wrote %s" % args.get("path")
                else:
                    obs = "refused path outside sandbox"
            elif tool == "shell":
                _, obs = run(args.get("cmd", ""), src)
            else:
                obs = "noted"
            log.append({"round": i, "strategy": STRATEGIES[i % len(STRATEGIES)],
                        "action": act, "observation": obs})
        rc, err = run(test_cmd, src)
        solved = solved or rc == 0
        after = snapshot(src)
        report = {
            "task": task,
            "solved": solved,
            "rounds_used": len(log),
            "attempts": [{"round": e["round"], "strategy": e["strategy"],
                          "tool": e["action"].get("tool"),
                          "observation": e["observation"][:200]} for e in log],
            "patch": diff(before, after),
            "last_error": err[-800:] if not solved else "",
            "handoff": ("solved: apply the patch after review" if solved else
                        "not solved yet. Evidence above. Next concrete step: "
                        "narrow the failing assertion, then patch the function it names. "
                        "Nothing was changed in your files (sandbox only)."),
        }
        return report
    finally:
        shutil.rmtree(sand, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: kern_solve.py <repo_dir> <test_cmd> [policy_json_file]")
        sys.exit(0)
    # default policy: echo a note (no model); used only for plumbing tests
    rep = solve(sys.argv[1], "fix the failing tests", lambda c: json.dumps({"tool": "note", "args": {"text": c[-200:]}}),
                sys.argv[2])
    print(json.dumps({k: rep[k] for k in ("solved", "rounds_used", "handoff")}, ensure_ascii=False, indent=1))

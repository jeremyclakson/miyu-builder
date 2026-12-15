# -*- coding: utf-8 -*-
"""Prove the solve loop: keeps trying, sandboxed, and reports instead of quitting."""
import json
import os
import sys
import tempfile

sys.path.insert(0, r"D:\model\jiansu\blockmoe")
from kern_solve import solve

d = tempfile.mkdtemp(prefix="repo_")
buggy = "def f():\n    return 0\n"
open(os.path.join(d, "sol.py"), "w").write(buggy)
open(os.path.join(d, "t.py"), "w").write("from sol import f\nassert f() == 1\nprint('ok')\n")

calls = {"n": 0}


def fixing_policy(ctx):
    calls["n"] += 1
    if calls["n"] < 2:
        return json.dumps({"tool": "note", "args": {"text": "reproduced: f() returns 0"}})
    return json.dumps({"tool": "write", "args": {"path": "sol.py", "content": "def f():\n    return 1\n"}})


r1 = solve(d, "make the test pass", fixing_policy, "python t.py", rounds=4)
print("fixing policy -> solved=%s rounds=%d" % (r1["solved"], r1["rounds_used"]))

r2 = solve(d, "make the test pass", lambda c: json.dumps({"tool": "note", "args": {"text": "hmm"}}),
           "python t.py", rounds=3)
print("non-fixing policy -> solved=%s rounds=%d handoff=%r"
      % (r2["solved"], r2["rounds_used"], r2["handoff"][:60]))
print("user repo untouched:", open(os.path.join(d, "sol.py")).read() == buggy)

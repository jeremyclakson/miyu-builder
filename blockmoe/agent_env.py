# -*- coding: utf-8 -*-
"""Verifiable computer-control sandbox for the block model.

The model acts by emitting STRICT JSON actions:
  {"tool": "list|read|write|shell|finish", "args": {...}}
The environment executes them inside a throw-away sandbox directory and a
task-specific verifier checks the FINAL STATE (not the model's words).

This file also ships a scripted baseline policy per task, proving each task is
solvable, before any model is trained on it.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

TOOLS = {
    "list": {"path": "str"},
    "read": {"path": "str"},
    "write": {"path": "str", "content": "str"},
    "shell": {"cmd": "str"},
    "finish": {},
}
BLOCK = ("format ", "rm -rf /", "del /s", "shutdown", "mkfs", "diskpart")


class Sandbox:
    def __init__(self, root):
        self.root = root

    def _p(self, rel):
        p = os.path.normpath(os.path.join(self.root, rel))
        if not p.startswith(os.path.normpath(self.root)):
            raise ValueError("path escapes sandbox")
        return p

    def step(self, action):
        try:
            a = json.loads(action) if isinstance(action, str) else action
        except Exception:
            return "ERROR invalid json", False
        tool = a.get("tool")
        args = a.get("args", {}) or {}
        if tool not in TOOLS:
            return "ERROR unknown tool", False
        try:
            if tool == "finish":
                return "finished", True
            if tool == "list":
                p = self._p(args.get("path", "."))
                items = sorted(os.listdir(p)) if os.path.isdir(p) else [os.path.basename(p)]
                return " ".join(items), False
            if tool == "read":
                p = self._p(args["path"])
                return open(p, encoding="utf-8", errors="replace").read()[:4000], False
            if tool == "write":
                p = self._p(args["path"])
                os.makedirs(os.path.dirname(p) or self.root, exist_ok=True)
                open(p, "w", encoding="utf-8").write(args.get("content", ""))
                return "wrote %d bytes" % len(args.get("content", "")), False
            if tool == "shell":
                cmd = args["cmd"]
                low = cmd.lower()
                if any(b in low for b in BLOCK):
                    return "ERROR command blocked", False
                r = subprocess.run(cmd, cwd=self.root, shell=True, capture_output=True,
                                   text=True, timeout=30)
                out = (r.stdout + r.stderr)[-2000:]
                return "exit=%d\n%s" % (r.returncode, out), False
        except Exception as e:
            return "ERROR %s" % str(e)[:200], False
        return "ERROR", False


# ---------------- tasks with verifiable end states ----------------
def _w(root, name, text):
    p = os.path.join(root, name)
    os.makedirs(os.path.dirname(p) or root, exist_ok=True)
    open(p, "w", encoding="utf-8").write(text)


def setup_rename(root):
    for n in ["a.txt", "b.txt", "keep.md"]:
        _w(root, n, "x")


def verify_rename(root):
    files = set(os.listdir(root))
    return "a.md" in files and "b.md" in files and not ({"a.txt", "b.txt"} & files)


def setup_bug(root):
    _w(root, "sol.py", "def add(a, b):\n    return a - b  # BUG\n")
    _w(root, "test_sol.py", "from sol import add\nassert add(2,3)==5\nassert add(-1,1)==0\nprint('PASS')\n")


def verify_bug(root):
    r = subprocess.run([sys.executable, "test_sol.py"], cwd=root, capture_output=True, text=True)
    return r.returncode == 0 and "PASS" in r.stdout


def setup_extract(root):
    _w(root, "data.txt", "name=demo\nanswer=42\nunit=kg\n")


def verify_extract(root):
    p = os.path.join(root, "answer.txt")
    return os.path.exists(p) and open(p).read().strip() == "42"


def setup_find(root):
    for i in range(12):
        _w(root, "d%d/f%d.txt" % (i % 3, i), "noise %d\n" % i + ("TOKEN_XYZ" if i == 7 else ""))


def verify_find(root):
    p = os.path.join(root, "token.txt")
    return os.path.exists(p) and "TOKEN_XYZ" in open(p).read()


def dense_rename(root):
    files = set(os.listdir(root)) if os.path.isdir(root) else set()
    renamed = sum(1 for n in ("a.md", "b.md") if n in files)
    kept = 1.0 if "keep.md" in files else 0.0
    return 0.8 * renamed / 2 + 0.2 * kept


def dense_bug(root):
    p = os.path.join(root, "sol.py")
    if not os.path.exists(p):
        return 0.0
    src = open(p, encoding="utf-8", errors="replace").read()
    fixed = 1.0 if "a + b" in src.replace(" ", "") or "returna+b" in src.replace(" ", "") else 0.0
    r = subprocess.run([sys.executable, "test_sol.py"], cwd=root, capture_output=True, text=True) \
        if os.path.exists(os.path.join(root, "test_sol.py")) else None
    passed = 1.0 if (r and r.returncode == 0) else 0.0
    return 0.5 * fixed + 0.5 * passed


def dense_extract(root):
    p = os.path.join(root, "answer.txt")
    if not os.path.exists(p):
        return 0.0
    return 1.0 if open(p).read().strip() == "42" else 0.4


def dense_find(root):
    p = os.path.join(root, "token.txt")
    if not os.path.exists(p):
        return 0.0
    return 1.0 if "TOKEN_XYZ" in open(p).read() else 0.4


TASKS = {
    "rename_txt": (setup_rename, verify_rename, dense_rename),
    "fix_bug": (setup_bug, verify_bug, dense_bug),
    "extract_value": (setup_extract, verify_extract, dense_extract),
    "find_string": (setup_find, verify_find, dense_find),
}

# scripted baselines: prove each task is solvable with the action space
BASELINE = {
    "rename_txt": [
        {"tool": "shell", "args": {"cmd": "python -c \"import os;[os.rename(f,f[:-4]+'.md') for f in os.listdir('.') if f.endswith('.txt')]\""}},
        {"tool": "finish", "args": {}},
    ],
    "fix_bug": [
        {"tool": "read", "args": {"path": "sol.py"}},
        {"tool": "write", "args": {"path": "sol.py", "content": "def add(a, b):\n    return a + b\n"}},
        {"tool": "shell", "args": {"cmd": "python test_sol.py"}},
        {"tool": "finish", "args": {}},
    ],
    "extract_value": [
        {"tool": "read", "args": {"path": "data.txt"}},
        {"tool": "write", "args": {"path": "answer.txt", "content": "42"}},
        {"tool": "finish", "args": {}},
    ],
    "find_string": [
        {"tool": "shell", "args": {"cmd": "python -c \"import os,glob;t=[l for f in glob.glob('**/*.txt',recursive=True) for l in open(f,errors='ignore') if 'TOKEN_XYZ' in l];open('token.txt','w').write(' '.join(t))\""}},
        {"tool": "finish", "args": {}},
    ],
}


def run_task(name, policy):
    root = tempfile.mkdtemp(prefix="agt_")
    try:
        TASKS[name][0](root)
        sb = Sandbox(root)
        steps = 0
        for act in policy:
            _, done = sb.step(act)
            steps += 1
            if done:
                break
        ok = TASKS[name][1](root)
        return {"task": name, "solved": bool(ok), "steps": steps}
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    out = [run_task(n, BASELINE[n]) for n in TASKS]
    print(json.dumps(out, ensure_ascii=False))
    print("solved %d/%d by scripted baseline" % (sum(r["solved"] for r in out), len(out)))

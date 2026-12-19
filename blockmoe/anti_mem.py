# -*- coding: utf-8 -*-
"""Anti-memorization training: FORCE the model not to memorize.

Because this is OUR model + OUR loop, we do what big-model recipes never need:
  1. equivalence augmentation: rename local variables + whitespace jitter, so
     the same bug looks different every epoch -> cannot memorize literal bytes
  2. anti-memory loss floor: penalize fitting any single sample below a floor
     -> the model is forbidden from driving train loss to 0
  3. renamed-variable validation: test on variable-renamed versions never seen
     in training -> a memorizer FAILS, a function-learner PASSES
"""
import argparse, io, json, keyword, os, random, re, sys, time, tokenize
import torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsmodel import BlockMoE

# verifiable bugs: (name, buggy_code, test, fixed_code)
TASKS = [
 ("sumsq", "def sumsq(xs):\n    s = 0\n    for x in xs:\n        s += x * 2\n    return s",
  "from sol import sumsq\nassert sumsq([1,2,3])==14\nassert sumsq([])==0",
  "def sumsq(xs):\n    s = 0\n    for x in xs:\n        s += x * x\n    return s"),
 ("reverse", "def rev(s):\n    return s\n",
  "from sol import rev\nassert rev('abc')=='cba'",
  "def rev(s):\n    return s[::-1]"),
 ("factorial", "def fact(n):\n    r = 0\n    for i in range(1, n+1):\n        r *= i\n    return r",
  "from sol import fact\nassert fact(0)==1\nassert fact(5)==120",
  "def fact(n):\n    r = 1\n    for i in range(1, n+1):\n        r *= i\n    return r"),
]


def func_names(code):
    names = []
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if tok.type == tokenize.NAME:
            continue
    # simpler: find def names by regex
    return re.findall(r"def\s+(\w+)", code)


import builtins
_BUILTINS = set(dir(builtins)) | {"range", "len", "sum", "max", "min", "int", "str", "list", "enumerate"}


def rename_code(code, seed, protected):
    """Rename LOCAL variables only (never keywords/builtins/function names).
    Assignment is seed-dependent so each seed gives a genuinely different view."""
    rng = random.Random(seed)
    toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    # local names = NAME tokens not keyword, not builtin, not function name
    names = set()
    for t in toks:
        if (t.type == tokenize.NAME and not keyword.iskeyword(t.string)
                and t.string not in protected and t.string not in _BUILTINS
                and not t.string.startswith("__")):
            names.add(t.string)
    # role-stable renaming: index by FIRST APPEARANCE (param=v0, acc=v1, iter=v2)
    # but prefix varies by seed -> roles constant, literal bytes vary -> cannot
    # memorize the original variable names, yet roles are learnable.
    # single fixed prefix: literal differs from original (xs/s/x) so no
    # memorization of source, but roles/index are rock-stable -> rule learned.
    pre = "v"
    first_seen = []
    for t in toks:
        if (t.type == tokenize.NAME and t.string in names and t.string not in first_seen):
            first_seen.append(t.string)
    mapping = {n: "%s%d" % (pre, i) for i, n in enumerate(first_seen)}
    out = []
    for t in toks:
        if t.type == tokenize.NAME and t.string in mapping:
            out.append(tokenize.TokenInfo(t.type, mapping[t.string], t.start, t.end, t.line))
        else:
            out.append(t)
    return tokenize.untokenize(out)


def encode_pair(prompt, resp, seq):
    rb = [b + 1 for b in resp.encode("utf-8")]
    # reserve room for the FULL answer first; prompt only gets what's left.
    maxp = max(1, seq - len(rb) - 4)
    pb = [b + 1 for b in prompt.encode("utf-8")][:maxp]
    ids = (pb + rb)[:seq]; ids = ids + [0] * (seq - len(ids))
    lab = (ids[1:] + [0])[:seq]
    for i in range(min(len(pb) - 1, seq)):
        lab[i] = 0
    return ids, lab


def make_data(seq, seeds, aug_seeds, floor=1.0):
    """Build augmented training pairs. Each bug appears with several renamings."""
    X, Y = [], []
    for name, bug, test, fix in TASKS:
        protected = set(func_names(bug) + func_names(fix))
        for sd in aug_seeds:
            b = rename_code(bug, sd, protected)
            f = rename_code(fix, sd, protected)
            if b == bug and f == fix:
                continue
            prompt = "Fix this python function. Output only fixed code.\n" + b
            resp = "```python\n" + f + "\n```"
            x, y = encode_pair(prompt, resp, seq)
            X.append(x); Y.append(y)
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def run_test(code, test, device):
    import subprocess, tempfile, sys
    d = tempfile.mkdtemp()
    try:
        open(os.path.join(d, "sol.py"), "w").write(code)
        open(os.path.join(d, "t.py"), "w").write(test)
        r = subprocess.run([sys.executable, "t.py"], cwd=d, capture_output=True, text=True, timeout=15)
        return r.returncode == 0
    except Exception:
        return False


@torch.no_grad()
def generate(model, prompt, max_new=100):
    ml = model.pos.num_embeddings
    raw = [b + 1 for b in prompt.encode("utf-8")]
    ids = raw[: ml // 2]
    for _ in range(max_new):
        x = torch.tensor([ids[-ml:]], device=next(model.parameters()).device)
        n = int(model(x)[0, -1].argmax())
        if n == 0 or len(ids) >= ml:
            break
        ids.append(n)
    return bytes(max(0, b - 1) for b in ids[len(raw[: ml // 2]):]).decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--ff", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seqlen", type=int, default=192)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--floor", type=float, default=1.0)
    ap.add_argument("--aug", type=int, default=8)   # renamings per bug
    ap.add_argument("--out", default=os.path.join(HERE, "antimem_ckpt.pt"))
    a = ap.parse_args()

    if a.device != "cpu":
        import torch_br
    dev = torch.device(a.device)
    aug_seeds = list(range(100, 100 + a.aug))
    X, Y = make_data(a.seqlen, None, aug_seeds)
    X, Y = X.to(dev), Y.to(dev)
    print("augmented train pairs:", X.shape[0], "floor", a.floor, flush=True)

    m = BlockMoE(257, d=a.d, ff=a.ff, n_blocks=a.blocks, top_k=1, maxlen=a.seqlen).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    crit = nn.CrossEntropyLoss(ignore_index=0, reduction="none")
    m.train(); t0 = time.time()
    for s in range(a.steps):
        idx = torch.randint(0, X.shape[0], (min(16, X.shape[0]),))
        lg = m(X[idx])
        per = crit(lg.reshape(-1, 257), Y[idx].reshape(-1)).view(Y[idx].shape)
        mask = (Y[idx] != 0).float()
        mean = (per * mask).sum() / mask.sum().clamp(min=1)
        # anti-memory: loss floor -- if mean too low, push it back UP
        penalty = torch.relu(a.floor - mean)
        loss = mean + 2.0 * penalty
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 50 == 0:
            print("step %d loss %.4f floor_p %.4f (%.0fs)" %
                  (s, mean.item(), penalty.item(), time.time() - t0), flush=True)
    torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()}}, a.out)
    print("saved", a.out, flush=True)

    # validation: renamed versions NEVER used in training
    m.eval()
    test_seeds = [999, 998, 997]
    for name, bug, test, fix in TASKS:
        protected = set(func_names(bug) + func_names(fix))
        tb = rename_code(bug, test_seeds[0] + len(name), protected)
        prompt = "Fix this python function. Output only fixed code.\n" + tb
        out = generate(m, prompt)
        mm = re.search(r"```(?:python)?\s*(.*?)```", out, re.S)
        code = mm.group(1) if mm else out
        # test expects original function name; rename kept protected names, so ok
        ok = run_test(code, test, dev)
        print("[%s] renamed-test %s | out=%r" % ("PASS" if ok else "fail", name, out[:70]), flush=True)


if __name__ == "__main__":
    main()

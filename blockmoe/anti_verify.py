# -*- coding: utf-8 -*-
"""Verify anti-memorization across ALL tasks. Each bug trained independently
(avoid cross-task bleed), tested on unseen variable renamings, real unit tests.
"""
import sys, os, re, time, subprocess, tempfile
import torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import anti_mem as A

DEV = torch.device("cpu" if (len(sys.argv) > 1 and sys.argv[1] == "cpu") else "privateuseone")
if DEV.type != "cpu":
    import torch_br

@torch.no_grad()
def gen(m, prompt, mn=200):
    ml = m.pos.num_embeddings
    raw = [b + 1 for b in prompt.encode()]
    ids = raw[:ml // 2]
    for _ in range(mn):
        x = torch.tensor([ids[-ml:]], device=next(m.parameters()).device)
        n = int(m(x)[0, -1].argmax())
        if n == 0 or len(ids) >= ml: break
        ids.append(n)
    return bytes(max(0, b - 1) for b in ids[len(raw[:ml // 2]):]).decode("utf-8", "replace")


def train_one(bug, fix, steps=260, d=128, ff=256, seq=256, aug=24):
    prot = set(A.func_names(bug) + A.func_names(fix))
    X, Y = [], []
    for sd in range(200, 200 + aug):
        b = A.rename_code(bug, sd, prot); f = A.rename_code(fix, sd, prot)
        x, y = A.encode_pair(b, "```python\n" + f + "\n```", seq)
        X.append(x); Y.append(y)
    X = torch.tensor(X, dtype=torch.long, device=DEV); Y = torch.tensor(Y, dtype=torch.long, device=DEV)
    m = A.BlockMoE(257, d=d, ff=ff, n_blocks=2, top_k=1, maxlen=seq).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    m.train()
    for s in range(steps):
        i = torch.randint(0, len(X), (8,))
        lg = m(X[i]); loss = crit(lg.reshape(-1, 257), Y[i].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return m, prot


def main():
    total = 0; passed = 0
    for name, bug, test, fix in A.TASKS:
        m, prot = train_one(bug, fix)
        m.eval()
        ok_cnt = 0
        for sd in [901, 902, 903]:
            tb = A.rename_code(bug, sd, prot)
            out = gen(m, tb)
            mm = re.search(r"```(?:python)?\s*(.*?)```", out, re.S)
            code = mm.group(1) if mm else out
            d = tempfile.mkdtemp()
            open(os.path.join(d, "sol.py"), "w").write(code)
            open(os.path.join(d, "t.py"), "w").write(test)
            r = subprocess.run([sys.executable, "t.py"], cwd=d, capture_output=True, text=True, timeout=10)
            ok_cnt += (r.returncode == 0)
        total += 3; passed += ok_cnt
        print("[%s] %d/3 renamed tests PASS" % (name, ok_cnt), flush=True)
    print("TOTAL PASS_RATE %d/%d = %.3f" % (passed, total, passed / total), flush=True)


if __name__ == "__main__":
    main()

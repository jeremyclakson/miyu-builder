# -*- coding: utf-8 -*-
"""Does RL actually help? Controlled, falsifiable experiment.

TRAIN bugs: 3 structures (seen during SL and RL).
HELDOUT bugs: 3 DIFFERENT structures never seen in training.
  SL  = supervised fine-tune on TRAIN -> pass_rate on HELDOUT
  RL  = REINFORCE on TRAIN (reward = unit test pass) -> pass_rate on HELDOUT
If RL > SL on heldout, RL genuinely improves generalization. If not, it doesn't.

Our own byte-level model only. No external model.
"""
import sys, os, re, time, tempfile, subprocess, random
import torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import anti_mem as A
from bsmodel import BlockMoE

DEV = torch.device("cpu")

# NEW structures, never used in anti_mem.TASKS
HELDOUT = [
 ("cnt_vow", "def cnt_vow(s):\n    return sum(1 for c in s if c in 'aeiou')\n",
  "from sol import cnt_vow\nassert cnt_vow('AEiou')==5\nassert cnt_vow('xyz')==0",
  "def cnt_vow(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')"),
 ("max_idx", "def max_idx(xs):\n    return max(xs)\n",
  "from sol import max_idx\nassert max_idx([3,9,4])==1\nassert max_idx([7])==0",
  "def max_idx(xs):\n    return xs.index(max(xs))"),
 ("no_dup", "def no_dup(xs):\n    return xs\n",
  "from sol import no_dup\nassert no_dup([1,1,2])==[1,2]",
  "def no_dup(xs):\n    return list(dict.fromkeys(xs))"),
]


def enc(prompt, resp, seq=256):
    x, y = A.encode_pair(prompt, resp, seq)
    return torch.tensor([x]), torch.tensor([y])


@torch.no_grad()
def gen(model, prompt, mn=160, temp=1.0, sample=False):
    ml = model.pos.num_embeddings
    raw = [b+1 for b in prompt.encode()]
    ids = raw[:ml//2]
    for _ in range(mn):
        x = torch.tensor([ids[-ml:]], device=DEV)
        lg = model(x)[0,-1].float()/temp
        if sample:
            n = int(torch.multinomial(F.softmax(lg,-1),1))
        else:
            n = int(lg.argmax())
        if n==0 or len(ids)>=ml: break
        ids.append(n)
    return bytes(max(0,b-1) for b in ids[len(raw[:ml//2]):]).decode("utf-8","replace")


def test_code(code, test):
    d = tempfile.mkdtemp()
    open(os.path.join(d,"sol.py"),"w",encoding="utf-8").write(code)
    open(os.path.join(d,"t.py"),"w",encoding="utf-8").write(test)
    r = subprocess.run([sys.executable,"t.py"],cwd=d,capture_output=True,
                       encoding="utf-8", errors="replace", timeout=10)
    return r.returncode == 0


def extract(out):
    m = re.search(r"```(?:python)?\s*(.*?)```", out, re.S)
    return m.group(1) if m else out


def eval_pass(model, tasks):
    hit = 0
    for name, bug, test, fix in tasks:
        prot = set(A.func_names(bug)+A.func_names(fix))
        # test on a renaming NOT used in training
        tb = A.rename_code(bug, 901, prot)
        out = gen(model, tb)
        ok = test_code(extract(out), test)
        hit += ok
        print("   [%s] %s | %r" % ("OK" if ok else "no", name, out[:70]), flush=True)
    return hit


def sl_train(model, steps=200, lr=2e-3, aug=12):
    pairs = []
    for name, bug, test, fix in A.TASKS:
        prot = set(A.func_names(bug)+A.func_names(fix))
        for sd in range(300, 300+aug):
            b = A.rename_code(bug, sd, prot); f = A.rename_code(fix, sd, prot)
            pairs.append((b, "```python\n"+f+"\n```"))
    X = torch.cat([enc(p,r)[0] for p,r in pairs]); Y = torch.cat([enc(p,r)[1] for p,r in pairs])
    opt = torch.optim.Adam(model.parameters(), lr=lr); crit = nn.CrossEntropyLoss(ignore_index=0)
    model.train()
    for s in range(steps):
        i = torch.randint(0, len(X), (16,))
        lg = model(X[i]); loss = crit(lg.reshape(-1,257), Y[i].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def rl_train(model, steps=60, lr=5e-4, K=2):
    """REINFORCE on TRAIN tasks: reward = unit-test pass."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for it in range(steps):
        name, bug, test, fix = A.TASKS[it % len(A.TASKS)]
        prot = set(A.func_names(bug)+A.func_names(fix))
        tb = A.rename_code(bug, 500+it%20, prot)
        # sample K candidates with their token ids (for log-prob)
        cands = []
        for _ in range(K):
            out = gen(model, tb, mn=160, sample=True, temp=1.0)
            cands.append(out)
        rewards = [1.0 if test_code(extract(o), test) else 0.0 for o in cands]
        baseline = sum(rewards)/len(rewards)
        if max(rewards)==0:   # nothing to learn from
            continue
        # REINFORCE on the best candidate: recompute log-prob with gradient
        best = cands[rewards.index(max(rewards))]
        rb = [b+1 for b in (tb+"\n"+best).encode()][:256]
        x = torch.tensor([rb[:-1]], device=DEV)
        tgt = torch.tensor(rb[1:], device=DEV)
        lg = model(x)[0]                       # (T-1, 257)
        logp = F.log_softmax(lg.float(), -1).gather(1, tgt.unsqueeze(1)).squeeze(1).mean()
        adv = max(rewards) - baseline
        loss = -logp * adv
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 10 == 0:
            print("   RL it %d max_r %.2f mean_r %.2f adv %.2f" %
                  (it, max(rewards), baseline, adv), flush=True)
    return model


def main():
    torch.manual_seed(0); random.seed(0)
    print("=== SL training ===", flush=True)
    m = BlockMoE(257, d=128, ff=256, n_blocks=2, top_k=1, maxlen=256).to(DEV)
    sl_train(m)
    print("SL heldout pass:", eval_pass(m, HELDOUT), "/", len(HELDOUT), flush=True)

    print("=== RL fine-tune ===", flush=True)
    rl_train(m)
    print("RL heldout pass:", eval_pass(m, HELDOUT), "/", len(HELDOUT), flush=True)

if __name__ == "__main__":
    main()

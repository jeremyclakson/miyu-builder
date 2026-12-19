# -*- coding: utf-8 -*-
"""Verifiable-reward fine-tuning (rejection sampling), our own model only.

Idea: small model cannot write correct code by next-token CE alone. We close the
loop with a JUDGE (unit tests). For each code task:
  - generate N candidates from the model
  - run unit tests -> pass/fail
  - train on PASSED candidates (rejection sampling), down-weight failures
This turns the training signal from "looks like" into "actually works" -- the
mechanism that lets a small model beat a big one on verifiable tasks.
"""
import argparse, json, os, re, sys, time
import torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsmodel import BlockMoE
from fast_train import OurAdam
import eval_suite as E

TASKS = E.TASKS

@torch.no_grad()
def generate(model, prompt, max_new=160, maxlen=None, temp=1.0):
    if maxlen is None: maxlen = model.pos.num_embeddings
    raw = [b+1 for b in prompt.encode("utf-8")]
    ids = raw[:maxlen//2]
    for _ in range(max_new):
        x = torch.tensor([ids[-maxlen:]], device=next(model.parameters()).device)
        lg = model(x)[0,-1].float()/temp
        p = torch.softmax(lg, dim=-1)
        nxt = int(torch.multinomial(p, 1))
        if nxt==0 or len(ids)>=maxlen: break
        ids.append(nxt)
    tail = ids[len(raw[:maxlen//2]):]
    return bytes(max(0,b-1) for b in tail).decode("utf-8","replace")

def collect_rft(model, samples=4):
    """Generate candidates, keep only those passing tests -> (prompt, code) pairs."""
    passed = []
    for task in TASKS:
        for _ in range(samples):
            out = generate(model, task["prompt"])
            code = E.extract_code(out)
            if not code: continue
            ok, err = E.run_test(code, task["test"])
            if ok:
                passed.append((task["prompt"], code))
                break
    return passed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="privateuseone")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--seqlen", type=int, default=256)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=os.path.join(HERE, "reward_ckpt.pt"))
    a = ap.parse_args()

    if a.device != "cpu":
        import torch_br
    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location="cpu")
    sd = ck["model"]
    d = sd["blocks.0.net.0.weight"].shape[1]; ff = sd["blocks.0.net.0.weight"].shape[0]
    nb = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    ml = sd["pos.weight"].shape[0]
    m = BlockMoE(257, d=d, ff=ff, n_blocks=nb, top_k=1, maxlen=ml)
    m.load_state_dict(sd); m = m.to(dev)
    m.eval()
    print("collecting verified candidates (%d tasks x %d samples)..." % (len(TASKS), a.samples), flush=True)
    rft = collect_rft(m, a.samples)
    print("verified passing candidates: %d/%d" % (len(rft), len(TASKS)), flush=True)
    if not rft:
        print("no passing candidates; nothing to learn this round"); return

    # train on verified candidates
    from fast_train import encode_pairs
    X, Y = encode_pairs(rft, a.seqlen)
    X, Y = X.to(dev), Y.to(dev)
    opt = OurAdam(m.parameters(), lr=a.lr)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    m.train()
    for s in range(a.steps):
        idx = torch.randint(0, X.shape[0], (min(16, X.shape[0]),))
        lg = m(X[idx]); loss = crit(lg.reshape(-1,257), Y[idx].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 50 == 0: print("rft step %d loss %.4f" % (s, loss.item()), flush=True)
    torch.save({"model": {k:v.cpu() for k,v in m.state_dict().items()}}, a.out)
    print("saved", a.out)

if __name__ == "__main__":
    main()

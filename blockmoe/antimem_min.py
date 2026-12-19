# -*- coding: utf-8 -*-
"""Minimal proof: train on ONE bug with variable renaming, test on unseen renaming.
If it passes the renamed test, it learned the FUNCTION, not the literal bytes.
"""
import sys, os, re, time
import torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from bsmodel import BlockMoE
import anti_mem as A

@torch.no_grad()
def gen(m, prompt, mn=90):
    ml = m.pos.num_embeddings
    raw = [b+1 for b in prompt.encode()]; ids = raw[:ml//2]
    for _ in range(mn):
        x = torch.tensor([ids[-ml:]], device=next(m.parameters()).device)
        n = int(m(x)[0,-1].argmax())
        if n==0 or len(ids)>=ml: break
        ids.append(n)
    # stop at first ``` close or newline after code
    out = bytes(max(0,b-1) for b in ids[len(raw[:ml//2]):]).decode("utf-8","replace")
    return out

def main():
    import sys
    dev = torch.device("privateuseone" if len(sys.argv) < 2 or sys.argv[1] != "cpu" else "cpu")
    if dev.type != "cpu":
        import torch_br
    name, bug, test, fix = A.TASKS[0]  # sumsq
    prot = set(A.func_names(bug)+A.func_names(fix))
    seeds = list(range(200, 240))   # train renamings
    X, Y = [], []
    for sd in seeds:
        b = A.rename_code(bug, sd, prot); f = A.rename_code(fix, sd, prot)
        p = b   # prompt is ONLY the buggy code (short -> nothing truncated)
        r = "```python\n" + f + "\n```"
        x,y = A.encode_pair(p, r, 256)
        X.append(x); Y.append(y)
    X = torch.tensor(X,dtype=torch.long,device=dev); Y=torch.tensor(Y,dtype=torch.long,device=dev)
    m = BlockMoE(257,d=128,ff=256,n_blocks=2,top_k=1,maxlen=256).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    m.train(); t0=time.time()
    for s in range(500):
        i=torch.randint(0,len(X),(8,)); lg=m(X[i]); loss=crit(lg.reshape(-1,257),Y[i].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if s%100==0: print("step",s,"loss",round(loss.item(),4),"%.0fs"%(time.time()-t0),flush=True)
    m.eval()
    # test on renaming seed NEVER in training
    import subprocess, tempfile, sys as _sys
    for sd in [999, 888, 777]:
        tb=A.rename_code(bug,sd,prot)
        out=gen(m,tb, mn=160)
        mm=re.search(r"```(?:python)?\s*(.*?)```",out,re.S); code=mm.group(1) if mm else out
        d=tempfile.mkdtemp()
        open(os.path.join(d,"sol.py"),"w").write(code); open(os.path.join(d,"t.py"),"w").write(test)
        r=subprocess.run([_sys.executable,"t.py"],cwd=d,capture_output=True,text=True,timeout=10)
        print("test seed",sd,"PASS" if r.returncode==0 else "FAIL","out=",repr(out[:120]),flush=True)

if __name__=="__main__":
    main()

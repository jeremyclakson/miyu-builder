# -*- coding: utf-8 -*-
"""Compare original scattered forward vs dense forward on Biren."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch_br
from bsmodel import BlockMoE
from dense_model import DenseBlockMoE

torch.set_num_threads(4)
dev = torch.device("privateuseone")
d, ff, nb, seq, batch = 256, 512, 8, 128, 16

def bench(model, name, reps=4):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    crit = torch.nn.CrossEntropyLoss(ignore_index=0)
    x = torch.randint(1, 257, (batch, seq), device=dev)
    y = torch.randint(1, 257, (batch, seq), device=dev)
    ts = []
    for s in range(reps):
        t0 = time.time()
        logits = model(x)
        loss = crit(logits.reshape(-1, 257), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        ts.append(time.time() - t0)
        print("  %s rep %d %.3fs" % (name, s, ts[-1]), flush=True)
    print("%s steady avg %.3fs (skip first)" % (name, sum(ts[1:])/max(1,len(ts)-1)), flush=True)

print("=== original scattered ===", flush=True)
bench(BlockMoE(257, d=d, ff=ff, n_blocks=nb, top_k=1, maxlen=seq).to(dev), "scatter")
print("=== dense ===", flush=True)
bench(DenseBlockMoE(257, d=d, ff=ff, n_blocks=nb, top_k=1, maxlen=seq).to(dev), "dense")

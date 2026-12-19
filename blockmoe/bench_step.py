# -*- coding: utf-8 -*-
"""Diagnose where Biren step time goes: compile vs compute, fixed-length."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch_br
from bsmodel import BlockMoE

torch.set_num_threads(4)
dev = torch.device("privateuseone")

def bench(d, ff, nb, seqlen, batch, reps=5):
    m = BlockMoE(257, d=d, ff=ff, n_blocks=nb, top_k=1, maxlen=seqlen).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    crit = torch.nn.CrossEntropyLoss(ignore_index=0)
    x = torch.randint(1, 257, (batch, seqlen), device=dev)
    y = torch.randint(1, 257, (batch, seqlen), device=dev)
    times = []
    for s in range(reps):
        t0 = time.time()
        logits = m(x)
        t1 = time.time()
        loss = crit(logits.reshape(-1, 257), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        t2 = time.time()
        times.append((t1 - t0, t2 - t1))
        print("  rep %d fwd %.3fs bwd+opt %.3fs" % (s, t1-t0, t2-t1), flush=True)
    f = sum(a for a,b in times)/len(times); b = sum(c for _,c in times)/len(times)
    print("CFG d=%d ff=%d nb=%d seq=%d batch=%d  FWD %.3fs BWD %.3fs TOTAL %.3fs" %
          (d, ff, nb, seqlen, batch, f, b, f+b), flush=True)

if __name__ == "__main__":
    # small -> medium, fixed shapes only
    bench(128, 256, 4, 128, 16)
    bench(256, 512, 4, 256, 32)
    bench(512, 1024, 8, 256, 32)

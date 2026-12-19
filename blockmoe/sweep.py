# -*- coding: utf-8 -*-
"""Sweep configs to find the largest steady-state step that fits 32GB."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch_br
from bsmodel import BlockMoE
from fast_train import OurAdam

torch.set_num_threads(4)
dev = torch.device("privateuseone")
crit = torch.nn.CrossEntropyLoss(ignore_index=0)

def run(d, ff, nb, seq, batch, reps=3):
    m = BlockMoE(257, d=d, ff=ff, n_blocks=nb, top_k=1, maxlen=seq).to(dev)
    opt = OurAdam(m.parameters())
    x = torch.randint(1,257,(batch,seq),device=dev)
    y = torch.randint(1,257,(batch,seq),device=dev)
    ts=[]
    for s in range(reps):
        t0=time.time()
        lg=m(x); loss=crit(lg.reshape(-1,257),y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        ts.append(time.time()-t0)
    mem = torch_br.supa.max_memory_allocated(dev)/1e9
    torch_br.supa.reset_peak_memory_stats(dev)
    print("d=%d ff=%d nb=%d seq=%d bs=%d | steady %.3fs | peak %.2fGB | params %.1fM" %
          (d,ff,nb,seq,batch, sum(ts[1:])/max(1,len(ts)-1), mem,
           sum(p.numel() for p in m.parameters())/1e6), flush=True)
    del m, opt, x, y

if __name__ == "__main__":
    run(256, 512, 4, 256, 32)
    run(512, 1024, 8, 256, 32)
    run(768, 3072, 12, 256, 48)
    run(1024, 4096, 12, 256, 64)
    run(1536, 6144, 12, 256, 64)

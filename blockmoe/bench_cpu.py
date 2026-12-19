# -*- coding: utf-8 -*-
"""Can the container's 128-core CPU train a real-sized model? Measure steady step."""
import os, time, torch
torch.set_num_threads(int(os.environ.get("NT", "32")))
from bsmodel import BlockMoE

def bench(d, ff, nb, seq, batch, reps=4):
    m = BlockMoE(257, d=d, ff=ff, n_blocks=nb, top_k=1, maxlen=seq)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    crit = torch.nn.CrossEntropyLoss(ignore_index=0)
    x = torch.randint(1, 257, (batch, seq))
    y = torch.randint(1, 257, (batch, seq))
    ts = []
    for s in range(reps):
        t0 = time.time()
        lg = m(x); loss = crit(lg.reshape(-1, 257), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        ts.append(time.time() - t0)
    params = sum(p.numel() for p in m.parameters()) / 1e6
    print("CPU nt=%d d=%d ff=%d nb=%d seq=%d bs=%d | %.1fM | steady %.3fs/step" %
          (torch.get_num_threads(), d, ff, nb, seq, batch, params,
           sum(ts[1:]) / max(1, len(ts)-1)), flush=True)

if __name__ == "__main__":
    print("cores", os.cpu_count(), flush=True)
    bench(256, 512, 4, 256, 32)
    bench(512, 1024, 8, 256, 32)
    bench(768, 3072, 12, 256, 48)
    bench(1024, 4096, 12, 256, 64)

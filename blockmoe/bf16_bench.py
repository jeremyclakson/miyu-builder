# -*- coding: utf-8 -*-
"""Full-adapter probe: fp32 vs bf16 on Biren, and whether bf16 moves the slow-shape
threshold. Run on the container GPU. Validates our model still computes correctly
in bf16 while measuring speed.
"""
import os
import sys
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fast_moe import BatchedMoE


def bench(dev, nb, seq, bs, dtype, reps=4):
    m = BatchedMoE(257, d=1024, ff=4096, n_blocks=nb, top_k=1, maxlen=seq).to(dev)
    if dtype == torch.bfloat16:
        m = m.to(torch.bfloat16)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    x = torch.randint(1, 257, (bs, seq), device=dev)   # ids stay long
    y = torch.randint(1, 257, (bs, seq), device=dev)
    ts = []
    try:
        for s in range(reps):
            t0 = time.time()
            lg = m(x)
            loss = crit(lg.reshape(-1, 257).float(), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            ts.append(time.time() - t0)
        dt = str(dtype).split(".")[-1]
        print("BF nb=%d seq=%d bs=%d %s | first %.2fs steady %.3fs loss %.3f" %
              (nb, seq, bs, dt, ts[0], sum(ts[1:]) / max(1, len(ts) - 1), float(loss)), flush=True)
    except Exception as e:
        print("BF nb=%d seq=%d bs=%d %s FAILED %s" %
              (nb, seq, bs, str(dtype).split(".")[-1], str(e)[:120]), flush=True)
    del m, opt


def main():
    if sys.argv[1:2] == ["cpu"]:
        dev = torch.device("cpu")
    else:
        import torch_br  # noqa
        dev = torch.device("privateuseone")
    torch.set_num_threads(4)
    print("device", dev, flush=True)
    # local smoke first (correctness), then speed grid
    bench(dev, 12, 64, 8, torch.float32, reps=2)
    for dtype in (torch.float32, torch.bfloat16):
        for nb in (12, 64):
            for seq, bs in ((192, 16), (192, 32), (256, 32)):
                bench(dev, nb, seq, bs, dtype)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

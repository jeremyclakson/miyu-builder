# -*- coding: utf-8 -*-
"""Focused interleaved thread-count benchmark on the Actions runner CPU."""
import json
import os
import random
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kern_pretrain import DenseLM  # noqa: E402

VOCAB = 8192
CFG = (384, 6, 6, 1536, 192)
BATCH = 16
SEQ = 192


def read(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except Exception:
        return ""


def env_info():
    return {
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cpu_max": read("/sys/fs/cgroup/cpu.max"),
        "cpu_stat": read("/sys/fs/cgroup/cpu.stat"),
        "model_name": next((l.split(":", 1)[1].strip()
                            for l in read("/proc/cpuinfo").splitlines()
                            if l.startswith("model name")), ""),
        "nproc": read("/proc/self/status").split("Cpus_allowed_list:")[-1].splitlines()[0].strip()
        if "Cpus_allowed_list:" in read("/proc/self/status") else "",
    }


def trial(threads, steps=5, warmup=2):
    torch.set_num_threads(threads)
    model = DenseLM(VOCAB, *CFG)
    # Tied emb/head default init gives logits ~N(0, 384) and very large
    # subnormal-producing softmax differences; scale to trained-like logits.
    with torch.no_grad():
        model.emb.weight.mul_(0.02)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    g = torch.Generator().manual_seed(1234)
    x = torch.randint(0, VOCAB, (BATCH, SEQ), generator=g)
    y = torch.randint(0, VOCAB, (BATCH, SEQ), generator=g)

    def one():
        opt.zero_grad(set_to_none=True)
        lg = model(x)
        loss = F.cross_entropy(lg.reshape(-1, VOCAB), y.reshape(-1))
        loss.backward()
        opt.step()

    for _ in range(warmup):
        one()
    t0 = time.time()
    for _ in range(steps):
        one()
    dt = time.time() - t0
    return dt / steps


def main():
    print("ENV " + json.dumps(env_info(), ensure_ascii=False))
    rounds = 3
    threads_list = [1, 2, 3, 4]
    steps = 5
    res = {t: [] for t in threads_list}
    rng = random.Random(7)
    for r in range(rounds):
        order = threads_list[:]
        rng.shuffle(order)
        for th in order:
            s = trial(th, steps=steps, warmup=2)
            res[th].append(s)
            print("TRIAL round=%d threads=%d s_per_step=%.4f tok_per_s=%.1f" % (
                r, th, s, BATCH * SEQ / s))
    for th in threads_list:
        arr = res[th]
        med = statistics.median(arr)
        print("SUMMARY threads=%d median_s=%.4f median_tok_s=%.1f all=%s" % (
            th, med, BATCH * SEQ / med, [round(x, 3) for x in arr]))
    print("THREADS_DONE")


if __name__ == "__main__":
    main()

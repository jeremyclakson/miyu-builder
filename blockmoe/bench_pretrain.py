# -*- coding: utf-8 -*-
"""Microbenchmark the Kern training step on the GitHub Actions runner CPU.

Synthetic batches only (no data download / no training of the real model), so
this can run in a separate workflow while the real 6h chain is running.
Compares fp32 baseline, thread counts, batch sizes, bf16 autocast, fused
AdamW, torch.compile, and forward-only eval cost.
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kern_pretrain import DenseLM  # noqa: E402

VOCAB = 8192
D = 384
LAYERS = 6
HEADS = 6
FF = 1536
SEQ = 192


def cpu_info():
    model = ""
    flags = ""
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("model name") and not model:
                    model = line.split(":", 1)[1].strip()
                elif line.startswith("flags") and not flags:
                    flags = line.split(":", 1)[1].strip()
    except Exception:
        pass
    fl = flags.split()
    want = [f for f in ("avx2", "avx512f", "avx512_vnni", "avx512_bf16",
                        "amx_tile", "amx_bf16") if f in fl]
    return {"model": model, "flags": want, "cpu_count": os.cpu_count()}


def bench(name, batch=16, threads=4, dtype_mode="fp32", fused=False,
          compile_mode=None, warmup=2, steps=6):
    torch.set_num_threads(threads)
    model = DenseLM(VOCAB, D, LAYERS, HEADS, FF, SEQ)
    model.train()
    compile_s = 0.0
    if compile_mode:
        t0 = time.time()
        try:
            model = torch.compile(model, mode=compile_mode)
            compile_s = time.time() - t0
        except Exception as e:
            print("BENCH_ERR %s compile=%s: %s" % (name, compile_mode, repr(e)))
            return None
    try:
        kw = {"lr": 3e-4, "weight_decay": 0.1}
        if fused:
            kw["fused"] = True
        opt = torch.optim.AdamW(model.parameters(), **kw)
    except Exception as e:
        print("BENCH_ERR %s opt=%s: %s" % (name, repr(e)))
        return None
    g = torch.Generator().manual_seed(1234)
    x = torch.randint(0, VOCAB, (batch, SEQ), generator=g)
    y = torch.randint(0, VOCAB, (batch, SEQ), generator=g)

    def one_step():
        opt.zero_grad(set_to_none=True)
        if dtype_mode == "bf16":
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
        else:
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
        loss.backward()
        opt.step()
        return float(loss.detach())

    try:
        for _ in range(warmup):
            one_step()
        t0 = time.time()
        losses = []
        for _ in range(steps):
            losses.append(one_step())
        dt = time.time() - t0
    except Exception as e:
        print("BENCH_ERR %s run: %s" % (name, repr(e)))
        return None
    tok = batch * SEQ
    res = {
        "name": name, "batch": batch, "seq": SEQ, "threads": threads,
        "dtype": dtype_mode, "fused": fused, "compile": compile_mode,
        "steps": steps, "s_per_step": round(dt / steps, 4),
        "tok_per_s": round(tok * steps / dt, 1),
        "compile_s": round(compile_s, 1),
        "loss_first": losses[0], "loss_last": losses[-1],
    }
    print("BENCH " + json.dumps(res, ensure_ascii=False))
    return res


def bench_eval(threads=4):
    torch.set_num_threads(threads)
    model = DenseLM(VOCAB, D, LAYERS, HEADS, FF, SEQ)
    model.eval()
    x = torch.randint(0, VOCAB, (16, SEQ - 1))
    y = torch.randint(0, VOCAB, (16, SEQ - 1))
    # 7 sources * 32 windows * 192 tokens = 224 windows = 14 batches of 16
    with torch.no_grad():
        model(x)
        t0 = time.time()
        for _ in range(14):
            lg = model(x)
            F.cross_entropy(lg.reshape(-1, VOCAB), y.reshape(-1), reduction="sum")
        dt = time.time() - t0
    print("BENCH " + json.dumps({
        "name": "eval_224_windows_forward_only", "s": round(dt, 2),
        "tok": 224 * SEQ, "tok_per_s": round(224 * SEQ / dt, 1),
    }))


def main():
    torch.manual_seed(0)
    print("ENV " + json.dumps({
        "torch": torch.__version__,
        "cpu": cpu_info(),
        "threads_default": torch.get_num_threads(),
        "interop_default": torch.get_num_interop_threads(),
    }, ensure_ascii=False))
    # baseline + thread scaling
    for th in (1, 2, 4):
        bench("fp32_b16_t%d" % th, batch=16, threads=th,
              steps=3 if th == 1 else 6)
    # batch scaling
    for b in (8, 16, 32, 64):
        bench("fp32_b%d_t4" % b, batch=b, threads=4,
              warmup=1, steps=3 if b >= 64 else 5)
    # bf16 autocast
    bench("bf16_b16_t4", batch=16, threads=4, dtype_mode="bf16")
    # fused AdamW
    bench("fp32_b16_t4_fusedopt", batch=16, threads=4, fused=True)
    # torch.compile
    bench("compile_b16_t4", batch=16, threads=4, compile_mode="default",
          warmup=2, steps=5)
    bench("compile_b16_t4_fusedopt", batch=16, threads=4,
          compile_mode="default", fused=True, warmup=2, steps=5)
    bench_eval(4)
    print("BENCH_DONE")


if __name__ == "__main__":
    main()

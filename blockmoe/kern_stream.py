# -*- coding: utf-8 -*-
"""KERN STREAM: single-pass forward-only training on a growing token rail.

No epochs, no revisiting old tokens, no restart when new data arrives.
Tokens live in a flat uint16 mmap (tokens.bin); append_stream.py extends the
rail ahead of the training cursor. Heldout stays fixed for honest comparison.
"""
import argparse
import array
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fine_moe import FineMoE
from tok_util import vocab_size, special_id
from kern_lm import FACTS, answered_ok, _enc_chunk


def build_rail(paths, out, tok_path, seq, eos, workers=12):
    """Tokenize all source jsonl into one flat uint16 file (EOS-separated)."""
    import gc
    raw = array.array("I")
    for p in paths:
        if not os.path.exists(p):
            continue
        lines = open(p, encoding="utf-8", errors="replace").readlines()
        chunks = [lines[i:i + 2000] for i in range(0, len(lines), 2000)]
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for ids in ex.map(_enc_chunk, [(tok_path, c) for c in chunks]):
                if len(ids) > 40:
                    raw.extend(ids)
                    raw.append(eos)
        del lines; gc.collect()
    with open(out, "wb") as f:
        f.write(np.asarray(raw, dtype=np.uint16).tobytes())
    print("RAIL BUILT", len(raw), "tokens ->", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rail", default="/tmp/code/kern/tokens.bin")
    ap.add_argument("--tok", default="/tmp/code/kern/kern_tok.json")
    ap.add_argument("--cache", default="/tmp/code/kern/lang_cache.pt")
    ap.add_argument("--build", default="", help="comma-separated jsonl to build rail from")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=192)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--anneal", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--max-seconds", type=float, default=7000)
    ap.add_argument("--save-every-seconds", type=float, default=600)
    ap.add_argument("--ckpt", default="/tmp/output/kern_lm_ckpt.pt")
    ap.add_argument("--resume", default="")
    ap.add_argument("--start-pos", type=int, default=0, help="initial window cursor (skip already-seen old rail)")
    ap.add_argument("--device", default="privateuseone")
    a = ap.parse_args()

    if a.device.startswith("privateuseone") or a.device == "br":
        import torch_br  # noqa
    vocab = vocab_size(a.tok)
    eos = special_id(a.tok, "[EOS]")
    pad = special_id(a.tok, "[PAD]")
    dev = torch.device(a.device)
    torch.manual_seed(0)
    if a.build and not os.path.exists(a.rail):
        build_rail(a.build.split(","), a.rail, a.tok, a.seq, eos)

    # fixed heldout from previous cache (never trained on)
    ck = torch.load(a.cache, map_location="cpu", weights_only=False)
    Xh, Yh = ck["Xh"], ck["Yh"]
    print("device", dev, "vocab", vocab, "heldout", Xh.shape[0], flush=True)

    m = FineMoE(vocab, a.d, a.ff, a.blocks, 1, a.seq, "gather").to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    pos = a.start_pos; start_step = 0
    if a.resume and os.path.exists(a.resume):
        c = torch.load(a.resume, map_location="cpu", weights_only=False)
        m.load_state_dict(c["model"])
        if "opt" in c:
            opt.load_state_dict(c["opt"])
        pos = max(a.start_pos, int(c.get("pos", 0)))
        start_step = int(c.get("step", 0))
        print("RESUMED step", start_step, "rail_pos", pos, "heldout", c.get("heldout"), flush=True)

    def windows(mm, idx):
        s = idx[:, None] * (a.seq + 1) + np.arange(a.seq + 1)[None, :]
        arr = np.asarray(mm[s], dtype=np.int64)
        return torch.from_numpy(arr[:, :-1].copy()).to(dev), torch.from_numpy(arr[:, 1:].copy()).to(dev)

    def heldout():
        m.eval(); tot, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, min(Xh.shape[0], 32), a.batch):
                x, y = Xh[i:i+a.batch].to(dev), Yh[i:i+a.batch].to(dev)
                tot += float(F.cross_entropy(m(x).reshape(-1, vocab), y.reshape(-1), reduction="sum"))
                cnt += y.numel()
        m.train(); return tot / max(1, cnt)

    m.train(); t0 = time.time(); next_save = a.save_every_seconds; seen = 0
    step = start_step
    rail_mtime = 0; mm = None
    while time.time() - t0 < a.max_seconds:
        sz = os.path.getsize(a.rail) // 2
        if mm is None or os.path.getmtime(a.rail) != rail_mtime:
            del mm
            mm = np.memmap(a.rail, dtype=np.uint16, mode="r")
            rail_mtime = os.path.getmtime(a.rail)
        avail = sz // (a.seq + 1)
        if pos + a.batch > avail:
            time.sleep(5)
            continue
        # consume exactly `batch` consecutive windows (shuffled within block),
        # then advance cursor by batch: no skips, no revisits.
        idx = np.arange(pos, pos + a.batch, dtype=np.int64)
        np.random.shuffle(idx)
        pos += a.batch
        x, y = windows(mm, torch.from_numpy(idx))
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (a.anneal and dev.type == "cuda") else __import__("contextlib").nullcontext()
        with ctx:
            logits, aux = m(x, return_aux=True)
            loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1)) + 0.02 * aux
        for g in opt.param_groups:
            if a.anneal:
                frac = min(1.0, (time.time() - t0) / a.max_seconds)
                g["lr"] = a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        opt.zero_grad(); loss.backward(); opt.step()
        seen += y.numel(); step += 1
        if step % a.log_every == 0:
            dt = time.time() - t0
            print("step %d loss %.4f heldout %.4f pos %d/%d unseen %d | %.0f tok/s (%.0fs)" %
                  (step, loss.item(), heldout(), pos, avail, avail - pos, seen / max(1, dt), dt), flush=True)
        if a.save_every_seconds and (time.time() - t0) >= next_save:
            torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()},
                        "opt": opt.state_dict(), "step": step, "pos": pos,
                        "heldout": heldout()}, a.ckpt)
            print("SAVED step", step, "pos", pos, flush=True)
            next_save += a.save_every_seconds
    h = heldout()
    torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()},
                "opt": opt.state_dict(), "step": step, "pos": pos, "heldout": h}, a.ckpt)
    print("FINAL step", step, "pos", pos, "heldout", h, flush=True)


if __name__ == "__main__":
    main()

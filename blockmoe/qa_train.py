# -*- coding: utf-8 -*-
"""Train Kern (small model) for instruction-following QA on Biren GPU.

Data: seed_qa.jsonl (real StackExchange Q&A). Uses encode_pairs (loss masked
on prompt) so the model learns: given question/context, produce the answer.

After training, evaluate on the 18 fact questions (explore_hard.FACTS):
  - bare:  Q -> answer
  - rag:   Q + retrieved material -> answer
Report accuracy vs sensenova bare baseline (17/18).
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsmodel import BlockMoE, count_params
from train import encode_pairs

FACTS = None  # loaded from explore_hard to avoid circular import at parse time


def load_data(paths):
    items = []
    for path in paths.split(","):
        path = path.strip()
        if not path:
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("prompt") and r.get("response"):
                    items.append((r["prompt"], r["response"]))
    return items


def build_model(args, vocab=257):
    return BlockMoE(vocab, d=args.d, ff=args.ff, n_blocks=args.blocks,
                    top_k=1, maxlen=args.seqlen)


LAST_STEP = [0]


def train(args, items, device):
    X, Y = encode_pairs(items, args.seqlen)
    X, Y = X.to(device), Y.to(device)
    model = build_model(args).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        try:
            ck = torch.load(args.resume, map_location="cpu")
            model.load_state_dict(ck["model"])
            if "opt" in ck:
                opt.load_state_dict(ck["opt"])
            start_step = ck.get("step", 0)
            print("resumed from step %d" % start_step, flush=True)
        except Exception as e:
            print("resume failed (%s), training fresh" % str(e)[:100], flush=True)
    print("params=%d train=%d seqlen=%d" % (count_params(model), X.shape[0], args.seqlen), flush=True)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    model.train()
    t0 = time.time()
    for s in range(start_step, start_step + args.steps):
        idx = torch.randint(0, X.shape[0], (min(args.batch, X.shape[0]),))
        xb, yb = X[idx], Y[idx]
        logits = model(xb)
        loss = crit(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        LAST_STEP[0] = s + 1
        if s % args.log_every == 0:
            print("step %d loss %.4f (%.0fs)" % (s, loss.item(), time.time() - t0), flush=True)
    return model, opt, LAST_STEP[0]


@torch.no_grad()
def answer(model, prompt, max_new=40, maxlen=None):
    """Byte-level greedy generation. prompt str -> answer str."""
    if maxlen is None:
        maxlen = model.pos.num_embeddings
    ids = [b + 1 for b in prompt.encode("utf-8")][:maxlen//2]
    for _ in range(max_new):
        x = torch.tensor([ids[-maxlen:]], device=next(model.parameters()).device)
        logits = model(x)
        nxt = int(logits[0, -1].argmax())
        if nxt == 0:
            break
        ids.append(nxt)
        if len(ids) >= maxlen:
            break
    tail = ids[len([b + 1 for b in prompt.encode("utf-8")][:maxlen//2]):]
    return bytes(max(0, b - 1) for b in tail).decode("utf-8", "replace")


def evaluate(model, device, query_only=True):
    import explore_hard as H
    import retrieval as R
    rows = []
    for q, ans, word in H.FACTS:
        out = answer(model, "Q: %s\nA:" % q)
        ok = H.answered_ok(out, ans, word)
        rows.append({"q": q, "bare": out[:80], "ok": ok})
        print("  [%s] bare %s | %s" % ("OK " if ok else "no ", q[:55], out[:50]), flush=True)
    acc = sum(r["ok"] for r in rows) / len(rows)
    print("BARE ACC %.3f (%d/%d)" % (acc, sum(r["ok"] for r in rows), len(rows)), flush=True)
    return rows, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "seed_qa.jsonl"))
    ap.add_argument("--device", default="privateuseone")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seqlen", type=int, default=192)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "qa_ckpt.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "qa_eval.json"))
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    if args.device == "privateuseone":
        import torch_br  # noqa: F401
    device = torch.device(args.device)
    print("device", device, flush=True)

    if args.eval_only:
        from bsmodel import BlockMoE
        ck = torch.load(args.ckpt, map_location="cpu")
        sd = ck["model"]
        d = sd["blocks.0.net.0.weight"].shape[1]
        ff = sd["blocks.0.net.0.weight"].shape[0]
        nb = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
        maxlen = sd["pos.weight"].shape[0]
        model = BlockMoE(257, d=d, ff=ff, n_blocks=nb, top_k=1, maxlen=maxlen)
        model.load_state_dict(sd); model = model.to(device); model.eval()
        rows, acc = evaluate(model, device)
        json.dump({"acc": acc, "rows": rows}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("wrote", args.out)
        return

    items = load_data(args.data)
    print("data items", len(items), flush=True)
    model, opt, step = train(args, items, device)
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                "opt": opt.state_dict(), "step": step}, args.ckpt)
    print("saved", args.ckpt, flush=True)
    if args.no_eval:
        print("skip eval (--no-eval)", flush=True)
        return
    model.eval()
    rows, acc = evaluate(model, device)
    json.dump({"acc": acc, "rows": rows}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

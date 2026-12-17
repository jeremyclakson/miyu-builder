# -*- coding: utf-8 -*-
"""Train the block-sparse model: joint phase, then one block at a time.

Modes:
  --smoke        synthetic multi-domain data, tiny model, full pipeline (no API)
  --real FILE    JSONL from data_gen.py (field 'response' per domain)

Every phase writes a resumable checkpoint (model + optimizer + step), so a
6h GitHub Actions job can be chained: job N ends, artifact -> job N+1 resumes.

Reported honestly and separately:
  routing_accuracy   fraction of positions routed to the domain's block
  per_domain_loss    before/after training a new block (forgetting check)
  block_sizes_mb     disk footprint of each block
"""
import argparse
import json
import os
import random
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bsmodel import BlockMoE, BlockStore, count_params


def build_vocab(texts):
    # Byte-level FIXED vocab (256 bytes + pad) so checkpoints stay shape-compatible
    # across runs even when the generated data changes. (Char-level vocab grew with
    # each new sample, which silently broke cross-run resume.)
    return {}, 257


def encode(texts, c2i, seqlen):
    return encode_pairs([("", t) for t in texts], seqlen)


def encode_pairs(items, seqlen):
    """items: list of (prompt, response). Loss is masked on the prompt part,
    so the model learns to produce the response given the prompt."""
    X, Y = [], []
    for prompt, resp in items:
        p = [b + 1 for b in prompt.encode("utf-8")]
        r = [b + 1 for b in resp.encode("utf-8")]
        maxp = max(1, seqlen // 2)
        p = p[:maxp]                       # keep the head of the prompt (question first)
        ids = (p + r)[:seqlen]
        ids = ids + [0] * (seqlen - len(ids))
        lab = ids[1:]                      # same length as X (seqlen-1)
        for i in range(min(len(p) - 1, len(lab))):
            if i >= 0:
                lab[i] = 0                 # mask prompt -> only answer tokens count
        X.append(ids[:-1])
        Y.append(lab)
    # explicit long dtype: torch.tensor([]) would default to float32 and crash embedding
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def synth_domains(ndom=3, n=300, seed=0):
    rng = random.Random(seed)
    base = ["red", "square", "moves", "fast", "left", "box"]
    data = {}
    for d in range(ndom):
        ws = [w + str(d) for w in base]  # each domain gets a UNIQUE vocabulary
        sents = []
        for _ in range(n):
            k = rng.randint(2, 5)
            sents.append(" ".join(rng.choice(ws) for _ in range(k)) + ".")
        data[d] = sents
    return data


def load_real(path):
    data = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "response" not in r:
                continue
            data.setdefault(r["domain"], []).append(r["response"])
    # map domain names to indices
    return {i: v for i, (k, v) in enumerate(data.items())}


def train_steps(model, X, Y, steps, opt, block=None, freeze_backbone=False,
                log_every=0, batch=32):
    model.train()
    if block is not None:
        for name, p in model.named_parameters():
            if name.startswith("blocks."):
                bi = int(name.split(".")[1])
                p.requires_grad = (bi == block)
            elif freeze_backbone:
                p.requires_grad = False
            else:
                p.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = True
    crit = nn.CrossEntropyLoss(ignore_index=0)
    if steps <= 0:
        return eval_loss(model, X, Y, block=block)
    losses = []
    for s in range(steps):
        idx = torch.randint(0, X.shape[0], (min(batch, X.shape[0]),))
        xb, yb = X[idx], Y[idx]
        logits = model(xb, force_block=block)
        loss = crit(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if log_every and s % log_every == 0:
            print("  step %d loss %.4f" % (s, loss.item()), flush=True)
    return sum(losses[-20:]) / min(20, len(losses))


def train_router_multi(model, Xs, targets, steps, lr=3e-3):
    """Align the shared router on ALL domains at once (avoids sequential
    overwrite). Xs: list of tensors; targets: list of block ids."""
    for p in model.router.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(model.router.parameters(), lr=lr)
    X = torch.cat(Xs)
    tgt = torch.cat([torch.full((x.shape[0],), t, dtype=torch.long) for x, t in zip(Xs, targets)]).to(X.device)
    T = X.shape[1]
    for _ in range(steps):
        h = model.inp(model.emb(X) + model.pos(torch.arange(T, device=X.device)[None, :]))
        logits = model.router(h.mean(dim=1))
        loss = F.cross_entropy(logits, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def eval_loss(model, X, Y, block=None):
    model.eval()
    crit = nn.CrossEntropyLoss(ignore_index=0)
    logits = model(X, force_block=block)
    return crit(logits.reshape(-1, logits.shape[-1]), Y.reshape(-1)).item()


def block_sizes_mb(store, n_blocks):
    out = []
    for i in range(n_blocks):
        p = store.path(i)
        out.append(round(os.path.getsize(p) / 1e6, 3) if os.path.exists(p) else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--real", default=None)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--ff", type=int, default=128)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--seqlen", type=int, default=32)
    ap.add_argument("--joint-steps", type=int, default=150)
    ap.add_argument("--block-steps", type=int, default=60)
    ap.add_argument("--router-steps", type=int, default=120)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("device:", device, flush=True)
    if device.type not in ("cpu", "cuda"):
        try:
            import torch_br  # noqa: F401  registers the Biren/custom backend
        except Exception as e:
            print("warning: custom backend plugin not loaded:", str(e)[:80], flush=True)

    if args.smoke:
        data = synth_domains(ndom=args.blocks, n=300)
    elif args.real:
        data = load_real(args.real)
    else:
        print("need --smoke or --real FILE", file=sys.stderr)
        return 2

    all_texts = [t for v in data.values() for t in v]
    if not all_texts:
        print("ERROR: no usable training text (empty data). "
              "Check data_gen output / API availability.", file=sys.stderr)
        return 3
    c2i, V = build_vocab(all_texts)
    doms = sorted(data)
    Xd, Yd, Xh, Yh = {}, {}, {}, {}
    for d in doms:
        items = data[d]
        # keep at least one training item; tiny domains (API rate-limited) get no heldout
        k = len(items) // 5 if len(items) >= 5 else 0
        Xd[d], Yd[d] = encode(items[k:], c2i, args.seqlen)
        Xh[d], Yh[d] = encode(items[:k] if k else items[-1:], c2i, args.seqlen)
        Xd[d], Yd[d] = Xd[d].to(device), Yd[d].to(device)
        Xh[d], Yh[d] = Xh[d].to(device), Yh[d].to(device)

    # fixed block count (never derived from data) so checkpoints stay compatible
    # across runs; domains are mapped onto blocks with i % n_blocks.
    n_blocks = args.blocks
    model = BlockMoE(V, d=args.d, ff=args.ff, n_blocks=n_blocks,
                     top_k=args.top_k, maxlen=args.seqlen).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    store = BlockStore(model.blocks, os.path.join(os.path.dirname(os.path.abspath(__file__)), "blocks"),
                       capacity=max(1, args.blocks // 2))
    step = 0
    if args.resume and os.path.exists(args.resume):
        try:
            ck = torch.load(args.resume, map_location="cpu")
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            step = ck["step"]
            print("resumed from %s (step %d)" % (args.resume, step), flush=True)
        except Exception as e:
            print("checkpoint incompatible with this config (%s); training fresh"
                  % str(e)[:140], flush=True)

    print("vocab=%d blocks=%d params=%d" % (V, args.blocks, count_params(model)), flush=True)
    result = {"vocab": V, "blocks": n_blocks, "params": count_params(model)}

    Xall = torch.cat([Xd[d] for d in doms])
    Yall = torch.cat([Yd[d] for d in doms])

    # ---- joint phase ----
    lj = train_steps(model, Xall, Yall, args.joint_steps, opt, batch=args.batch)
    result["joint_loss"] = round(lj, 4)

    # ---- per-block phase: train one block on its domain, freeze backbone+others ----
    before = {d: round(eval_loss(model, Xd[d], Yd[d]), 4) for d in doms}
    block_of = {}
    for i, d in enumerate(doms):
        b = i % n_blocks
        block_of[d] = b
        store.stage_in(b)
        train_steps(model, Xd[d], Yd[d], args.block_steps, opt, block=b,
                    freeze_backbone=True, batch=args.batch)
        store.save(b)
    # one multi-domain router alignment after all blocks are trained
    train_router_multi(model, [Xd[d] for d in doms],
                       [block_of[d] for d in doms], args.router_steps)
    routing = {d: round(model.router_accuracy(Xd[d], block_of[d]), 4) for d in doms}
    after = {d: round(eval_loss(model, Xd[d], Yd[d]), 4) for d in doms}
    result["routing_accuracy"] = routing
    result["per_domain_loss_before"] = before
    result["per_domain_loss_after"] = after
    result["forgetting_delta"] = {d: round(after[d] - before[d], 4) for d in doms}
    result["block_sizes_mb"] = block_sizes_mb(store, n_blocks)
    result["resident"] = store.resident()
    # heldout (never trained on) - honest generalization check
    ho = {d: round(eval_loss(model, Xh[d], Yh[d]), 4) for d in doms}
    tr = {d: round(eval_loss(model, Xd[d], Yd[d]), 4) for d in doms}
    result["heldout_per_domain_loss"] = ho
    result["train_per_domain_loss"] = tr
    result["heldout_mean"] = round(sum(ho.values()) / len(ho), 4)
    result["train_mean"] = round(sum(tr.values()) / len(tr), 4)
    result["generalization_gap"] = round(result["heldout_mean"] - result["train_mean"], 4)

    if args.ckpt:
        torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(),
                    "step": step + args.joint_steps + n_blocks * args.block_steps},
                   args.ckpt)
        result["checkpoint"] = args.ckpt

    line = json.dumps(result, ensure_ascii=False)
    print(line)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

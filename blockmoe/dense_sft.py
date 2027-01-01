# -*- coding: utf-8 -*-
"""Correct next-token SFT for the dense Kern LM, with explicit EOS stopping.

Fixes the old sft_train.py off-by-one: labels are shifted so logits at t
predict token t+1, and the final EOS is an answer target -> the model learns
to EMIT [EOS] when the answer is finished; generation truncates on it.

Anti-degeneration: every step mixes QA answer examples with random pretraining
rail windows (separate per-token mean losses, type-balanced), so the model
keeps English fluency instead of collapsing to answer-only loops.

Checkpoints are separate (dense_sft*.pt); the pretraining checkpoint is never
overwritten.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = "/tmp/code/kern"
sys.path.insert(0, HERE)
from dense_train import DenseLM, FACTS  # noqa: E402
from tok_util import vocab_size, special_id  # noqa: E402

TOK_PATH = os.path.join(HERE, "kern_tok.json")
QA_PATH = os.path.join(HERE, "qa_all.jsonl")
RAIL = "/tmp/code/kern/tokens_clean.bin"


def english(t):
    letters = sum(c.isalpha() for c in t)
    ascii_l = sum("a" <= c <= "z" or "A" <= c <= "Z" for c in t)
    return letters >= 20 and ascii_l / max(1, letters) > 0.92


def load_pairs(tok, eos):
    pairs = []
    n_raw = 0
    for l in open(QA_PATH, encoding="utf-8", errors="replace"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        p, a = r.get("prompt", ""), str(r.get("response", "")).strip()
        if not p.startswith("Q:") or not a:
            continue
        n_raw += 1
        q = p[2:].split("\n")[0].strip()
        if len(q) < 6 or not english(q + " " + a):
            continue
        qids = tok.encode("Question: " + q + "\nAnswer:").ids
        aids = tok.encode(" " + a).ids[:64] + [eos]
        if 4 <= len(qids) <= 120 and 2 <= len(aids) <= 66:
            pairs.append((qids, aids, q, a))
    print("QA pairs loaded", len(pairs), "from", n_raw, "Q-lines", flush=True)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="/tmp/output/dense_pre_sft.pt")
    ap.add_argument("--rail", default="/tmp/code/kern/tokens_clean.bin")
    ap.add_argument("--out", default="/tmp/output/dense_sft.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--qa-batch", type=int, default=48)
    ap.add_argument("--lm-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--lm-weight", type=float, default=0.5)
    ap.add_argument("--max-seconds", type=float, default=3300)
    ap.add_argument("--device", default="privateuseone")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.device != "cpu":
        import torch_br  # noqa: F401
    dev = torch.device(a.device)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    tok = Tokenizer.from_file(TOK_PATH)
    vocab = vocab_size(TOK_PATH)
    eos = special_id(TOK_PATH, "[EOS]")
    pad = special_id(TOK_PATH, "[PAD]")

    pairs = load_pairs(tok, eos)
    if len(pairs) < 100:
        print("NOT ENOUGH QA PAIRS"); return

    mm = np.memmap(a.rail, dtype=np.uint16, mode="r")
    seq = 192
    nwin = len(mm) // (seq + 1)
    train_n = nwin - 5000

    m = DenseLM(vocab, 384, 6, 6, 1536, seq).to(dev)
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    print("INIT dense step", ck.get("step"), "from", a.init, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)

    def qa_example(qids, aids):
        """Return x(192), shifted labels(192) with answer targets incl EOS."""
        full = list(qids) + list(aids)
        Q = len(qids)
        L = len(full)
        arr = full + [pad] * (seq + 1 - L)
        x = arr[:seq]
        y = arr[1:seq + 1]
        lab = [-100] * seq
        # y[t] predicts full[t+1]; answer tokens occupy full[Q..L-1]
        # -> y indices Q-1 .. L-2
        for t in range(Q - 1, L - 1):
            lab[t] = y[t]
        return x, lab

    def lm_example():
        i = int(np.random.randint(0, train_n))
        s = i * (seq + 1)
        arr = [int(v) for v in mm[s:s + seq + 1]]
        return arr[:seq], arr[1:seq + 1]

    def make_batch(qa_subset):
        xs, ys, isqa = [], [], []
        for qids, aids, _q, _a in qa_subset:
            x, lab = qa_example(qids, aids)
            xs.append(x); ys.append(lab); isqa.append(True)
        for _ in range(a.lm_batch):
            x, y = lm_example()
            xs.append(x); ys.append(y); isqa.append(False)
        X = torch.tensor(xs, dtype=torch.long, device=dev)
        Y = torch.tensor(ys, dtype=torch.long, device=dev)
        Qflag = torch.tensor(isqa, dtype=torch.bool, device=dev)
        return X, Y, Qflag

    @torch.no_grad()
    def heldout(n_eval=256, batch=64):
        m.eval(); tot, cnt = 0.0, 0
        for i in range(0, n_eval, batch):
            idx = np.arange(train_n + i, min(train_n + i + batch, nwin - 1))
            s = idx[:, None] * (seq + 1) + np.arange(seq + 1)[None, :]
            arr = np.asarray(mm[s], dtype=np.int64)
            x = torch.from_numpy(arr[:, :-1].copy()).to(dev)
            y = torch.from_numpy(arr[:, 1:].copy()).to(dev)
            tot += float(F.cross_entropy(m(x).reshape(-1, vocab), y.reshape(-1),
                                         reduction="sum"))
            cnt += y.numel()
        m.train()
        return tot / max(1, cnt)

    @torch.no_grad()
    def fact_score():
        allans = [x[1][0] for x in FACTS]
        ok_s = ok_m = 0
        for i, (q, ans) in enumerate(FACTS):
            cands = [ans[0]] + [allans[(i + j + 1) % len(allans)] for j in range(3)]
            rows = []
            qids = tok.encode("Question: " + q + "\nAnswer:").ids[-128:]
            for c in cands:
                aids = tok.encode(" " + c).ids[:40] + [eos]
                ids = qids + aids
                lg = m(torch.tensor([ids], device=dev))[0]
                lo, hi = len(qids) - 1, len(qids) - 1 + len(aids) - 1
                tgt = torch.tensor(aids[:-1], device=dev)
                s = float(F.cross_entropy(lg[lo:hi], tgt, reduction="sum"))
                rows.append((c, s, s / max(1, hi - lo)))
            ps = min(rows, key=lambda r: r[1])[0]
            pm = min(rows, key=lambda r: r[2])[0]
            ok_s += int(ps == ans[0]); ok_m += int(pm == ans[0])
        return ok_s, ok_m

    @torch.no_grad()
    def answer(q, n=40):
        qids = tok.encode("Question: " + q + "\nAnswer:").ids[-128:]
        ids = list(qids); base = len(ids); stopped = False
        m.eval()
        for _ in range(n):
            if len(ids) >= seq:
                break
            lg = m(torch.tensor([ids], device=dev))[0, -1].float()
            seen = sorted(set(ids[-64:]))
            if seen:
                lg[torch.tensor(seen, device=dev)] /= 1.15
            nx = int(lg.argmax())
            if nx == eos:
                stopped = True
                break
            if nx == pad:
                break
            ids.append(nx)
        m.train()
        txt = tok.decode(ids[base:]).replace("\n", " ").strip()
        return txt, stopped, len(ids) - base

    PROBES = [
        "What is the capital city of Australia?",
        "Which programming language was created by Guido van Rossum?",
        "What is the chemical symbol for the element gold?",
        "What is the largest planet in our solar system by mass?",
        "In what year was Wikipedia first launched?",
        "What does the HTTP status code 418 mean (one word)?",
    ]
    OPENS = [
        "The capital of Australia is",
        "Python is a programming language that",
    ]

    def evaluate(tag, do_fact=False):
        h = heldout()
        print("---- EVAL %s held %.4f ----" % (tag, h), flush=True)
        stops = 0
        for q in PROBES:
            txt, st, nt = answer(q)
            stops += int(st)
            print("  Q:", q, flush=True)
            print("   A%s (%d tok): %s" % (" [EOS-截断]" if st else "", nt,
                                           txt[:220]), flush=True)
        for q in OPENS:
            txt, st, nt = answer(q, n=40)
            print("  OPEN:", q, "->", txt[:200], ("[EOS]" if st else ""), flush=True)
        fs = fm = -1
        if do_fact:
            fs, fm = fact_score()
            print("  FACT sum %d/%d | mean %d/%d" % (fs, len(FACTS), fm, len(FACTS)),
                  flush=True)
        print("  STOP_RATE %d/%d" % (stops, len(PROBES)), flush=True)
        return {"tag": tag, "held": h, "stops": stops, "n_probe": len(PROBES),
                "fact_sum": fs, "fact_mean": fm}

    def save(path, step, ep, ev):
        torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()},
                    "step": int(ck.get("step", 0)), "sft_step": step,
                    "epoch": ep, "eval": ev,
                    "cfg": {"d": 384, "layers": 6, "heads": 6, "ff": 1536,
                            "seq": seq, "vocab": vocab}}, path)

    t0 = time.time()
    steps_per_ep = (len(pairs) + a.qa_batch - 1) // a.qa_batch
    total_steps = steps_per_ep * a.epochs
    print("steps/epoch", steps_per_ep, "total", total_steps, flush=True)

    ev0 = evaluate("init-step%s" % ck.get("step"))
    save(a.out, 0, 0, ev0)

    step = 0
    history = [ev0]
    for ep in range(1, a.epochs + 1):
        random.shuffle(pairs)
        qa_losses, lm_losses = [], []
        for i in range(0, len(pairs), a.qa_batch):
            if time.time() - t0 > a.max_seconds:
                print("TIME BUDGET STOP at ep", ep, flush=True)
                break
            subset = pairs[i:i + a.qa_batch]
            X, Y, Qf = make_batch(subset)
            lg = m(X)
            V = lg.shape[-1]
            ce = F.cross_entropy(lg.reshape(-1, V), Y.reshape(-1),
                                 ignore_index=-100, reduction="none").reshape(-1, seq)
            valid = Y != -100
            qa_l = ce[valid & Qf[:, None]].mean()
            lm_l = ce[valid & (~Qf[:, None])].mean()
            loss = qa_l + a.lm_weight * lm_l
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            frac = min(1.0, step / max(1, total_steps))
            warm = min(1.0, (step + 1) / 50.0)
            lr = a.lr * warm * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.step()
            step += 1
            qa_losses.append(float(qa_l)); lm_losses.append(float(lm_l))
            if step % 100 == 0:
                print("sft step %d ep%d qa %.4f lm %.4f lr %.2e (%.0fs)" %
                      (step, ep, float(np.mean(qa_losses[-100:])),
                       float(np.mean(lm_losses[-100:])), lr,
                       time.time() - t0), flush=True)
        do_fact = ep == a.epochs or ep % 3 == 0
        ev = evaluate("ep%d" % ep, do_fact=do_fact)
        history.append(ev)
        save(a.out, step, ep, ev)
        ep_path = "/tmp/output/dense_sft_ep%d.pt" % ep
        save(ep_path, step, ep, ev)
        print("SAVED", a.out, "and", ep_path, flush=True)
        if time.time() - t0 > a.max_seconds:
            break

    with open("/tmp/output/sft_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=1)
    print("SFT DONE steps", step, "history", json.dumps(history, ensure_ascii=False),
          flush=True)


if __name__ == "__main__":
    main()

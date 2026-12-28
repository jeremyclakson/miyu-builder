# -*- coding: utf-8 -*-
"""Evaluate a Kern LM checkpoint on the SAME external sets as SenseNova 6.9.

  - 18 real facts (exact short-answer match, same judge as bench_sensenova.py)
  - 200 physical-heldout Wikipedia fill-in-the-blank questions (bench_200.jsonl)
Metric: exact substring match (case-insensitive), objective and verifiable.
"""
import argparse
import json
import os
import sys

import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fine_moe import FineMoE
from kern_lm import FACTS, answered_ok
from tok_util import vocab_size, special_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--tok", default=os.path.join(HERE, "kern_tok.json"))
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=192)
    ap.add_argument("--seq", type=int, default=256)
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tok)
    vocab = vocab_size(a.tok)
    eos, pad = special_id(a.tok, "[EOS]"), special_id(a.tok, "[PAD]")
    m = FineMoE(vocab, a.d, a.ff, a.blocks, 1, a.seq, "gather")
    ck = torch.load(a.ckpt, map_location="cpu")
    m.load_state_dict(ck["model"]); m.eval()

    def gen(prompt, n=32):
        ids = tok.encode(prompt).ids
        bs = len(ids)
        with torch.no_grad():
            for _ in range(n):
                nxt = int(m(torch.tensor([ids[-a.seq:]]))[0, -1].argmax())
                if nxt in (eos, pad) or len(ids) >= a.seq:
                    break
                ids.append(nxt)
        return tok.decode(ids[bs:])

    f_ok = sum(answered_ok(gen("Question: %s\nAnswer:" % q, 24), ans, w)
               for q, ans, w in FACTS)
    b = [json.loads(l) for l in open(os.path.join(HERE, "bench_200.jsonl"), encoding="utf-8")]
    b_ok = 0
    for r in b:
        out = gen(r["question"] + "\nAnswer:", 24)
        b_ok += int(r["answer"].lower() in out.lower())
    print("Kern step %s | FACT %d/18 | HELDOUT200 %d/%d" %
          (ck.get("step"), f_ok, b_ok, len(b)), flush=True)


if __name__ == "__main__":
    main()

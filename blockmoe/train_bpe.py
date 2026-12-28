# -*- coding: utf-8 -*-
"""Train OUR OWN BPE tokenizer on clean real corpus (no external vocab/base).

BPE is the 'translation layer' for our model: 8192 subword units learned from
Wikipedia / StackExchange / cloze text only. ~4x fewer tokens than raw bytes at
equal text, so 4x more real text per second on weak CPU.
"""
import argparse
import json
import os

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "clean_text.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "kern_tok.json"))
    ap.add_argument("--vocab", type=int, default=8192)
    a = ap.parse_args()

    tok = Tokenizer(BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()

    def batches(path, size=1000):
        buf = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                buf.append(json.loads(line)["text"])
                if len(buf) >= size:
                    yield buf; buf = []
        if buf:
            yield buf

    trainer = BpeTrainer(vocab_size=a.vocab, min_frequency=2,
                         special_tokens=["[UNK]", "[EOS]", "[PAD]"])
    tok.train_from_iterator(batches(a.data), trainer=trainer)
    tok.save(a.out)
    enc = tok.encode("The capital of Australia is Canberra. def is_even(n): return n % 2 == 0")
    print("saved", a.out, "vocab", len(json.load(open(a.out, encoding="utf-8"))["model"]["vocab"]),
          "sample tokens", len(enc.ids),
          "roundtrip", tok.decode(enc.ids)[:100], flush=True)


if __name__ == "__main__":
    main()

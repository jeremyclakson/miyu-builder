# -*- coding: utf-8 -*-
"""Byte-level vs subword pretraining efficiency at EQUAL compute.
Pure-Python word tokenizer (NO external tokenizers lib -> no import failures).
Same real corpus, same steps/params. If word-level has lower heldout loss at
equal compute, coarser encoding = more capability without more GPU.
"""
import collections
import json
import os
import re
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))


def load_texts():
    texts = []
    for name in ("seed_all.jsonl", "seed_bulk.jsonl", "seed_real.jsonl"):
        p = os.path.join(HERE, name)
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8-sig"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("response"):
                texts.append(r["response"][:300])
    return texts


class GRULM(nn.Module):
    def __init__(self, vocab, d=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        h, _ = self.gru(self.emb(x))
        return self.head(h)


def pack(seqs, maxlen):
    X = torch.zeros(len(seqs), maxlen, dtype=torch.long)
    for i, s in enumerate(seqs):
        a = s[:maxlen]
        X[i, :len(a)] = torch.tensor(a)
    return X


def build_word_vocab(texts, size=8000):
    cnt = collections.Counter()
    for t in texts:
        cnt.update(re.findall(r"\w+", t.lower()))
    words = ["<pad>", "<unk>"] + [w for w, _ in cnt.most_common(size - 2)]
    return {w: i for i, w in enumerate(words)}


def train_eval(name, vocab, train, test, maxlen, steps=200, d=128):
    torch.manual_seed(0)
    X, Xh = pack(train, maxlen), pack(test, maxlen)
    m = GRULM(vocab, d)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    m.train()
    t0 = time.time()
    for s in range(steps):
        i = torch.randint(0, X.shape[0], (16,))
        xb = X[i]
        lg = m(xb)
        loss = crit(lg[:, :-1].reshape(-1, vocab), xb[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 50 == 0:
            print("  %s step %d loss %.4f (%.0fs)" % (name, s, loss.item(), time.time() - t0), flush=True)
    m.eval()
    with torch.no_grad():
        hl = crit(m(Xh)[:, :-1].reshape(-1, vocab), Xh[:, 1:].reshape(-1)).item()
    print("%s train %.4f HELDOUT %.4f maxlen %d steps %d (%.0fs)" %
          (name, loss.item(), hl, maxlen, steps, time.time() - t0), flush=True)
    return hl


def main():
    torch.set_num_threads(4)
    texts = load_texts()
    print("texts:", len(texts), flush=True)
    n = max(2, len(texts) // 10)
    te, tr = texts[:n], texts[n:]

    # byte-level: maxlen 256
    byte_tr = [[b + 1 for b in t.encode("utf-8")] for t in tr]
    byte_te = [[b + 1 for b in t.encode("utf-8")] for t in te]
    print("running byte-level...", flush=True)
    hb = train_eval("BYTE", 257, byte_tr, byte_te, 256)

    # word-level (coarser than BPE but same idea): maxlen 128
    vocab = build_word_vocab(tr, 8000)
    def wenc(t):
        return [vocab.get(w, 1) for w in re.findall(r"\w+", t.lower())]
    w_tr = [wenc(t) for t in tr]
    w_te = [wenc(t) for t in te]
    print("running WORD (vocab %d)..." % len(vocab), flush=True)
    hw = train_eval("WORD", len(vocab), w_tr, w_te, 128)

    print("COMPARE byte %.4f vs word %.4f (lower=better at equal compute)" % (hb, hw), flush=True)


if __name__ == "__main__":
    main()

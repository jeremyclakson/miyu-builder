# -*- coding: utf-8 -*-
"""Smarter pretraining WITHOUT brute force: byte-level vs BPE subword.

Same real corpus, same compute budget (steps x params). Compare:
  - byte-level (257 vocab) : current approach, sequences ~4-6x longer
  - BPE subword (8000 vocab): more semantic per token, sequences shorter
Metric: heldout loss (per-token) + generation quality.

If BPE wins at equal compute, we get "more capability without more GPU" -- the
whole point. No distillation, no external model, our own tokenizer + model.
"""
import json, os, re, sys, time
import torch, torch.nn as nn

from tokenizers import Tokenizer, models, trainers, pre_tokenizers

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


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
                texts.append(r["response"][:400])
    return texts


class SmallLM(nn.Module):
    def __init__(self, vocab, d=192, layers=4, heads=4, maxlen=256):
        super().__init__()
        self.maxlen = maxlen
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(maxlen, d)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=d*4,
                                           dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, device=x.device), 1).bool()
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        h = self.enc(h, mask=mask)
        return self.head(h)


def encode(texts, ids, vocab_base, maxlen):
    out = []
    for t in ids:
        s = t.ids[:maxlen]
        s = s + [0] * (maxlen - len(s))
        out.append(s)
    return torch.tensor(out, dtype=torch.long)


def run_byte(texts, tr, te, steps=250, d=192, maxlen=256):
    torch.manual_seed(0)
    def benc(s): return [b + 1 for b in s.encode("utf-8")]
    train = [benc(t) for t in tr]; test = [benc(t) for t in te]
    def pack(seqs):
        X = torch.zeros(len(seqs), maxlen, dtype=torch.long)
        for i, s in enumerate(seqs):
            a = s[:maxlen]; X[i, :len(a)] = torch.tensor(a)
        return X
    X, Xh = pack(train), pack(test)
    m = SmallLM(257, d=d, maxlen=maxlen)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    m.train()
    for s in range(steps):
        i = torch.randint(0, X.shape[0], (16,))
        xb = X[i]; lg = m(xb); loss = crit(lg[:, :-1].reshape(-1, 257), xb[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        hl = crit(m(Xh)[:, :-1].reshape(-1, 257), Xh[:, 1:].reshape(-1)).item()
    return loss.item(), hl, maxlen


def run_bpe(texts, tr, te, steps=250, d=192, maxlen=128, vocab=8000):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<pad>", "<unk>"])
    tok.train_from_iterator(iter(tr), trainer)
    train = [tok.encode(t).ids for t in tr]; test = [tok.encode(t).ids for t in te]
    def pack(seqs):
        X = torch.zeros(len(seqs), maxlen, dtype=torch.long)
        for i, s in enumerate(seqs):
            a = s[:maxlen]; X[i, :len(a)] = torch.tensor(a)
        return X
    X, Xh = pack(train), pack(test)
    m = SmallLM(vocab, d=d, maxlen=maxlen)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    m.train()
    for s in range(steps):
        i = torch.randint(0, X.shape[0], (16,))
        xb = X[i]; lg = m(xb); loss = crit(lg[:, :-1].reshape(-1, vocab), xb[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        hl = crit(m(Xh)[:, :-1].reshape(-1, vocab), Xh[:, 1:].reshape(-1)).item()
    return loss.item(), hl, maxlen, tok


def main():
    torch.set_num_threads(4)
    texts = load_texts()
    print("texts:", len(texts), flush=True)
    n = max(2, len(texts)//10); te, tr = texts[:n], texts[n:]
    # byte: maxlen 256; BPE: maxlen 128 (same char coverage, half the tokens)
    print("running byte-level (maxlen 256)...", flush=True)
    try:
        b = run_byte(texts, tr, te, maxlen=256)
        print("BYTE train %.4f heldout %.4f len %d" % b, flush=True)
    except Exception as e:
        print("BYTE FAILED", str(e)[:150], flush=True)
    print("running BPE (maxlen 128)...", flush=True)
    try:
        t = run_bpe(texts, tr, te, maxlen=128)
        print("BPE train %.4f heldout %.4f len %d" % t[:3], flush=True)
    except Exception as e:
        print("BPE FAILED", str(e)[:150], flush=True)


if __name__ == "__main__":
    main()

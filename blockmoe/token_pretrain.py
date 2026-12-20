# -*- coding: utf-8 -*-
"""Byte-level vs BPE pretraining efficiency at EQUAL compute.
Uses a small GRU LM (fast/stable on CPU) so the comparison itself is the point.
Same real corpus, same steps/params. If BPE has lower heldout loss at equal
compute, subword encoding = more capability without more GPU.
"""
import json, os, sys, time
import torch, torch.nn as nn
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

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
        a = s[:maxlen]; X[i, :len(a)] = torch.tensor(a)
    return X


def train_eval(name, vocab, train, test, maxlen, steps=200, d=128):
    torch.manual_seed(0)
    X, Xh = pack(train, maxlen), pack(test, maxlen)
    m = GRULM(vocab, d)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    m.train(); t0 = time.time()
    for s in range(steps):
        i = torch.randint(0, X.shape[0], (16,))
        xb = X[i]; lg = m(xb)
        loss = crit(lg[:, :-1].reshape(-1, vocab), xb[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 50 == 0:
            print("  %s step %d loss %.4f (%.0fs)" % (name, s, loss.item(), time.time()-t0), flush=True)
    m.eval()
    with torch.no_grad():
        hl = crit(m(Xh)[:, :-1].reshape(-1, vocab), Xh[:, 1:].reshape(-1)).item()
    print("%s train %.4f HELDOUT %.4f maxlen %d steps %d (%.0fs)" %
          (name, loss.item(), hl, maxlen, steps, time.time()-t0), flush=True)
    return hl


def main():
    torch.set_num_threads(4)
    texts = load_texts()
    print("texts:", len(texts), flush=True)
    n = max(2, len(texts)//10); te, tr = texts[:n], texts[n:]
    # byte-level: maxlen 256
    byte_tr = [[b+1 for b in t.encode("utf-8")] for t in tr]
    byte_te = [[b+1 for b in t.encode("utf-8")] for t in te]
    print("running byte-level...", flush=True)
    hb = train_eval("BYTE", 257, byte_tr, byte_te, 256)
    # BPE: maxlen 128 (half the tokens for similar char coverage)
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.train_from_iterator(iter(tr), trainers.BpeTrainer(vocab_size=8000, special_tokens=["<pad>", "<unk>"]))
    bpe_tr = [tk.encode(t).ids for t in tr]; bpe_te = [tk.encode(t).ids for t in te]
    print("running BPE (vocab %d)..." % tk.get_vocab_size(), flush=True)
    ht = train_eval("BPE", tk.get_vocab_size(), bpe_tr, bpe_te, 128)
    print("COMPARE byte %.4f vs bpe %.4f (lower=better at equal compute)" % (hb, ht), flush=True)


if __name__ == "__main__":
    main()

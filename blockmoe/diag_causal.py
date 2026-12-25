# -*- coding: utf-8 -*-
"""Decisive diagnostic: can a STANDARD causal Transformer (no MoE routing)
learn to generate coherent text on our real 16k corpus?

Separates two hypotheses:
  - if YES -> the bug is sequence-level MoE routing (incompatible with
    autoregression); fix router to per-token + load balancing.
  - if NO  -> the problem is data / training objective / tokenization, not MoE.
"""
import json, os, re, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sparse_main import load_items, encode_pairs, split_heldout

VOCAB = 259  # 1..257 bytes, 0=EOS, 258=PAD


class CausalLM(nn.Module):
    def __init__(self, vocab=VOCAB, d=256, layers=4, heads=4, seq=128):
        super().__init__()
        self.seq = seq
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        layer = nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        T = x.shape[1]
        m = torch.triu(torch.ones(T, T, device=x.device), 1).bool()
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        return self.head(self.enc(h, mask=m))


@torch.no_grad()
def gen(m, p, mn=50):
    raw = [b + 1 for b in p.encode("utf-8")]
    ids = raw[:m.seq // 2]
    for _ in range(mn):
        n = int(m(torch.tensor([ids[-m.seq:]]))[0, -1].argmax())
        if n in (0, 258) or len(ids) >= m.seq: break
        ids.append(n)
    return bytes(max(0, b - 1) for b in ids[len(raw[:m.seq // 2]):]).decode("utf-8", "replace")


def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    data_dir = sys.argv[1] if len(sys.argv) > 1 else r"D:\model\jiansu\ghtrain\blockmoe"
    items = load_items(os.path.join(data_dir, "filtered.jsonl"))
    ho = load_items(os.path.join(data_dir, "heldout_fixed.jsonl"))
    hk = {(p.strip(), a[:120].strip()) for p, a in ho}
    tr = [(p, a) for p, a in items if (p.strip(), a[:120].strip()) not in hk]
    print("train", len(tr), "heldout", len(ho), flush=True)
    if len(tr) < 1000:
        print("NOT ENOUGH REAL DATA"); return

    X, Y = encode_pairs(tr, 128)
    Xh, Yh = encode_pairs(ho[:200], 128)
    m = CausalLM()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    m.train(); t0 = time.time()
    for s in range(600):
        i = torch.randint(0, X.shape[0], (32,))
        lg = m(X[i]); loss = crit(lg.reshape(-1, VOCAB), Y[i].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 100 == 0:
            m.eval()
            with torch.no_grad():
                hl = F.cross_entropy(m(Xh).reshape(-1, VOCAB), Yh.reshape(-1), ignore_index=-100)
            m.train()
            print("step %d train %.4f heldout %.4f (%.0fs)" % (s, loss.item(), hl.item(), time.time()-t0), flush=True)
    m.eval()
    for p in ["def is_even(n):", "The Roman Empire fell because",
              "Q: What is a variable in Python?\nA:", "A black hole is"]:
        print(">>> %r\n    %r" % (p, gen(m, p)), flush=True)


if __name__ == "__main__":
    main()

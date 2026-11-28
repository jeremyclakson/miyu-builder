#!/usr/bin/env python3
"""Cloud training (GitHub Actions): LIGHTWEIGHT expert weights (few MB).
User direction: our weights should be much smaller than GPU models.
Word-level LSTM, ~1M params, ~4MB - trains fast within free minutes."""
import torch, torch.nn as nn, jieba, time, os, random
from collections import Counter
torch.manual_seed(42);random.seed(42)

CORPUS='corpus.txt';OUT='model.pt'
if not os.path.exists(CORPUS):
    print('no corpus.txt');raise SystemExit(1)
text=open(CORPUS,encoding='utf-8').read()
words=list(jieba.cut(text));cnt=Counter(words)
VOCAB=3000
common=['<pad>','<unk>','<bos>','<eos>']+[w for w,c in cnt.most_common(VOCAB) if w not in ('<pad>','<unk>')]
w2i={w:i for i,w in enumerate(common)}
ids=[w2i.get(w,1) for w in words]
print(f'corpus {len(text)} chars, {len(words)} tokens, vocab {len(common)}',flush=True)

class Expert(nn.Module):
    """Lightweight expert: embedding + LSTM + head. ~1M params = ~4MB."""
    def __init__(s,V,d=128,h=128):
        super().__init__();s.emb=nn.Embedding(V,d)
        s.lstm=nn.LSTM(d,h,batch_first=True);s.head=nn.Linear(h,V)
    def forward(s,x,st=None):
        e=s.emb(x);o,st=s.lstm(e,st);return s.head(o),st

V=len(common);SEQ=40;B=24;STEPS=int(os.environ.get('STEPS','2000'))
M=Expert(V);opt=torch.optim.Adam(M.parameters(),lr=3e-3);crit=nn.CrossEntropyLoss()
nparam=sum(p.numel() for p in M.parameters())
print(f'params: {nparam/1e6:.2f}M (~{nparam*4/1e6:.1f}MB weights), steps={STEPS}',flush=True)
def batch():
    if len(ids)<=SEQ+1:raise RuntimeError('corpus too small')
    idx=[random.randint(0,len(ids)-SEQ-1) for _ in range(B)]
    return (torch.stack([torch.tensor(ids[i:i+SEQ]) for i in idx]),
            torch.stack([torch.tensor(ids[i+1:i+SEQ+1]) for i in idx]))
t0=time.time()
for st in range(STEPS):
    x,y=batch();opt.zero_grad();o,_=M(x)
    loss=crit(o.reshape(-1,V),y.reshape(-1));loss.backward();opt.step()
    if st%500==0 or st==STEPS-1:
        print(f'step {st}: loss={loss.item():.3f} t={time.time()-t0:.0f}s',flush=True)
torch.save({'state':M.state_dict(),'vocab':common,'d':128,'h':128},OUT)
print(f'saved {OUT}: {os.path.getsize(OUT)/1e6:.1f}MB',flush=True)

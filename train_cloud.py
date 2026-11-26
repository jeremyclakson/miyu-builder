#!/usr/bin/env python3
"""Cloud training (GitHub Actions): train an agent-capable language model.
Uses PyTorch on ubuntu-latest (7GB RAM, no local 4GB limit)."""
import torch, torch.nn as nn, jieba, time, os, random
from collections import Counter

CORPUS='corpus.txt'
OUT='model.pt'
torch.manual_seed(42);random.seed(42)

text=open(CORPUS,encoding='utf-8').read()
words=list(jieba.cut(text));cnt=Counter(words)
VOCAB=3000
common=['<pad>','<unk>','<bos>','<eos>']+[w for w,c in cnt.most_common(VOCAB) if w not in ('<pad>','<unk>')]
w2i={w:i for i,w in enumerate(common)}
ids=[w2i.get(w,1) for w in words]
print(f'corpus {len(text)} chars, {len(words)} tokens, vocab {len(common)}',flush=True)

class GPT(nn.Module):
    def __init__(s,V,d=384,nl=6,nh=6,seq=128):
        super().__init__();s.seq=seq
        s.tok=nn.Embedding(V,d);s.pos=nn.Embedding(seq,d)
        layer=nn.TransformerEncoderLayer(d_model=d,nhead=nh,dim_feedforward=d*4,batch_first=True,dropout=0.1)
        s.enc=nn.TransformerEncoder(layer,nl);s.head=nn.Linear(d,V)
    def forward(s,x):
        B,T=x.shape;pos=torch.arange(T).unsqueeze(0).expand(B,T)
        h=s.tok(x)+s.pos(pos)
        mask=torch.triu(torch.ones(T,T)*float('-inf'),diagonal=1)
        return s.head(s.enc(h,mask=mask))

V=len(common);SEQ=128;B=16;STEPS=int(os.environ.get('STEPS','3000'))
M=GPT(V);opt=torch.optim.Adam(M.parameters(),lr=3e-3);crit=nn.CrossEntropyLoss()
print(f'params: {sum(p.numel() for p in M.parameters())/1e6:.2f}M, steps={STEPS}',flush=True)
def batch():
    idx=[random.randint(0,max(0,len(ids)-SEQ-1)) for _ in range(B)]
    x=torch.stack([torch.tensor(ids[i:i+SEQ]) for i in idx])
    y=torch.stack([torch.tensor(ids[i+1:i+SEQ+1]) for i in idx])
    return x,y
t0=time.time()
for st in range(STEPS):
    x,y=batch();opt.zero_grad();o=M(x);loss=crit(o.reshape(-1,V),y.reshape(-1));loss.backward();opt.step()
    if st%200==0 or st==STEPS-1:
        print(f'step {st}: loss={loss.item():.3f} t={time.time()-t0:.0f}s',flush=True)
torch.save({'state':M.state_dict(),'vocab':common,'d':384,'nl':6,'nh':6,'seq':SEQ},OUT)
print(f'saved {OUT} {os.path.getsize(OUT)/1024:.0f}KB',flush=True)

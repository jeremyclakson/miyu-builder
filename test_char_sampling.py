# -*- coding: utf-8 -*-
"""Char-level expert with top-k/temperature sampling (fixes greedy repetition loops)."""
import torch, torch.nn as nn, io, sys, math
class Expert(nn.Module):
    def __init__(s,V,d,h):
        super().__init__();s.emb=nn.Embedding(V,d);s.lstm=nn.LSTM(d,h,batch_first=True);s.head=nn.Linear(h,V)
    def forward(s,x,st=None):
        e=s.emb(x);o,st=s.lstm(e,st);return s.head(o),st
path=sys.argv[1] if len(sys.argv)>1 else r'D:\model\jiansu\ghtrain\experts_char\python_expert.pt'
ck=torch.load(path,map_location='cpu',weights_only=False)
vocab=ck['vocab'];V=len(vocab);c2i={c:i for i,c in enumerate(vocab)}
M=Expert(V,ck['d'],ck['h']);M.load_state_dict(ck['state']);M.eval()
print(f'domain={ck.get("domain")} char_vocab={V}')

def gen(prompt,n=150,temp=0.7,topk=8):
    toks=[c for c in prompt if c in c2i][-60:]
    if not toks:toks=[vocab[0]]
    x=torch.tensor([[c2i[c] for c in toks]]);st=None;out=[]
    with torch.no_grad():
        for _ in range(n):
            o,st=M(x,st);logits=o[0,-1]/temp
            # top-k filter
            vals,idx=torch.topk(logits,min(topk,V))
            probs=torch.softmax(vals,dim=-1)
            c=int(torch.multinomial(probs,1)[0]);tok=int(idx[c])
            out.append(vocab[tok]);x=torch.tensor([[tok]])
    return ''.join(out)

res=io.StringIO()
for q in ['def main','list append(','Python function']:
    res.write(f'seed: {q} [temp=0.7 topk=8]\n  -> {gen(q)}\n\n')
open(r'D:\model\jiansu\ghtrain\char_samples_sampled.txt','w',encoding='utf-8').write(res.getvalue())
print('written')

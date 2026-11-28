# -*- coding: utf-8 -*-
"""Test char-level domain expert (no jieba, no <unk>)."""
import torch, torch.nn as nn, io, sys
class Expert(nn.Module):
    def __init__(s,V,d,h):
        super().__init__();s.emb=nn.Embedding(V,d);s.lstm=nn.LSTM(d,h,batch_first=True);s.head=nn.Linear(h,V)
    def forward(s,x,st=None):
        e=s.emb(x);o,st=s.lstm(e,st);return s.head(o),st
path=sys.argv[1] if len(sys.argv)>1 else r'D:\model\jiansu\ghtrain\experts\python_expert.pt'
ck=torch.load(path,map_location='cpu',weights_only=False)
vocab=ck['vocab'];V=len(vocab);c2i={c:i for i,c in enumerate(vocab)}
M=Expert(V,ck['d'],ck['h']);M.load_state_dict(ck['state']);M.eval()
print(f'domain={ck.get("domain")} char_vocab={V} params={sum(p.numel() for p in M.parameters())/1e6:.2f}M')
def gen(prompt,n=120):
    toks=[c for c in prompt if c in c2i][-60:]
    if not toks:toks=[vocab[0]]
    x=torch.tensor([[c2i[c] for c in toks]]);st=None;out=[]
    with torch.no_grad():
        for _ in range(n):
            o,st=M(x,st);c=int(o[0,-1].argmax());out.append(vocab[c]);x=torch.tensor([[c]])
    return ''.join(out)
res=io.StringIO()
for q in ['def main','list append(','用户: 什么是列表','Python function']:
    res.write(f'seed: {q}\n  -> {gen(q)}\n\n')
open(r'D:\model\jiansu\ghtrain\char_samples.txt','w',encoding='utf-8').write(res.getvalue())
print('written')

# -*- coding: utf-8 -*-
"""Test a cloud-trained domain expert."""
import torch, torch.nn as nn, io, jieba, sys
class Expert(nn.Module):
    def __init__(s,V,d,h):
        super().__init__();s.emb=nn.Embedding(V,d);s.lstm=nn.LSTM(d,h,batch_first=True);s.head=nn.Linear(h,V)
    def forward(s,x,st=None):
        e=s.emb(x);o,st=s.lstm(e,st);return s.head(o),st
path=sys.argv[1] if len(sys.argv)>1 else r'D:\model\jiansu\ghtrain\experts\python_expert.pt'
ck=torch.load(path,map_location='cpu',weights_only=False)
vocab=ck['vocab'];V=len(vocab);w2i={w:i for i,w in enumerate(vocab)}
M=Expert(V,ck['d'],ck['h']);M.load_state_dict(ck['state']);M.eval()
print(f'domain={ck.get("domain")} vocab={V} params={sum(p.numel() for p in M.parameters())/1e6:.2f}M')
def gen(prompt,n=60):
    toks=[w for w in jieba.cut(prompt) if w in w2i][-20:]
    if not toks:toks=['用户']
    x=torch.tensor([[w2i[t] for t in toks]]);st=None;out=[]
    with torch.no_grad():
        for _ in range(n):
            o,st=M(x,st);c=int(o[0,-1].argmax());out.append(vocab[c]);x=torch.tensor([[c]])
    return ''.join(out)
res=io.StringIO()
for q in ['list append','Python function','用户: 什么是列表','def main']:
    res.write(f'seed: {q}\n  -> {gen(q)}\n\n')
open(r'D:\model\jiansu\ghtrain\domain_samples.txt','w',encoding='utf-8').write(res.getvalue())
print('written')

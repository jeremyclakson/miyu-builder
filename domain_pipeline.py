#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cloud domain pipeline (runs in GitHub Actions, fast cloud network):
  1. search GitHub repos for a domain
  2. download tarballs via codeload (fast in cloud)
  3. extract text source -> domain corpus
  4. train a LIGHTWEIGHT domain expert (few MB) on that corpus
  5. save model.pt -> upload as artifact

Usage (in Actions): python domain_pipeline.py <domain> [max_mb] [steps]
"""
import os, sys, json, urllib.request, urllib.parse, tarfile, time, random
import torch, torch.nn as nn, jieba
from collections import Counter

DOMAIN=sys.argv[1] if len(sys.argv)>1 else 'python'
MAX_MB=int(os.environ.get('MAX_MB','200'))
STEPS=int(os.environ.get('STEPS','2000'))
TOK=os.environ.get('GH_TOKEN','')
H={'Authorization':f'Bearer {TOK}','User-Agent':'jiansu-domain','Accept':'application/vnd.github+json'}

QUERIES={
 'python':['language:Python stars:>1000'],
 'java':['language:Java stars:>1000'],
 'c':['language:C stars:>1000'],
 'algorithms':['algorithm data structure in:name,description stars:>500'],
 'web':['javascript frontend react in:name,description stars:>500'],
 'systems':['operating system kernel in:name,description stars:>500'],
 'data':['database sql data engineering in:name,description stars:>500'],
 'ai':['machine learning deep learning in:name,description stars:>500'],
 'security':['security cryptography in:name,description stars:>500'],
 'games':['game engine in:name,description stars:>500'],
 'rust':['language:Rust stars:>500'],
 'go':['language:Go stars:>500'],
}
EXT=('.py','.java','.c','.h','.cpp','.js','.ts','.md','.rst','.txt','.go','.rs','.sh','.sql','.html','.css')

def search(q,per_page=6):
    url='https://api.github.com/search/repositories?'+urllib.parse.urlencode({'q':q,'per_page':per_page,'sort':'stars'})
    req=urllib.request.Request(url,headers=H)
    d=json.loads(urllib.request.urlopen(req,timeout=30).read().decode())
    return d.get('items',[])

def fetch_text(repo,dest):
    full=repo['full_name'];branch=repo.get('default_branch','main')
    url=f'https://codeload.github.com/{full}/tar.gz/refs/heads/{branch}'
    path=dest+'.tar.gz';out=[]
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'jiansu-domain'})
        with urllib.request.urlopen(req,timeout=180) as r,open(path,'wb') as f:
            while True:
                c=r.read(131072)
                if not c:break
                f.write(c)
        # PURE CODE ONLY: keep language-specific source files, drop README/docs/markdown.
        CODE_EXT={'python':('.py',),'java':('.java',),'c':('.c','.h'),
                  'javascript':('.js','.ts'),'web':('.js','.ts','.html','.css'),
                  'go':('.go',),'rust':('.rs',)}
        exts=CODE_EXT.get(DOMAIN,('.py','.java','.c','.h','.cpp','.go','.rs'))
        with tarfile.open(path,'r:gz') as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.lower().endswith(exts) or m.size>900_000:continue
                # skip only obvious non-source dirs (vendor/generated); keep main source
                low=m.name.lower()
                if any(x in low for x in ('/vendor/','/node_modules/','/__pycache__/','/.git/')):continue
                data=tf.extractfile(m).read()
                try:t=data.decode('utf-8')
                except:continue
                if len(t)<80:continue
                # keep source files; drop only obvious markdown/doc content
                if m.name.lower().endswith(('.md','.rst','.txt')):continue
                if t.count('http')>5:continue
                out.append(t)
        os.remove(path)
    except Exception as e:
        print(f'  [skip {full}] {e}',flush=True)
        if os.path.exists(path):os.remove(path)
    return out

def main():
    random.seed(42);torch.manual_seed(42)
    print(f'[domain] {DOMAIN} max={MAX_MB}MB steps={STEPS}',flush=True)
    texts=[]
    for q in QUERIES.get(DOMAIN,[DOMAIN+' tutorial']):
        for repo in search(q):
            print(f'  fetching {repo["full_name"]} ({repo["size"]/1024:.0f}MB)',flush=True)
            texts+=fetch_text(repo,'/tmp/repo')
            total=sum(len(t) for t in texts)
            if total>MAX_MB*1024*1024:break
        if sum(len(t) for t in texts)>MAX_MB*1024*1024:break
    corpus='\n'.join(texts)
    print(f'[domain] corpus: {len(corpus)} chars, {len(texts)} files',flush=True)
    if len(corpus)<1000:
        print('[domain] too little data - abort');return

    # CHAR-LEVEL encoding: every character is a token - no <unk> ever.
    # Handles Chinese, English, code symbols uniformly (fixes word-level mismatch).
    sub=corpus[:3_000_000]
    chars=sorted(set(sub))  # all distinct chars in corpus
    vocab=chars              # char -> index directly (no special tokens needed)
    cvocab={c:i for i,c in enumerate(vocab)}
    ids=[cvocab[c] for c in sub]
    V=len(vocab)
    print(f'[domain] char vocab: {V} chars',flush=True)
    class Expert(nn.Module):
        def __init__(s,V,d=256,h=256):
            super().__init__();s.emb=nn.Embedding(V,d);s.lstm=nn.LSTM(d,h,batch_first=True);s.head=nn.Linear(h,V)
        def forward(s,x,st=None):
            e=s.emb(x);o,st=s.lstm(e,st);return s.head(o),st
    SEQ=120;B=24   # char-level needs longer context
    M=Expert(len(vocab));opt=torch.optim.Adam(M.parameters(),lr=3e-3);crit=nn.CrossEntropyLoss()
    t0=time.time()
    for st in range(STEPS):
        idx=[random.randint(0,len(ids)-SEQ-1) for _ in range(B)]
        x=torch.stack([torch.tensor(ids[i:i+SEQ]) for i in idx])
        y=torch.stack([torch.tensor(ids[i+1:i+SEQ+1]) for i in idx])
        opt.zero_grad();o,_=M(x);loss=crit(o.reshape(-1,len(vocab)),y.reshape(-1));loss.backward();opt.step()
        if st%500==0 or st==STEPS-1:
            print(f'  step {st}: loss={loss.item():.3f} t={time.time()-t0:.0f}s',flush=True)
    torch.save({'state':M.state_dict(),'vocab':vocab,'d':256,'h':256,'domain':DOMAIN},f'{DOMAIN}_expert.pt')
    print(f'[domain] saved {DOMAIN}_expert.pt {os.path.getsize(DOMAIN+"_expert.pt")/1e6:.1f}MB',flush=True)

if __name__=='__main__':main()

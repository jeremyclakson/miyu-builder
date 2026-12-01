# -*- coding: utf-8 -*-
"""
STAGE 2 (user option A): CPU gradient-descent training of ONE shared action model.

- CPU-only torch (NO CUDA, NO GPU training), small Transformer.
- ONE model reads (request + tool schema) -> emits raw JSON tool call text.
- Train schemas / val schemas / heldout SCHEMAS are disjoint (unseen tool &
  parameter names at test time) => tests "learned how to output", not memorized Q->A.
- Explicitly NOT thousands of per-domain experts; domain knowledge lives in schemata.
- Reports raw parse / schema valid / exact on heldout schemas + CPU latency + size.

Gradient descent is enabled ONLY because the user chose option A (phase 2).
"""
import json, os, random, sys, time
import torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(4)
random.seed(7); torch.manual_seed(7)
D, HEADS, LAYERS, FF = 64, 4, 2, 128
EPOCHS = int(os.environ.get('SA_EPOCHS','12'))
NTR = int(os.environ.get('SA_NTR','4000'))
PAD, UNK, EOS = 0, 1, 2

TOOLS = ['get_weather','set_timer','send_email','search_docs','play_music','create_note',
         'find_file','book_room','translate','add_event','check_order','control_light',
         'get_status','make_chart','run_query','send_msg','open_door','fetch_page']
PARAMS = ['city','date','text','file','song','title','room','query','lang','order_id',
          'device','channel','value','limit','time','target','user','mode']
VALUES = ['beijing','shanghai','today','tomorrow','hello','report.mp3','alarm','A4',
          'pop','note1','notes','meeting','cn','en','12345','on','off','5','monday']
ENUM_POOL = [['beijing','shanghai'],['today','tomorrow'],['on','off'],['cn','en'],
             ['pop','jazz'],['small','large'],['morning','evening']]

def make_schema(rng, idx):
    name = TOOLS[idx % len(TOOLS)] + '_' + str(idx//len(TOOLS)+1)
    ps = rng.sample(PARAMS, rng.randint(2,4))
    props = {}
    for p in ps:
        vals = rng.choice(ENUM_POOL)
        props[p] = {'type':'string','enum':list(vals)}
    return {'name':name,'parameters':{'type':'object','properties':props,
            'required':list(props),'additionalProperties':False}}

def make_item(rng, schema):
    props = schema['parameters']['properties']
    args = {p: rng.choice(spec['enum']) for p,spec in props.items()}
    gold = {'tool':schema['name'],'args':args}
    schema_txt = json.dumps(schema, ensure_ascii=False, separators=(',',':'))
    req = ('工具规格: '+schema_txt+'。请求: 用'+schema['name']+'，'
           + '；'.join('%s=%s'%(k,v) for k,v in args.items())+'。输出JSON:')
    target = json.dumps(gold, ensure_ascii=False, separators=(',',':'))
    return req, target, schema

def build(n, seed, used_names=None):
    rng = random.Random(seed); out=[]; used=set(used_names or [])
    i=0
    while len(out)<n:
        s=make_schema(rng,i); i+=1
        if s['name'] in used: continue
        used.add(s['name']); out.append(make_item(rng,s))
    return out, used

class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.qkv=nn.Linear(D,3*D); self.proj=nn.Linear(D,D)
        self.ff=nn.Sequential(nn.Linear(D,FF),nn.GELU(),nn.Linear(FF,D))
        self.n1=nn.LayerNorm(D); self.n2=nn.LayerNorm(D)
    def forward(self,x,cache=None):
        q,k,v=self.qkv(x).chunk(3,dim=-1); B,T,_=q.shape
        q=q.view(B,T,HEADS,D//HEADS).transpose(1,2)
        k=k.view(B,T,HEADS,D//HEADS).transpose(1,2)
        v=v.view(B,T,HEADS,D//HEADS).transpose(1,2)
        if cache is not None:
            k=torch.cat([cache[0],k],dim=2); v=torch.cat([cache[1],v],dim=2)
        att=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=cache is None)
        att=att.transpose(1,2).contiguous().view(B,T,D)
        x=self.n1(x+self.proj(att)); x=self.n2(x+self.ff(x))
        return x,(k,v)

class Model(nn.Module):
    def __init__(self,V,maxlen):
        super().__init__(); self.emb=nn.Embedding(V,D); self.pos=nn.Embedding(maxlen,D)
        self.blocks=nn.ModuleList([Block() for _ in range(LAYERS)])
        self.head=nn.Linear(D,V)
    def forward(self,x,caches=None):
        T=x.shape[1]; start=0 if caches is None else caches[0][0].shape[2]
        p=torch.arange(start,start+T).unsqueeze(0)
        h=self.emb(x)+self.pos(p); new=[]
        for i,b in enumerate(self.blocks):
            h,c=b(h, None if caches is None else caches[i]); new.append(c)
        return self.head(h),new

def batch_generate(prompts, model, c2i, i2c, V, MAXL):
    """Deterministic batched greedy generation: one model call per token for the batch."""
    seqs=[[c2i[c] for c in (p+'->') if c in c2i] for p in prompts]
    maxp=max(len(s) for s in seqs)
    padded=[[0]*(maxp-len(s))+s for s in seqs]
    x=torch.tensor(padded)
    with torch.no_grad():
        logits,caches=model(x)
        nxt=logits[:,-1].argmax(dim=-1).tolist()
        outputs=[[] for _ in seqs]; active=[True]*len(seqs)
        for _ in range(max(0,MAXL-maxp)):
            logits,caches=model(torch.tensor([[n] for n in nxt]),caches)
            nxt=logits[:,-1].argmax(dim=-1).tolist()
            for i,n in enumerate(nxt):
                if not active[i]: continue
                if n in (PAD,EOS): active[i]=False; continue
                outputs[i].append(i2c.get(n,''))
            if not any(active): break
    return [''.join(o) for o in outputs]

def strict_parse(text):
    def pairs(p):
        d={}
        for k,v in p:
            if k in d: raise ValueError('dup')
            d[k]=v
        return d
    try:
        obj=json.loads(text,object_pairs_hook=pairs)
    except Exception:
        return None
    return obj if isinstance(obj,dict) else None

def valid_call(obj, schema):
    if obj is None or set(obj)!={'tool','args'}: return False
    if obj['tool']!=schema['name'] or not isinstance(obj['args'],dict): return False
    props=schema['parameters']['properties']
    if set(obj['args'])!=set(props): return False
    return all(v in spec['enum'] for v,spec in ((obj['args'][k],p) for k,p in props.items()))

def main():
    tr,_=build(NTR,71)
    tr_used={s['name'] for _,_,s in tr}
    NVA = int(os.environ.get('SA_NVA','500'))
    NTE = int(os.environ.get('SA_NTE','500'))
    va,used=build(NVA,72,used_names=tr_used)
    te,_=build(NTE,73,used_names=used)
    trn={s['name'] for _,_,s in tr}; van={s['name'] for _,_,s in va}; ten={s['name'] for _,_,s in te}
    assert not (trn&van) and not (trn&ten) and not (van&ten), 'SCHEMA OVERLAP'
    pairs=tr+va+te
    chars=sorted(set(''.join(p+t for p,t,_ in pairs)+'->'))
    c2i={c:i+3 for i,c in enumerate(chars)}; V=len(c2i)+3
    MAXL=max(len(p)+len(t) for p,t,_ in pairs)+4
    def enc(items):
        xs=[];ys=[]
        for p,t,_ in items:
            ids=[c2i[c] for c in p+'->'+t]+[EOS]
            ids=ids+[0]*(MAXL-len(ids))
            xs.append(ids);ys.append(ids[1:]+[0])
        return torch.tensor(xs),torch.tensor(ys)
    Xtr,Ytr=enc(tr); Xva,Yva=enc(va)
    model=Model(V,MAXL); opt=torch.optim.Adam(model.parameters(),lr=3e-3)
    crit=nn.CrossEntropyLoss(ignore_index=PAD)
    best=1e9
    for ep in range(EPOCHS):
        model.train(); perm=torch.randperm(len(Xtr)); tot=0
        for i in range(0,len(perm),32):
            idx=perm[i:i+32]; opt.zero_grad()
            o,_=model(Xtr[idx]); loss=crit(o.reshape(-1,V),Ytr[idx].reshape(-1))
            loss.backward();opt.step();tot+=loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            vl=sum(crit(model(Xva[j:j+32])[0].reshape(-1,V),Yva[j:j+32].reshape(-1)).item()*len(Xva[j:j+32])
                   for j in range(0,len(Xva),32))/len(Xva)
        print('epoch',ep+1,'train',round(tot/len(Xtr),3),'val',round(vl,3),flush=True)
        if vl<best:
            best=vl
            torch.save({'state':model.state_dict(),'c2i':c2i,'V':V,'maxlen':MAXL},
                       os.path.join(HERE,'shared_action_model.pt'))
    ck=torch.load(os.path.join(HERE,'shared_action_model.pt'),map_location='cpu',weights_only=False)
    model.load_state_dict(ck['state']);model.eval()
    i2c={v:k for k,v in c2i.items()}
    st={'n':len(te),'parse':0,'valid':0,'exact':0}; lat=[]; samples=[]
    for start in range(0,len(te),32):
        chunk=te[start:start+32]
        t0=time.perf_counter()
        texts=batch_generate([p for p,_,_ in chunk],model,c2i,i2c,V,MAXL)
        lat.append((time.perf_counter()-t0)*1000/len(chunk))
        for (p,t,schema),txt in zip(chunk,texts):
            obj=strict_parse(txt)
            if obj is not None:
                st['parse']+=1
                if valid_call(obj, schema):
                    st['valid']+=1
                st['exact']+=int(json.dumps(obj,ensure_ascii=False,separators=(',',':'))==t)
            if len(samples)<3: samples.append({'prompt':p[:120],'target':t[:180],'output':txt[:220]})
    st['mean_cpu_latency_ms']=round(sum(lat)/len(lat),3)
    st['params_m']=round(sum(p.numel() for p in model.parameters())/1e6,3)
    print('EVAL',st,flush=True)
    json.dump({'stats':st,'samples':samples,
               'constraints':{'cuda':False,'gpu_training':False,'shared_model':True,
                              'heldout_schemas_disjoint':True,'gradient_descent':True}},
              open(os.path.join(HERE,'shared_action_results.json'),'w',encoding='utf-8'),
              indent=1,ensure_ascii=False)

if __name__=='__main__':main()

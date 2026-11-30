# -*- coding: utf-8 -*-
"""
Small decoder-only Transformer (CPU) for contract generation.
Real gradient-descent training on program-generated environment data.
NO cloud teacher text, NO GPU, NO template glue at inference.

Causal self-attention lets the model copy entity IDs declared earlier in the
prompt/target - the failure mode of the previous char-LSTM.
"""
import json, os, random, sys
import torch, torch.nn as nn
import torch.nn.functional as F

BD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BD)
import ccd_contract as C

torch.set_num_threads(4)
D = 64; HEADS = 4; LAYERS = 2; FF = 128
EPOCHS = int(os.environ.get('CT_EPOCHS', '14'))
NTR = int(os.environ.get('CT_NTR', '4000'))
NVA = int(os.environ.get('CT_NVA', '400'))
NTE = int(os.environ.get('CT_NTE', '400'))
BATCH = 32
PAD, UNK, EOS = 0, 1, 2

NAMES = ['player','coin','enemy','ball','paddle','brick','wall','door','key','ghost',
         'platform','star','bomb','ship','alien','target','portal','switch','crate','hero']
TYPES = ['sprite','rect','text','zone']
RULES = ['touch','collide','collect','move','hit','reach']
INPUTS = ['left','right','up','down','space','click','enter','shift']
RENDER = ['canvas_2d','dom']
ASSERTS = ['removed_after_touch','score_increments','game_over_on_collision',
           'entity_moves','door_opens','target_reached']

def make_item(rng):
    ents = rng.sample(NAMES, rng.randint(1, 4))
    ent_list = [{'id': e, 'type': rng.choice(TYPES)} for e in ents]
    rules = []
    for i in range(rng.randint(1, 3)):
        picks = rng.sample(ents, min(len(ents), rng.randint(1, 3)))
        rules.append({'id':'r%d'%(i+1), 'expr':'%s %s'%(picks[0], rng.choice(RULES)),
                      'entity_ids':picks})
    inp = [{'id':k,'type':'key'} for k in rng.sample(INPUTS, rng.randint(1,3))]
    con = {'schema_version':C.SCHEMA_VERSION,'entities':ent_list,'rules':rules,'inputs':inp,
           'render':{'renderer':rng.choice(RENDER),'entity_ids':rng.sample(ents,1)},
           'acceptance':[{'id':'a1','assert':rng.choice(ASSERTS)}]}
    ok,_ = C.validate(con)
    if not ok: return None
    target = json.dumps(con, ensure_ascii=False, separators=(',',':'))
    prompt = ('生成小游戏规格：实体 ' + '、'.join('%s(%s)'%(e['id'],e['type']) for e in ent_list)
              + '；规则 ' + '；'.join(r['expr'] for r in rules)
              + '；输入 ' + '、'.join(i['id'] for i in inp)
              + '；渲染 ' + con['render']['renderer']
              + '；验收 ' + con['acceptance'][0]['assert'] + '。')
    return prompt, target, con

def build_data(n, seed):
    rng = random.Random(seed); out=[]
    while len(out)<n:
        x=make_item(rng)
        if x: out.append(x)
    return out

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(D,3*D); self.proj=nn.Linear(D,D)
        self.ff=nn.Sequential(nn.Linear(D,FF),nn.GELU(),nn.Linear(FF,D))
        self.n1=nn.LayerNorm(D); self.n2=nn.LayerNorm(D)
    def forward(self,x,cache=None):
        q,k,v=self.qkv(x).chunk(3,dim=-1)
        B,T,_=q.shape
        q=q.view(B,T,HEADS,D//HEADS).transpose(1,2)
        k=k.view(B,T,HEADS,D//HEADS).transpose(1,2)
        v=v.view(B,T,HEADS,D//HEADS).transpose(1,2)
        if cache is not None:
            k=torch.cat([cache[0],k],dim=2); v=torch.cat([cache[1],v],dim=2)
        causal = cache is None
        att=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=causal)
        att=att.transpose(1,2).contiguous().view(B,T,D)
        x=self.n1(x+self.proj(att)); x=self.n2(x+self.ff(x))
        return x,(k,v)

class CharTransformer(nn.Module):
    def __init__(self,V,maxlen):
        super().__init__()
        self.emb=nn.Embedding(V,D); self.pos=nn.Embedding(maxlen,D)
        self.blocks=nn.ModuleList([Block() for _ in range(LAYERS)])
        self.ln=nn.LayerNorm(D); self.head=nn.Linear(D,V)
        self.maxlen=maxlen
    def forward(self,x,caches=None):
        T=x.shape[1]
        pos=torch.arange(T,device=x.device).unsqueeze(0)
        h=self.emb(x)+self.pos(pos)
        new=[]
        for i,b in enumerate(self.blocks):
            h,c=b(h, None if caches is None else caches[i]); new.append(c)
        return self.head(self.ln(h)), new

def main():
    random.seed(7); torch.manual_seed(7)
    tr=build_data(NTR,41); va=build_data(NVA,42); te=build_data(NTE,43)
    pairs=[(p,t) for p,t,_ in tr+va+te]
    chars=sorted(set(''.join(p+t for p,t in pairs)+'->'))
    c2i={c:i+3 for i,c in enumerate(chars)}; V=len(c2i)+3
    MAXL=max(len(p)+3+len(t) for p,t in pairs)
    print('vocab',V,'maxlen',MAXL,'train',len(tr),'val',len(va),'test',len(te),flush=True)
    def enc(items):
        xs=[];ys=[]
        for p,t,_ in items:
            ids=[c2i[c] for c in p+'->'+t]+[EOS]
            ids=ids+[0]*(MAXL-len(ids))
            xs.append(ids);ys.append(ids[1:]+[0])
        return torch.tensor(xs),torch.tensor(ys)
    Xtr,Ytr=enc(tr);Xva,Yva=enc(va)
    model=CharTransformer(V,MAXL)
    opt=torch.optim.Adam(model.parameters(),lr=3e-3)
    crit=nn.CrossEntropyLoss(ignore_index=PAD)
    best=1e9
    for ep in range(EPOCHS):
        model.train(); perm=torch.randperm(len(Xtr)); tot=0.0
        for i in range(0,len(perm),BATCH):
            idx=perm[i:i+BATCH]; opt.zero_grad()
            out,_=model(Xtr[idx])
            loss=crit(out.reshape(-1,V),Ytr[idx].reshape(-1))
            loss.backward();opt.step();tot+=loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            vl=sum(crit(model(Xva[j:j+BATCH])[0].reshape(-1,V),
                        Yva[j:j+BATCH].reshape(-1)).item()*len(Xva[j:j+BATCH])
                   for j in range(0,len(Xva),BATCH))/len(Xva)
        print('epoch',ep+1,'train',round(tot/len(Xtr),3),'val',round(vl,3),flush=True)
        if vl<best:
            best=vl
            torch.save({'state':model.state_dict(),'c2i':c2i,'V':V,'maxlen':MAXL,
                        'd':D,'heads':HEADS,'layers':LAYERS,'ff':FF},
                       os.path.join(BD,'contract_transformer.pt'))
    ck=torch.load(os.path.join(BD,'contract_transformer.pt'),map_location='cpu',weights_only=False)
    model.load_state_dict(ck['state']);model.eval()
    i2c={v:k for k,v in c2i.items()}
    st={'n':len(te),'parse':0,'schema':0,'exact':0}; reasons={}; samples=[]
    with torch.no_grad():
        for j,(p,t,_) in enumerate(te):
            ids=[c2i[c] for c in (p+'->') if c in c2i]
            x=torch.tensor([ids]); caches=None; out=[]
            logits,caches=model(x)
            nxt=int(logits[0,-1].argmax())
            for step in range(MAXL):
                if nxt in (PAD,EOS): break
                out.append(i2c.get(nxt,''))
                x=torch.tensor([[nxt]])
                logits,caches=model(x,caches)
                nxt=int(logits[0,-1].argmax())
            text=''.join(out)
            obj,perr=C.strict_parse(text)
            if perr is None:
                st['parse']+=1
                ok,why=C.validate(obj)
                if ok: st['schema']+=1
                else: reasons[why]=reasons.get(why,0)+1
                st['exact']+=int(json.dumps(obj,ensure_ascii=False,separators=(',',':'))==t)
            else:
                reasons['PARSE_'+perr]=reasons.get('PARSE_'+perr,0)+1
            if len(samples)<2: samples.append({'prompt':p[:80],'output':text[:200]})
    print('EVAL',st,flush=True)
    print('reasons',dict(sorted(reasons.items(),key=lambda x:-x[1])[:5]),flush=True)
    json.dump({'stats':st,'reasons':reasons,'samples':samples,
               'note':'CPU-trained small Transformer on synthetic environment data'},
              open(os.path.join(BD,'contract_transformer_results.json'),'w',encoding='utf-8'),
              indent=1,ensure_ascii=False)

if __name__=='__main__':main()

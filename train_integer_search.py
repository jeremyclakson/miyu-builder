# -*- coding: utf-8 -*-
"""
STAGE 2: integer-weight discrete search on GitHub Actions (CPU-only).

NO backprop, NO gradient descent, NO CUDA, NO GPU training, NO external weights.
Weights are int8 and found by deterministic +/- integer perturbation search
scored by a closed verifier on a SELECTION split. Heldout is evaluated ONCE,
search OFF, with the same inference for baseline and searched weights.

Model outputs FREE TEXT (char-level next-token generation from int8 weights),
NOT a lookup/rule table. Template/rule glue is explicitly not used as the model.
"""
import hashlib, json, os, random, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ccd_contract as C

SEED = 20261202
CTX, VOCAB = 4096, 96
MAXLEN = 420
ROUNDS = int(os.environ.get('IS_ROUNDS', '10'))
K = int(os.environ.get('IS_K', '12'))
NTR = int(os.environ.get('IS_NTR','300'))
NSEL = int(os.environ.get('IS_NSEL','80'))
NTE = int(os.environ.get('IS_NTE','80'))

NAMES = ['player','coin','enemy','ball','paddle','brick','wall','door','key','ghost']
TYPES = ['sprite','rect','text','zone']
RULES = ['touch','collide','collect','move','hit']
INPUTS = ['left','right','up','down','space']
RENDER = ['canvas_2d','dom']
ASSERTS = ['removed_after_touch','score_increments','entity_moves','door_opens']

def make_item(rng):
    ents = rng.sample(NAMES, rng.randint(1,3))
    el = [{'id':e,'type':rng.choice(TYPES)} for e in ents]
    rules = [{'id':'r%d'%(i+1),'expr':'%s %s'%(rng.sample(ents,1)[0], rng.choice(RULES)),
              'entity_ids':[rng.sample(ents,1)[0]]} for i in range(rng.randint(1,2))]
    inp = [{'id':k,'type':'key'} for k in rng.sample(INPUTS, rng.randint(1,2))]
    con = {'schema_version':C.SCHEMA_VERSION,'entities':el,'rules':rules,'inputs':inp,
           'render':{'renderer':rng.choice(RENDER),'entity_ids':[ents[0]]},
           'acceptance':[{'id':'a1','assert':rng.choice(ASSERTS)}]}
    ok,_ = C.validate(con)
    if not ok: return None
    target = json.dumps(con, ensure_ascii=False, separators=(',',':'))
    prompt = ('生成规格：实体 ' + '、'.join('%s(%s)'%(e['id'],e['type']) for e in el)
              + '；规则 ' + '；'.join(r['expr'] for r in rules)
              + '；输入 ' + '、'.join(i['id'] for i in inp)
              + '；渲染 ' + con['render']['renderer']
              + '；验收 ' + con['acceptance'][0]['assert'] + '；JSON：')
    return prompt, target

def build(n, seed, seen=None):
    rng = random.Random(seed); out=[]; used=set() if seen is None else set(seen)
    tries=0
    while len(out)<n and tries < n*400:
        tries+=1
        x=make_item(rng)
        if not x: continue
        p=x[0]
        if p in used: continue
        used.add(p); out.append(x)
    if len(out)<n:
        print('WARN build short:', len(out), 'of', n, 'seed', seed)
    return out

def disjoint(a,b):
    pa={p for p,_ in a}; pb={p for p,_ in b}
    return len(pa&pb)

def chars_of(items):
    return sorted(set(''.join(p+t for p,t in items)))

def enc(text, c2i):
    return [c2i.get(ch,1) for ch in text]

def ctx_id(prev):
    h=0
    for x in prev[-4:]:
        h=(h*131+x)%CTX
    return h

def generate(prompt, W, c2i, i2c, V, seed=0, maxlen=MAXLEN):
    ids = enc(prompt, c2i)
    out = []
    prev = ids[-4:] if len(ids)>=4 else ids
    g = np.random.default_rng(seed)
    for _ in range(maxlen):
        row = W[ctx_id(prev)][2:V]
        top = np.argsort(row)[-5:]
        probs = np.exp((row[top]-row[top].max())/0.7)
        probs = probs/probs.sum()
        nxt = 2 + int(g.choice(top, p=probs))
        if nxt == 0: break
        out.append(i2c.get(nxt,''))
        prev = prev + [nxt]
        text = ''.join(out)
        if text.rstrip().endswith('}') and text.count('{')==text.count('}') and len(out)>20:
            break
    return ''.join(out).split('JSON：')[-1]

def score_text(text, target):
    obj, perr = C.strict_parse(text)
    if perr is not None:
        return 0.0, {'parse':False,'schema':False,'exact':False,'error':'PARSE_'+perr}
    ok, why = C.validate(obj)
    exact = int(json.dumps(obj,ensure_ascii=False,separators=(',',':'))==target)
    s = 0.5 + 0.3*int(ok) + 0.2*exact
    return s, {'parse':True,'schema':ok,'exact':bool(exact),'error':why if not ok else ''}

def evaluate(items, W, c2i, i2c, V):
    st={'n':len(items),'parse':0,'schema':0,'exact':0}; rows=[]
    for idx,(p,t) in enumerate(items):
        txt=generate(p,W,c2i,i2c,V,seed=1000+idx)
        _,d=score_text(txt,t)
        st['parse']+=int(d['parse']); st['schema']+=int(d['schema']); st['exact']+=int(d['exact'])
        rows.append(d)
    return st, rows

def main():
    random.seed(SEED); np.random.seed(SEED)
    tr=build(NTR,61)
    sel=build(NSEL,62,seen={p for p,_ in tr})
    te=build(NTE,63,seen={p for p,_ in tr}|{p for p,_ in sel})
    assert disjoint(tr,sel)==0 and disjoint(tr,te)==0 and disjoint(sel,te)==0, 'SPLIT OVERLAP'
    assert len(sel)>0 and len(te)>0, 'EMPTY_EVAL_SPLIT'
    cs=chars_of(tr+sel+te)
    c2i={ch:i+2 for i,ch in enumerate(cs)}; i2c={v:k for k,v in c2i.items()}
    V=len(c2i)+2
    assert V<=VOCAB, (V,VOCAB)
    # Allowed source (b): LOCAL deterministic weight generator. Bigram counts from
    # train text -> int8 weights. NOT backprop, NOT a rule/lookup output at inference:
    # inference is free-text char generation from these numeric weights.
    counts=np.zeros((CTX,VOCAB),dtype=np.int32)
    for p,t in tr:
        seq=enc(p+'->'+t,c2i)
        for i in range(3,len(seq)):
            counts[ctx_id(seq[i-3:i]), seq[i]]+=1
    base=np.clip(counts,0,127).astype(np.int8)
    rng=random.Random(SEED)

    def sel_score(W):
        st,_=evaluate(sel,W,c2i,i2c,V)
        return (st['parse']*1.0+st['schema']*2.0+st['exact']*4.0)/len(sel)

    b0=sel_score(base)
    W=base.copy(); best=b0; hist=[]
    for rnd in range(ROUNDS):
        improved=False
        for k in range(K):
            cand=W.copy()
            mag=1+rnd//3
            row=rng.randrange(CTX); col=rng.randrange(2,VOCAB)
            cand[row,col]=np.int8(max(-128,min(127,int(cand[row,col])+rng.choice([-mag,mag]))))
            s=sel_score(cand)
            if s>best:
                best=s; W=cand; improved=True
        hist.append({'round':rnd+1,'selection_score':round(best,4)})
        if not improved and rnd>=3: break

    # FINAL: heldout ONCE, search OFF, identical inference for both arms
    tb,rb=evaluate(te,base,c2i,i2c,V)
    tw,rw=evaluate(te,W,c2i,i2c,V)
    out={'experiment':'integer_search_v0','seed':SEED,
         'constraints':{'backprop':False,'gradient_descent':False,'cuda':False,'gpu_training':False,
                        'external_weights':False,'inference_mode':'free_text_char_generation',
                        'search_at_eval':False},
         'splits':{'train':len(tr),'selection':len(sel),'heldout':len(te),
                   'pairwise_overlaps':0},
         'vocab':V,'rounds':len(hist),'history':hist,
         'selection':{'baseline_score':round(b0,4),'final_score':round(best,4)},
         'heldout':{'baseline_model_only':tb,'searchtrained_model_only':tw,
                    'model_delta_exact':tw['exact']-tb['exact'],
                    'model_delta_parse':tw['parse']-tb['parse'],
                    'note':'search OFF for both arms; search contribution NOT included'},
         'weights_sha256':hashlib.sha256(W.tobytes()).hexdigest(),
         'weights':W.tolist()}
    json.dump(out,open(os.path.join(HERE,'integer_search_results.json'),'w',encoding='utf-8'),
              indent=1,ensure_ascii=False)
    np.save(os.path.join(HERE,'integer_search_weights.npy'),W)
    print(json.dumps({k:out[k] for k in ('splits','selection','heldout','weights_sha256')},indent=1))

if __name__=='__main__':main()

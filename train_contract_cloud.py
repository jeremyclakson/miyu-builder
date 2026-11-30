# -*- coding: utf-8 -*-
"""
Train a LOCAL CPU contract generator the way models are trained generally:
synthetic environment data -> supervised next-token objective -> gradient descent.

NO cloud teacher text. Labels come from a programmatic generator that is
validated by ccd_contract.validate (environment contract, not answer text).
Templates here are DATA GENERATION, not inference-time glue: the model must
learn the prompt->JSON mapping and is evaluated on held-out prompts.

Metrics: raw strict-JSON parse rate, schema-valid rate, exact-match rate.
"""
import json, os, random, sys
import torch, torch.nn as nn

BD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BD)
import ccd_contract as C

torch.set_num_threads(4)
random.seed(7); torch.manual_seed(7)

NAMES = ['player', 'coin', 'enemy', 'ball', 'paddle', 'brick', 'wall', 'door', 'key', 'ghost']
TYPES = ['sprite', 'rect', 'text', 'zone']
RULES = ['touch', 'collide', 'collect', 'move']
INPUTS = ['left', 'right', 'up', 'down', 'space', 'click']
RENDER = ['canvas_2d', 'dom']
ASSERTS = ['removed_after_touch', 'score_increments', 'game_over_on_collision',
           'entity_moves', 'door_opens']

def make_item(rng):
    ents = rng.sample(NAMES, rng.randint(1, 3))
    ent_list = [{'id': e, 'type': rng.choice(TYPES)} for e in ents]
    rules = []
    for i in range(rng.randint(1, 2)):
        picks = rng.sample(ents, min(len(ents), rng.randint(1, 2)))
        rules.append({'id': 'r%d' % (i+1), 'expr': '%s %s' % (picks[0], rng.choice(RULES)),
                      'entity_ids': picks})
    inp = [{'id': k, 'type': 'key'} for k in rng.sample(INPUTS, rng.randint(1, 2))]
    contract = {'schema_version': C.SCHEMA_VERSION, 'entities': ent_list, 'rules': rules,
                'inputs': inp,
                'render': {'renderer': rng.choice(RENDER), 'entity_ids': rng.sample(ents, 1)},
                'acceptance': [{'id': 'a1', 'assert': rng.choice(ASSERTS)}]}
    ok, why = C.validate(contract)
    if not ok:
        return None
    target = json.dumps(contract, ensure_ascii=False, separators=(',', ':'))
    problem = ('生成小游戏规格：实体 ' + '、'.join('%s(%s)' % (e['id'], e['type']) for e in ent_list)
               + '；规则 ' + '；'.join(r['expr'] for r in rules)
               + '；输入 ' + '、'.join(i['id'] for i in inp)
               + '；渲染 ' + contract['render']['renderer']
               + '；验收 ' + contract['acceptance'][0]['assert'] + '。')
    return problem, target, contract

def build_data(n, seed):
    rng = random.Random(seed); out = []
    while len(out) < n:
        x = make_item(rng)
        if x: out.append(x)
    return out

class CharLSTM(nn.Module):
    def __init__(self, V, emb=64, hid=160):
        super().__init__()
        self.emb = nn.Embedding(V, emb)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
        self.fc = nn.Linear(hid, V)
    def forward(self, x, st=None):
        e = self.emb(x); o, st = self.lstm(e, st); return self.fc(o), st

def main():
    tr = build_data(1400, 11)
    va = build_data(200, 22)
    te = build_data(200, 33)
    pairs = [(p, t) for p, t, _ in tr + va + te]
    chars = sorted(set(''.join(p + t for p, t in pairs) + '->'))
    PAD, UNK, EOS = 0, 1, 2
    c2i = {c: i+3 for i, c in enumerate(chars)}     # 0=pad 1=unk 2=eos
    V = len(c2i) + 3
    MAXQ = max(len(p) for p, _ in pairs)
    MAXT = max(len(t) for _, t in pairs)
    L = max(len(p) + 3 + len(t) for p, t in pairs)   # prompt + '->' + target + EOS
    print('vocab', V, 'maxlen', L, 'train/val/test', len(tr), len(va), len(te), flush=True)

    def enc(items, shuffle=False):
        xs = []; ys = []
        for p, t, _ in items:
            seq = p + '->' + t
            ids = [c2i[c] for c in seq] + [EOS]          # EOS participates in loss
            ids = ids + [0]*(L-len(ids))
            xs.append(ids); ys.append(ids[1:] + [0])
        return torch.tensor(xs), torch.tensor(ys)

    Xtr, Ytr = enc(tr); Xva, Yva = enc(va)
    model = CharLSTM(V); opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    best = 1e9
    for ep in range(12):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), 32):
            idx = perm[i:i+32]
            opt.zero_grad()
            out, _ = model(Xtr[idx])
            loss = crit(out.reshape(-1, V), Ytr[idx].reshape(-1))
            loss.backward(); opt.step(); tot += loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            vl = sum(crit(model(Xva[j:j+32])[0].reshape(-1, V),
                          Yva[j:j+32].reshape(-1)).item()*len(Xva[j:j+32])
                     for j in range(0, len(Xva), 32))/len(Xva)
        print('epoch', ep+1, 'train', round(tot/len(Xtr), 3), 'val', round(vl, 3), flush=True)
        if vl < best:
            best = vl
            torch.save({'state': model.state_dict(), 'c2i': c2i, 'L': L, 'vocab': V},
                       os.path.join(BD, 'contract_model.pt'))

    # evaluate on held-out prompts with greedy decoding
    ck = torch.load(os.path.join(BD, 'contract_model.pt'), map_location='cpu', weights_only=False)
    model.load_state_dict(ck['state']); model.eval()
    i2c = {v: k for k, v in c2i.items()}
    stats = {'n': len(te), 'raw_json': 0, 'schema_valid': 0, 'exact': 0, 'empty': 0}
    samples = []
    with torch.no_grad():
        for p, t, con in te:
            prompt = p + '->'
            ids = [c2i[c] for c in prompt if c in c2i]
            x = torch.tensor([ids]); st = None; out = []
            for _ in range(MAXT + 8):
                o, st = model(x, st)
                nxt = int(o[0, -1].argmax())
                if nxt in (PAD, EOS): break
                ch = i2c.get(nxt, '')
                out.append(ch)
                x = torch.tensor([[nxt]])
            text = ''.join(out).split('->')[-1]
            if not text.strip(): stats['empty'] += 1
            obj, perr = C.strict_parse(text)
            if perr is None:
                stats['raw_json'] += 1
                ok, _ = C.validate(obj)
                stats['schema_valid'] += int(ok)
                stats['exact'] += int(json.dumps(obj, ensure_ascii=False, separators=(',', ':')) == t)
            if len(samples) < 3:
                samples.append({'prompt': p[:90], 'target': t[:120], 'output': text[:160]})
    for k in stats:
        if k != 'n': print(k, stats[k], '/', stats['n'])
    json.dump({'stats': stats, 'samples': samples,
               'note': 'trained on synthetic environment data, no cloud teacher text'},
              open(os.path.join(BD, 'contract_model_results.json'), 'w', encoding='utf-8'),
              indent=1, ensure_ascii=False)

if __name__ == '__main__': main()

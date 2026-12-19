# -*- coding: utf-8 -*-
"""Eval fast_train checkpoint: fact QA (bare/rag) + generation sanity."""
import json, os, re, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsmodel import BlockMoE

FACTS = [
    ("What is the chemical symbol for tungsten?", ["W"], True),
    ("In what year was Wikipedia first launched?", ["2001"], False),
    ("What is the chemical symbol for gold?", ["Au"], True),
    ("What is the atomic number of gold?", ["79"], False),
    ("Which programming language was created by Guido van Rossum?", ["Python"], False),
    ("What is the capital city of Australia?", ["Canberra"], False),
    ("What does HTTP status code 418 mean?", ["teapot"], False),
    ("What is the largest planet in our solar system by mass?", ["Jupiter"], False),
    ("What year did the first iPhone go on sale?", ["2007"], False),
    ("What is the chemical symbol for silver?", ["Ag"], True),
]

def ok(out, answers, word):
    o = out.lower()
    return any((re.search(r"\b%s\b"%re.escape(a.lower()), o) if word else a.lower() in o) for a in answers)

@torch.no_grad()
def answer(model, prompt, max_new=40):
    maxlen = model.pos.num_embeddings
    raw = [b+1 for b in prompt.encode("utf-8")]
    ids = raw[:maxlen//2]
    for _ in range(max_new):
        x = torch.tensor([ids[-maxlen:]], device=next(model.parameters()).device)
        lg = model(x)
        nxt = int(lg[0,-1].argmax())
        if nxt==0 or len(ids)>=maxlen: break
        ids.append(nxt)
    tail = ids[len(raw[:maxlen//2]):]
    return bytes(max(0,b-1) for b in tail).decode("utf-8","replace")

def main():
    ck = torch.load(sys.argv[1] if len(sys.argv)>1 else "/tmp/fast_ckpt.pt", map_location="cpu")
    sd = ck["model"]
    d = sd["blocks.0.net.0.weight"].shape[1]; ff = sd["blocks.0.net.0.weight"].shape[0]
    nb = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    ml = sd["pos.weight"].shape[0]
    m = BlockMoE(257, d=d, ff=ff, n_blocks=nb, top_k=1, maxlen=ml)
    m.load_state_dict(sd); m.eval()
    if len(sys.argv) > 2 and sys.argv[2] == "cpu":
        m = m.to(torch.device("cpu"))
    else:
        import torch_br
        m = m.to(torch.device("privateuseone"))
    rows=[]
    for q,ans,word in FACTS:
        out = answer(m, "Q: %s\nA:" % q)
        hit = ok(out, ans, word)
        rows.append({"q":q[:50],"out":out[:80],"ok":hit})
        print("[%s] %s | %r" % ("OK" if hit else "no", q[:45], out[:50]), flush=True)
    acc = sum(r["ok"] for r in rows)/len(rows)
    print("FACT ACC %.3f (%d/%d)" % (acc, sum(r["ok"] for r in rows), len(rows)), flush=True)
    json.dump({"acc":acc,"rows":rows}, open(os.path.join(HERE,"fast_eval.json"),"w",encoding="utf-8"), ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Light eval of trained QA model: no rank_bm25/retrieval dependency.
Only needs the 18 facts + answer check + the trained checkpoint.
"""
import json
import os
import re
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsmodel import BlockMoE

FACTS = [
    ("What is the chemical symbol for the element tungsten?", ["W"], True),
    ("How many bones are in the body of a newborn human baby (approximately)?", ["270", "300"], False),
    ("In what year was Wikipedia first launched?", ["2001"], False),
    ("How many layers are in the GPT-3 neural network architecture?", ["96"], False),
    ("What is the chemical symbol for the element gold?", ["Au"], True),
    ("How many confirmed exoplanets were there as of early 2025?", ["5000", "5500", "5700"], False),
    ("What is the name of the author of the paper 'Attention Is All You Need' (first author)?", ["Vaswani"], False),
    ("What is the atomic number of gold?", ["79"], False),
    ("Which programming language was created by Guido van Rossum?", ["Python"], False),
    ("What is the capital city of Australia?", ["Canberra"], False),
    ("In the IPv4 protocol, how many bits are in an IP address?", ["32"], False),
    ("What does the HTTP status code 418 mean (one word)?", ["teapot"], False),
    ("How many bits are in a standard IPv6 address?", ["128"], False),
    ("What is the largest planet in our solar system by mass?", ["Jupiter"], False),
    ("What year did the first iPhone go on sale?", ["2007"], False),
    ("What is the chemical symbol for the element silver?", ["Ag"], True),
    ("How many chromosomes does a typical human cell have (pairs)?", ["23"], False),
    ("What is the most-spoken native language in the world?", ["Chinese", "Mandarin"], False),
]


def answered_ok(out, answers, word):
    o = out.lower()
    for a in answers:
        if word and re.search(r"\b%s\b" % re.escape(a.lower()), o):
            return True
        if not word and a.lower() in o:
            return True
    return False


@torch.no_grad()
def answer(model, prompt, max_new=40):
    maxlen = model.pos.num_embeddings
    raw = [b + 1 for b in prompt.encode("utf-8")]
    ids = raw[:maxlen // 2]
    for _ in range(max_new):
        x = torch.tensor([ids[-maxlen:]], device=next(model.parameters()).device)
        logits = model(x)
        nxt = int(logits[0, -1].argmax())
        if nxt == 0 or len(ids) >= maxlen:
            break
        ids.append(nxt)
    tail = ids[len(raw[:maxlen // 2]):]
    return bytes(max(0, b - 1) for b in tail).decode("utf-8", "replace")


def main():
    ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else "/tmp/qa_ckpt.pt", map_location="cpu")
    sd = ck["model"]
    d = sd["blocks.0.net.0.weight"].shape[1]
    ff = sd["blocks.0.net.0.weight"].shape[0]
    nb = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    maxlen = sd["pos.weight"].shape[0]
    model = BlockMoE(257, d=d, ff=ff, n_blocks=nb, top_k=1, maxlen=maxlen)
    model.load_state_dict(sd)
    import torch_br  # noqa: F401
    dev = torch.device("privateuseone")
    model = model.to(dev); model.eval()
    ctx_path = "/tmp/code/kern/blockmoe/qa_contexts.json"
    contexts = json.load(open(ctx_path, encoding="utf-8")) if os.path.exists(ctx_path) else {}
    rows = []
    for q, ans, word in FACTS:
        bare = answer(model, "Q: %s\nA:" % q)
        bok = answered_ok(bare, ans, word)
        ctx = contexts.get(q, "")
        rag = answer(model, "Context: %s\nQ: %s\nA:" % (ctx, q)) if ctx else ""
        rok = answered_ok(rag, ans, word) if rag else False
        rows.append({"q": q, "bare": bare[:120], "bare_ok": bok,
                     "rag": rag[:120], "rag_ok": rok, "n_ctx": len(ctx)})
        print("[bare %s / rag %s] %s | b=%r r=%r" %
              ("OK" if bok else "no", "OK" if rok else "no", q[:40],
               bare[:35], rag[:35]), flush=True)
    bacc = sum(r["bare_ok"] for r in rows) / len(rows)
    racc = sum(r["rag_ok"] for r in rows) / len(rows)
    print("BARE ACC %.3f  RAG ACC %.3f (%d/%d)" %
          (bacc, racc, sum(r["rag_ok"] for r in rows), len(rows)), flush=True)
    outp = "/tmp/qa_eval.json"
    json.dump({"bare_acc": bacc, "rag_acc": racc, "rows": rows},
              open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", outp)


if __name__ == "__main__":
    main()

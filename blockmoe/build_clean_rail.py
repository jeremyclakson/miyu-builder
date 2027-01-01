# -*- coding: utf-8 -*-
"""Build a STRICT-English token rail with one EOS per retained document.

Sources are interleaved round-robin, deduped by content prefix, filtered by:
  len>=180, letters>=100, ascii_letters/letters>=0.97,
  >=4 English stopwords and >=4 stopwords per 1000 chars, letters/len>=0.55
Tokenizer runs in a process pool; output is uint16 tokens.bin-compatible.
"""
import argparse
import array
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, "/tmp/code/kern")
from tok_util import special_id  # noqa: E402

TOK = "/tmp/code/kern/kern_tok.json"
STOP = (" the ", " of ", " and ", " in ", " to ", " is ", " that ", " for ",
        " with ", " was ", " are ", " as ", " on ", " by ", " this ", " be ")

_T = None


def english(t):
    if len(t) < 180:
        return False
    letters = sum(c.isalpha() for c in t)
    if letters < 100:
        return False
    ascii_l = sum(("a" <= c <= "z") or ("A" <= c <= "Z") for c in t)
    if ascii_l / letters < 0.97:
        return False
    if letters / len(t) < 0.55:
        return False
    low = t.lower()
    st = sum(low.count(w) for w in STOP)
    if st < 4 or st * 1000.0 / len(t) < 4.0:
        return False
    return True


def init_worker(p):
    global _T
    import warnings
    warnings.filterwarnings("ignore")
    _T = Tokenizer.from_file(p)


def enc_docs(texts):
    out = array.array("I")
    t = _T
    for x in texts:
        ids = t.encode(x).ids
        if len(ids) > 10:
            out.extend(ids)
            out.append(EOS)
    return out


EOS = special_id(TOK, "[EOS]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/code/kern/tokens_clean.bin")
    ap.add_argument("--cap-tokens", type=int, default=550_000_000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--batch-per-file", type=int, default=1200)
    a = ap.parse_args()

    sources = [
        ("clean_text.jsonl", "/tmp/code/kern/clean_text.jsonl"),
        ("clean_text_v2.jsonl", "/tmp/code/kern/clean_text_v2.jsonl"),
        ("clean_dense.jsonl", "/tmp/code/kern/clean_dense.jsonl"),
        ("clean_lang_v2.jsonl", "/tmp/code/kern/clean_lang_v2.jsonl"),
        ("clean_dense2.jsonl", "/tmp/code/kern/clean_dense2.jsonl"),
        ("bulk_cc_4.jsonl", "/tmp/output/bulk_cc_4.jsonl"),
    ]
    live = []
    for name, p in sources:
        if os.path.exists(p):
            live.append([name, p, open(p, encoding="utf-8", errors="replace")])
    print("sources:", [x[0] for x in live], flush=True)

    seen = set()
    stats = {name: {"read": 0, "pass": 0, "chars": 0} for name, _p, _f in live}
    total_tok = 0
    total_docs = 0
    last_report = 0
    t0 = time.time()
    ctx = cf.ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker,
                                 initargs=(TOK,)) if a.workers > 1 else None
    if ctx is None:
        init_worker(TOK)

    with open(a.out, "wb") as out:
        while live and total_tok < a.cap_tokens:
            texts, tsrc = [], []
            for rec in list(live):
                name, p, f = rec
                got = 0
                for _ in range(a.batch_per_file):
                    l = f.readline()
                    if not l:
                        f.close()
                        live.remove(rec)
                        break
                    got += 1
                    stats[name]["read"] += 1
                    try:
                        t = json.loads(l).get("text", "")
                    except Exception:
                        continue
                    if not english(t):
                        continue
                    h = hashlib.md5(t[:300].encode("utf-8", "replace")).digest()
                    if h in seen:
                        continue
                    seen.add(h)
                    stats[name]["pass"] += 1
                    stats[name]["chars"] += len(t)
                    texts.append(t)
                    tsrc.append(name)
            if not texts:
                continue
            chunks = [texts[i:i + 240] for i in range(0, len(texts), 240)]
            if ctx is not None:
                res = list(ctx.map(enc_docs, chunks))
            else:
                res = [enc_docs(c) for c in chunks]
            for r in res:
                arr = np.asarray(r, dtype=np.uint16)
                out.write(arr.tobytes())
                total_tok += len(arr)
            total_docs = sum(v["pass"] for v in stats.values())
            if total_tok - last_report >= 20_000_000:
                last_report = total_tok
                print("progress tokens %dM docs %d elapsed %.0fs (%.0f tok/s)" %
                      (total_tok // 1_000_000, total_docs, time.time() - t0,
                       total_tok / max(1e-6, time.time() - t0)), flush=True)
    if ctx is not None:
        ctx.shutdown()
    for _n, _p, f in live:
        f.close()
    print("CLEAN RAIL DONE tokens", total_tok, "docs", total_docs,
          "elapsed %.0fs" % (time.time() - t0), flush=True)
    for k, v in stats.items():
        print(" ", k, v, flush=True)
    with open("/tmp/output/clean_rail_stats.json", "w", encoding="utf-8") as f:
        json.dump({"tokens": total_tok, "docs": total_docs, "stats": stats}, f,
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

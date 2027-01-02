# -*- coding: utf-8 -*-
"""Kern pretraining on the self-owned data release (GitHub Actions CPU, chained).

Reads cleaned text shards directly from the rolling Release `kern-data-latest`,
tokenizes with our own BPE (`kern_tok.json`), and trains our own dense causal
Transformer (same architecture as the prior 13.9M baseline so the old
checkpoint can be used as a seed).  No external model weights, no API, no
distillation.

Key properties:
- true next-token LM on every token (no prompt mask)
- fixed heldout shard per source (last shard) is physically excluded from
  training and used only for heldout CE / perplexity
- per-source data cursors + optimizer state saved in checkpoints released to
  `kern-pretrain-latest`; a new Actions job resumes from the newest step
- source mixture fixed by token targets (fineweb/openwebtext/wiki/math/code/
  books/pubmed/qa)
- on-demand shard download from the Release asset API
- self-chaining driven by the workflow (see .github/workflows/pretrain.yml)
"""
import argparse
import gzip
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tok_util import vocab_size, special_id  # noqa: E402

# Oct-2026/Jan-2027 data release v1 (1.97B tokens total).  The last shard of
# each multi-shard source is held out and never trained on.
HOLDOUT_LAST = {
    "fineweb_edu": "fineweb_edu-00026.jsonl.gz",
    "openwebtext": "openwebtext-00012.jsonl.gz",
    "wikipedia": "wikipedia-00016.jsonl.gz",
    "finemath": "finemath-00009.jsonl.gz",
    "code": "code-00016.jsonl.gz",
    "books": "books-00008.jsonl.gz",
    "pubmed": "pubmed-00016.jsonl.gz",
}
SOURCES = ["fineweb_edu", "openwebtext", "wikipedia", "finemath",
           "code", "books", "pubmed", "qa"]
MIXTURE = {
    "fineweb_edu": 0.25,
    "openwebtext": 0.12,
    "wikipedia": 0.15,
    "finemath": 0.08,
    "code": 0.15,
    "books": 0.08,
    "pubmed": 0.14,
    "qa": 0.03,
}

FACTS = [
    ("What is the chemical symbol for the element tungsten?", ["W"]),
    ("In what year was Wikipedia first launched?", ["2001"]),
    ("What is the chemical symbol for the element gold?", ["Au"]),
    ("What is the atomic number of gold?", ["79"]),
    ("Which programming language was created by Guido van Rossum?", ["Python"]),
    ("What is the capital city of Australia?", ["Canberra"]),
    ("In the IPv4 protocol, how many bits are in an IP address?", ["32"]),
    ("What does the HTTP status code 418 mean (one word)?", ["teapot"]),
    ("What is the largest planet in our solar system by mass?", ["Jupiter"]),
    ("What year did the first iPhone go on sale?", ["2007"]),
    ("What is the chemical symbol for the element silver?", ["Ag"]),
    ("How many chromosomes does a typical human cell have (pairs)?", ["23"]),
]
PROMPTS = [
    "The capital of Australia is",
    "Water boils at",
    "Python is a programming language that",
    "Question: What is the capital of Australia?\nAnswer:",
]


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S", time.gmtime()), msg), flush=True)


# ---------------------------------------------------------------- model ----
class Block(nn.Module):
    """Same parameter layout as dense_train.DenseLM (checkpoint compatible)."""

    def __init__(self, d, h, ff, seq):
        super().__init__()
        self.h, self.e = h, d // h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.w1, self.w2 = nn.Linear(d, ff), nn.Linear(ff, d)
        # kept for state_dict compatibility with the prior checkpoint
        self.register_buffer("bias", torch.triu(torch.full((seq, seq), -1e4), 1))

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, -1)
        q = q.view(B, T, self.h, self.e).transpose(1, 2)
        k = k.view(B, T, self.h, self.e).transpose(1, 2)
        v = v.view(B, T, self.h, self.e).transpose(1, 2)
        if T > 1:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            o = v
        o = o.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(o)
        x = x + self.w2(F.gelu(self.w1(self.ln2(x))))
        return x


class DenseLM(nn.Module):
    def __init__(self, vocab, d=384, layers=6, heads=6, ff=1536, seq=192):
        super().__init__()
        self.seq = seq
        self.vocab = vocab
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList([Block(d, heads, ff, seq) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight  # tie

    def forward(self, x):
        T = x.shape[1]
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))[None]
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln(h))


# ---------------------------------------------------------------- release ---
class ReleaseIndex:
    """Data release assets; lazily downloads each shard only when first read."""

    def __init__(self, repo, tag, token, data_dir=None, local_dir=None):
        self.repo, self.tag, self.token = repo, tag, token
        self.data_dir = data_dir or os.path.join(HERE, "data")
        self.local_dir = local_dir
        os.makedirs(self.data_dir, exist_ok=True)
        self.by_name = {}
        self.session = None
        if not local_dir:
            if not requests:
                raise RuntimeError("requests not installed")
            self.session = requests.Session()
            h = {"Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28"}
            if token:
                h["Authorization"] = "Bearer " + token
            self.session.headers.update(h)
            self._load_release()

    def _load_release(self):
        api = "https://api.github.com/repos/%s" % self.repo
        rel = self.session.get(api + "/releases/tags/" + self.tag, timeout=60)
        rel.raise_for_status()
        page = 1
        while True:
            r = self.session.get("%s/releases/%s/assets?per_page=100&page=%d" % (
                api, rel.json()["id"], page), timeout=60)
            r.raise_for_status()
            arr = r.json()
            for a in arr:
                self.by_name[a["name"]] = a
            if len(arr) < 100:
                break
            page += 1

    def list_shards(self):
        if self.local_dir:
            names = sorted(os.listdir(self.local_dir))
            return [n for n in names if n.endswith(".jsonl.gz")]
        return [n for n in self.by_name if n.endswith(".jsonl.gz")]

    def shards_for(self, src):
        pref = src + "-"
        return sorted(n for n in self.list_shards() if n.startswith(pref))

    def get_path(self, name):
        if self.local_dir:
            return os.path.join(self.local_dir, name)
        a = self.by_name.get(name)
        if not a:
            raise RuntimeError("unknown data asset: " + name)
        path = os.path.join(self.data_dir, name)
        if os.path.exists(path) and os.path.getsize(path) == a.get("size"):
            return path
        tmp = path + ".part"
        log("download data shard %s (%.1f MB)" % (name, a.get("size", 0) / 1e6))
        url = "https://api.github.com/repos/%s/releases/assets/%s" % (
            self.repo, a["id"])
        h = {"Accept": "application/octet-stream"}
        if self.token:
            h["Authorization"] = "Bearer " + self.token
        with requests.get(url, headers=h, stream=True, timeout=300, allow_redirects=True) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp, path)
        return path


class ReleaseStore:
    """Small helper to restore/upload checkpoints in a rolling Release tag."""

    def __init__(self, repo, tag, token):
        if not requests:
            raise RuntimeError("requests not installed")
        self.repo, self.tag, self.token = repo, tag, token
        self.session = requests.Session()
        h = {"Accept": "application/vnd.github+json",
             "X-GitHub-Api-Version": "2022-11-28"}
        if token:
            h["Authorization"] = "Bearer " + token
        self.session.headers.update(h)
        self.api = "https://api.github.com/repos/" + repo
        self.rel_id = None

    def ensure(self):
        if self.rel_id:
            return self.rel_id
        r = self.session.get(self.api + "/releases/tags/" + self.tag, timeout=60)
        if r.status_code == 404:
            r = self.session.post(self.api + "/releases", json={
                "tag_name": self.tag,
                "name": "Kern pretrain checkpoints (rolling)",
                "body": "Self-owned dense LM pretraining on the kern-data-latest release.",
            }, timeout=60)
        r.raise_for_status()
        self.rel_id = r.json()["id"]
        return self.rel_id

    def assets(self):
        rid = self.ensure()
        out = []
        page = 1
        while True:
            r = self.session.get("%s/releases/%s/assets?per_page=100&page=%d" % (
                self.api, rid, page), timeout=60)
            r.raise_for_status()
            arr = r.json()
            out.extend(arr)
            if len(arr) < 100:
                break
            page += 1
        return out

    def download_by_name(self, name, dest):
        for a in self.assets():
            if a["name"] == name:
                log("download asset %s (%.1f MB)" % (name, a.get("size", 0) / 1e6))
                r = self.session.get(
                    "%s/releases/assets/%s" % (self.api, a["id"]),
                    headers={"Accept": "application/octet-stream"},
                    stream=True, timeout=600, allow_redirects=True)
                r.raise_for_status()
                tmp = dest + ".part"
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            f.write(chunk)
                os.replace(tmp, dest)
                return True
        return False

    def delete_assets(self, ids):
        for aid in ids:
            try:
                self.session.delete("%s/releases/assets/%s" % (self.api, aid),
                                    timeout=60)
            except Exception as e:
                log("delete asset %s failed: %s" % (aid, e))

    def upload(self, path, name, replace=True):
        rid = self.ensure()
        if replace:
            same = [a["id"] for a in self.assets() if a["name"] == name]
            if same:
                self.delete_assets(same)
        url = "https://uploads.github.com/repos/%s/releases/%d/assets?name=%s" % (
            self.repo, rid, requests.utils.quote(name))
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            r = requests.post(
                url,
                headers={"Authorization": "Bearer " + self.token,
                         "Accept": "application/vnd.github+json",
                         "Content-Type": "application/octet-stream"},
                data=f, timeout=600)
        if r.status_code not in (200, 201):
            raise RuntimeError("upload %s failed: %s %s" % (
                name, r.status_code, r.text[:300]))
        log("uploaded %s (%.1f MB)" % (name, size / 1e6))
        return r.json()


# ---------------------------------------------------------------- stream ----
class SourceStream:
    """Deterministic per-source document -> packed token-window stream.

    Documents are read sequentially from that source's training shards,
    concatenated with EOS (and a newline separator token is not needed: EOS is
    the document boundary), cut into (seq+1)-token windows, and locally
    shuffled.  The cursor records (shard index, lines consumed) so a resumed
    job does not retrain the same documents.
    """

    def __init__(self, src, shard_names, index, tok, eos, seq, seed=0,
                 cursor=None, pool_target=128):
        self.src = src
        self.shards = list(shard_names)
        self.index = index
        self.tok = tok
        self.eos = int(eos)
        self.seq = seq
        self.win = seq + 1
        self.rng = random.Random(seed)
        self.pool_target = pool_target
        self.cur_shard = int(cursor[0]) if cursor else 0
        self.cur_line = int(cursor[1]) if cursor else 0
        self.pending_skip = self.cur_line
        self.fh = None
        self.pool = []
        self.pending = np.zeros(0, dtype=np.int32)
        self.exhausted = False
        self.cursor_dirty = False
        self.checked = 0

    def cursor(self):
        return [self.cur_shard, self.cur_line]

    def _open_current(self):
        if self.fh is not None:
            return True
        if self.cur_shard >= len(self.shards):
            self.exhausted = True
            return False
        name = self.shards[self.cur_shard]
        path = self.index.get_path(name)
        self.fh = gzip.open(path, "rt", encoding="utf-8", errors="replace")
        skip = self.pending_skip
        self.cur_line = 0
        if skip:
            for _ in range(skip):
                line = self.fh.readline()
                if not line:
                    break
                self.cur_line += 1
            self.pending_skip = 0
        log("stream %s shard %d/%d %s (resume_line=%d)" % (
            self.src, self.cur_shard + 1, len(self.shards), name, self.cur_line))
        return True

    def _next_shard(self):
        if self.fh is not None:
            self.fh.close()
            self.fh = None
        self.cur_shard += 1
        self.cur_line = 0
        self.pending_skip = 0
        if self.cur_shard >= len(self.shards):
            self.exhausted = True
            return False
        return True

    def _read_docs(self, n=8):
        texts = []
        while len(texts) < n:
            if self.fh is None:
                if not self._open_current():
                    break
            line = self.fh.readline()
            if not line:
                self._next_shard()
                continue
            self.cur_line += 1
            try:
                rec = json.loads(line)
            except Exception:
                continue
            text = rec.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text)
        if not texts:
            return False
        encs = self.tok.encode_batch(texts)
        chunks = []
        eos_arr = np.array([self.eos], dtype=np.int32)
        for e in encs:
            ids = np.asarray(e.ids, dtype=np.int32)
            if ids.size:
                chunks.append(ids)
            chunks.append(eos_arr)
        if not chunks:
            return True
        add = np.concatenate(chunks)
        self.pending = np.concatenate([self.pending, add]) if self.pending.size else add
        nwin = self.pending.size // self.win
        if nwin:
            used = nwin * self.win
            full = self.pending[:used].reshape(nwin, self.win)
            self.pool.extend([row.copy() for row in full])
            self.pending = self.pending[used:].copy()
        return True

    def _fill_pool(self):
        while len(self.pool) < self.pool_target and not self.exhausted:
            if not self._read_docs(8):
                break
        # keep self.fh open across refills: closing it and reopening would
        # restart the shard from line 0 and silently repeat documents
        if self.pool:
            self.rng.shuffle(self.pool)

    def next_window(self):
        if not self.pool and not self.exhausted:
            self._fill_pool()
        if not self.pool:
            return None
        self.checked += 1
        return self.pool.pop()


# ---------------------------------------------------------------- data set --
class DataMix:
    def __init__(self, index, tok, eos, seq, mixture, cursors=None, seed=0,
                 source_tokens=None):
        self.streams = {}
        self.weights = {}
        self.missing = []
        for i, src in enumerate(SOURCES):
            w = float(mixture.get(src, 0.0))
            if w <= 0:
                continue
            shards = index.shards_for(src)
            hold = HOLDOUT_LAST.get(src)
            train_shards = [s for s in shards if s != hold]
            if not train_shards:
                self.missing.append(src)
                continue
            cur = (cursors or {}).get(src)
            st = SourceStream(src, train_shards, index, tok, eos, seq,
                              seed=seed + 1009 * (i + 1), cursor=cur)
            self.streams[src] = st
            self.weights[src] = w
        self.rng = random.Random(seed + 7919)
        self.source_tokens = source_tokens if source_tokens is not None else {}

    def active_names(self):
        return list(self.weights.keys())

    def make_batch(self, batch, seq):
        arr = np.empty((batch, seq + 1), dtype=np.int64)
        used = {}
        for row in range(batch):
            while True:
                names = list(self.weights.keys())
                if not names:
                    return None, None, used
                probs = [self.weights[n] for n in names]
                src = self.rng.choices(names, weights=probs, k=1)[0]
                win = self.streams[src].next_window()
                if win is None:
                    log("source %s training stream exhausted; removed from mixture" % src)
                    self.weights.pop(src, None)
                    continue
                arr[row] = win
                used[src] = used.get(src, 0) + 1
                break
        for src, n in used.items():
            self.source_tokens[src] = self.source_tokens.get(src, 0) + n * seq
        x = torch.from_numpy(arr[:, :-1].copy())
        y = torch.from_numpy(arr[:, 1:].copy())
        return x, y, used

    def cursors(self):
        return {src: st.cursor() for src, st in self.streams.items()}


def build_holdout(index, tok, eos, seq, windows_per_source=32):
    out = {}
    for i, src in enumerate(SOURCES):
        hold = HOLDOUT_LAST.get(src)
        if not hold:
            continue
        if hold not in index.list_shards():
            continue
        st = SourceStream(src, [hold], index, tok, eos, seq,
                          seed=1234 + i, pool_target=windows_per_source + 8)
        wins = []
        while len(wins) < windows_per_source:
            w = st.next_window()
            if w is None:
                break
            wins.append(w)
        if wins:
            out[src] = np.stack(wins, axis=0)
    return out


# ---------------------------------------------------------------- evaluate --
def eval_windows(model, eval_set, vocab):
    model.eval()
    total, cnt = 0.0, 0
    per = {}
    with torch.no_grad():
        for src, arr in eval_set.items():
            xs = torch.from_numpy(arr[:, :-1].copy()).long()
            ys = torch.from_numpy(arr[:, 1:].copy()).long()
            c_src, n_src = 0.0, 0
            for i in range(0, xs.shape[0], 16):
                xb = xs[i:i + 16]
                yb = ys[i:i + 16]
                lg = model(xb)
                c_src += float(F.cross_entropy(
                    lg.reshape(-1, vocab), yb.reshape(-1), reduction="sum"))
                n_src += yb.numel()
            if n_src:
                per[src] = c_src / n_src
                total += c_src
                cnt += n_src
    model.train()
    ce = total / max(1, cnt)
    return ce, math.exp(min(ce, 20.0)), per


@torch.no_grad()
def fact_score(model, tok, eos, seq):
    model.eval()
    ok = 0
    allans = [x[1][0] for x in FACTS]
    for i, (q, ans) in enumerate(FACTS):
        cands = [ans[0]] + [allans[(i + j + 1) % len(allans)] for j in range(3)]
        nlls = []
        for c in cands:
            try:
                qids = tok.encode("Question: " + q + "\nAnswer:").ids[-128:]
                aids = tok.encode(" " + c).ids[:40] + [int(eos)]
                ids = (qids + aids)[:seq]
                lg = model(torch.tensor([ids], dtype=torch.long))[0]
                lo = max(0, len(qids) - 1)
                hi = min(len(ids) - 1, lo + len(aids) - 1)
                if hi <= lo:
                    nlls.append(1e9)
                    continue
                tgt = torch.tensor(ids[lo + 1:hi + 1], dtype=torch.long)
                nlls.append(float(F.cross_entropy(lg[lo:hi], tgt, reduction="sum")))
            except Exception:
                nlls.append(1e9)
        ok += int(min(range(4), key=lambda k: nlls[k]) == 0)
    model.train()
    return ok


@torch.no_grad()
def gen_sample(model, tok, eos, prompt, max_new=40, rep=1.15):
    model.eval()
    ids = tok.encode(prompt).ids
    base = len(ids)
    for _ in range(max_new):
        ctx = ids[-model.seq:]
        lg = model(torch.tensor([ctx], dtype=torch.long))[0, -1].clone()
        if rep > 1 and ids:
            seen = sorted(set(ids[-64:]))
            if seen:
                ix = torch.tensor(seen, dtype=torch.long)
                lg[ix] = lg[ix] / rep
        nx = int(lg.argmax())
        if nx == eos:
            break
        ids.append(nx)
    model.train()
    return tok.decode(ids[base:]).replace("\n", " ")[:200]


# ---------------------------------------------------------------- checkpoint -
def state_compatible(model, sd):
    msd = model.state_dict()
    if not isinstance(sd, dict):
        return False
    for k, v in msd.items():
        if k not in sd or tuple(sd[k].shape) != tuple(v.shape):
            return False
    return True


def load_checkpoint(path, model, opt):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        log("checkpoint load failed %s: %s" % (path, e))
        return None
    sd = ck.get("model") or ck.get("state_dict")
    if not state_compatible(model, sd):
        log("checkpoint %s architecture mismatch; ignored" % path)
        return None
    model.load_state_dict({k: sd[k] for k in model.state_dict()}, strict=True)
    model.head.weight = model.emb.weight
    info = {"step": int(ck.get("step", 0)),
            "tokens_seen": int(ck.get("tokens_seen", 0)),
            "source_tokens": dict(ck.get("source_tokens") or {}),
            "cursors": dict(ck.get("cursors") or {}),
            "has_optimizer": False,
            "seed_step": ck.get("seed_step"),
            "ckpt_step": ck.get("step")}
    if ck.get("optimizer") and ck.get("cfg") and int(ck.get("tokens_seen", 0)) > 0:
        try:
            opt.load_state_dict(ck["optimizer"])
            info["has_optimizer"] = True
        except Exception as e:
            log("optimizer state load failed: %s" % e)
    if int(ck.get("tokens_seen", 0)) == 0:
        # old baseline checkpoint: weights are a seed; optimizer starts clean
        info["step"] = 0
        info["seed_step"] = int(ck.get("step", 0))
    return info


def save_ckpt(path, model, opt, step, tokens_seen, cfg, data_mix,
              source_tokens, seed_step):
    ck = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": opt.state_dict(),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "cfg": cfg,
        "cursors": data_mix.cursors() if data_mix else {},
        "source_tokens": dict(source_tokens),
        "seed_step": seed_step,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)
    return os.path.getsize(path)


# ---------------------------------------------------------------- train -----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-release", default="kern-data-latest")
    ap.add_argument("--data-tag", default=os.environ.get("KERN_DATA_TAG", "kern-data-latest"))
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--local-data", default="", help="local shard dir (offline test)")
    ap.add_argument("--tok", default=os.path.join(HERE, "kern_tok.json"))
    ap.add_argument("--release", default="kern-pretrain-latest")
    ap.add_argument("--seed-release", default="kern-dense-latest")
    ap.add_argument("--seed-asset", default="dense_ckpt.pt")
    ap.add_argument("--ckpt-local", default="", help="offline test checkpoint path")
    ap.add_argument("--no-release", action="store_true")
    ap.add_argument("--result-file", default="")
    ap.add_argument("--max-seconds", type=float, default=19800)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--total-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ff", type=int, default=1536)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--sample-every", type=int, default=1000)
    ap.add_argument("--save-every-seconds", type=float, default=1800)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0,
                    help="0 = auto (2 on AMD EPYC SMT runners, else cpu_count)")
    ap.add_argument("--workdir", default=os.path.join(HERE, ".pretrain_work"))
    a = ap.parse_args()

    os.makedirs(a.workdir, exist_ok=True)
    cpu_name = ""
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as _f:
            for _line in _f:
                if _line.startswith("model name"):
                    cpu_name = _line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    ncpu = max(1, os.cpu_count() or 4)
    if a.threads > 0:
        nthreads = a.threads
    elif "AMD" in cpu_name.upper() and ncpu >= 2:
        # Measured on Actions AMD EPYC runners: 2 threads beats 4 by 12-19%
        # (4 vCPU are 2 physical cores + SMT; SMT adds contention here).
        nthreads = 2
    else:
        nthreads = ncpu
    torch.set_num_threads(nthreads)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    tok = Tokenizer.from_file(a.tok)
    vocab = vocab_size(a.tok)
    eos = special_id(a.tok, "[EOS]")
    log("vocab=%d eos=%d device=%s threads=%d cpu=%s" % (
        vocab, eos, a.device, torch.get_num_threads(), cpu_name or "unknown"))

    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    offline = bool(a.local_data) or a.no_release or not repo

    index = ReleaseIndex(repo, a.data_tag, token, a.data_dir,
                         local_dir=a.local_data or None)
    store = None
    if not offline:
        store = ReleaseStore(repo, a.release, token)

    cfg = {"d": a.d, "layers": a.layers, "heads": a.heads, "ff": a.ff,
           "seq": a.seq, "vocab": vocab, "batch": a.batch, "lr": a.lr,
           "tok": "kern_tok.json"}
    model = DenseLM(vocab, a.d, a.layers, a.heads, a.ff, a.seq)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    npar = sum(p.numel() for p in model.parameters())
    log("model params=%.2fM cfg=%s" % (npar / 1e6, cfg))

    # ---- restore newest training checkpoint, else seed baseline, else scratch
    step, tokens_seen, source_tokens, cursors, seed_step = 0, 0, {}, {}, None
    loaded = None
    ck_path = a.ckpt_local if a.ckpt_local else os.path.join(a.workdir, "checkpoint.pt")
    if a.ckpt_local:
        if os.path.exists(a.ckpt_local):
            loaded = load_checkpoint(a.ckpt_local, model, opt)
    elif offline:
        if os.path.exists(ck_path):
            loaded = load_checkpoint(ck_path, model, opt)
    else:
        assets = store.assets()
        cands = []
        for x in assets:
            m = re.match(r"kern_pretrain_step(\d+)\.pt$", x["name"])
            if m:
                cands.append((int(m.group(1)), x["name"]))
        if cands:
            cands.sort()
            newest = cands[-1][1]
            if store.download_by_name(newest, ck_path):
                loaded = load_checkpoint(ck_path, model, opt)
        if loaded is None:
            seed_store = ReleaseStore(repo, a.seed_release, token)
            seed_path = os.path.join(a.workdir, "seed.pt")
            try:
                if seed_store.download_by_name(a.seed_asset, seed_path):
                    loaded = load_checkpoint(seed_path, model, opt)
                    if loaded:
                        log("loaded seed weights: old_step=%s (fresh optimizer/data cursor)" %
                            loaded.get("seed_step"))
            except Exception as e:
                log("seed restore failed: %s" % e)
    if loaded:
        step = loaded["step"]
        tokens_seen = loaded["tokens_seen"]
        source_tokens = loaded["source_tokens"]
        cursors = loaded["cursors"]
        seed_step = loaded.get("seed_step")
        log("RESUMED step=%d tokens_seen=%d optimizer=%s cursors=%s" % (
            step, tokens_seen, loaded.get("has_optimizer"), cursors))
    else:
        log("starting from random init (no compatible checkpoint)")

    data = DataMix(index, tok, eos, a.seq, MIXTURE, cursors=cursors, seed=0,
                   source_tokens=source_tokens)
    if data.missing:
        log("sources with no training shards: %s" % ",".join(data.missing))
    if seed_step is not None and tokens_seen == 0:
        # count baseline seed step only as provenance, keep tokens_seen honest
        log("provenance: prior dense baseline step=%s" % seed_step)

    eval_set = build_holdout(index, tok, eos, a.seq, windows_per_source=32)
    log("heldout eval sources=%s windows=%d" % (
        ",".join(sorted(eval_set)), sum(x.shape[0] for x in eval_set.values())))

    total_steps_target = max(1, a.total_tokens // max(1, a.batch * a.seq))

    def lr_for(st):
        if st < a.warmup_steps:
            return a.lr * float(st + 1) / max(1, a.warmup_steps)
        p = min(1.0, float(st - a.warmup_steps) / max(1, total_steps_target - a.warmup_steps))
        return a.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))

    status_path = os.path.join(a.workdir, "pretrain_status.json")
    last_status = [0.0]
    last_eval_state = [None, None, {}]
    last_metrics = {"eval_ce": None, "eval_ppl": None, "fact": None}
    timings = {"data_s": 0.0, "train_s": 0.0, "eval_s": 0.0,
               "save_s": 0.0, "status_s": 0.0}

    def do_eval(st, prefix=""):
        _t0 = time.time()
        ce, ppl, per = eval_windows(model, eval_set, vocab)
        timings["eval_s"] += time.time() - _t0
        last_eval_state[0], last_eval_state[1], last_eval_state[2] = ce, ppl, per
        if not per:
            log("%sEVAL step=%d tokens=%d ce=%.4f ppl=%.2f (no heldout)" % (
                prefix, st, tokens_seen, ce, ppl))
            return ce, ppl, per
        log("%sEVAL step=%d tokens=%d ce=%.4f ppl=%.3f per=%s" % (
            prefix, st, tokens_seen, ce, ppl,
            ",".join("%s:%.3f" % (k, v) for k, v in sorted(per.items()))))
        return ce, ppl, per
    t_run = time.time()
    tokens_at_start = tokens_seen
    steps_this_run = 0
    last_loss = None
    last_save = time.time()
    last_eval_step = -10 ** 9
    last_sample = -10 ** 9
    exhausted = False
    stop_reason = "running"
    uploaded_ok = False

    def status_payload(st, ce=None, ppl=None, per=None):
        elapsed = max(1e-6, time.time() - t_run)
        ce = last_eval_state[0] if ce is None else ce
        ppl = last_eval_state[1] if ppl is None else ppl
        per = last_eval_state[2] if per is None else per
        return {
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "step": int(st),
            "tokens_seen": int(tokens_seen),
            "tokens_this_run": int(tokens_seen - tokens_at_start),
            "tok_per_s_run": round((tokens_seen - tokens_at_start) / elapsed, 1),
            "loss": None if last_loss is None else round(float(last_loss), 4),
            "lr": lr_for(st),
            "eval_ce": None if ce is None else round(float(ce), 4),
            "eval_ppl": None if ppl is None else round(float(ppl), 3),
            "eval_per_source": {k: round(float(v), 4) for k, v in (per or {}).items()},
            "fact": last_metrics.get("fact"),
            "source_tokens": {k: int(v) for k, v in sorted(source_tokens.items())},
            "cursors": data.cursors(),
            "active_sources": sorted(data.weights.keys()),
            "seed_step": seed_step,
            "params_M": round(npar / 1e6, 3),
            "stop_reason": stop_reason,
            "exhausted": bool(exhausted),
            "elapsed_s_run": round(elapsed, 1),
            "threads": int(nthreads),
            "cpu": cpu_name or "unknown",
            "timing_s": {k: round(float(v), 1) for k, v in timings.items()},
        }

    def maybe_upload_status(force=False, ce=None, ppl=None, per=None):
        if offline or store is None:
            return
        now = time.time()
        if not force and now - last_status[0] < 120:
            return
        last_status[0] = now
        _t0 = time.time()
        try:
            with open(status_path, "w", encoding="utf-8") as f:
                json.dump(status_payload(step, ce, ppl, per), f, ensure_ascii=False, indent=1)
            store.upload(status_path, "pretrain-status.json", replace=True)
        except Exception as e:
            log("status upload failed: %s" % e)
        finally:
            timings["status_s"] += time.time() - _t0

    def save_and_upload(reason):
        nonlocal last_save, uploaded_ok
        size = save_ckpt(ck_path, model, opt, step, tokens_seen, cfg, data,
                         source_tokens, seed_step)
        last_save = time.time()
        log("SAVED step=%d tokens=%d local_bytes=%d (%s)" % (
            step, tokens_seen, size, reason))
        if offline or store is None:
            return
        name = "kern_pretrain_step%08d.pt" % step
        try:
            store.upload(ck_path, name, replace=True)
            uploaded_ok = True
            # keep only the newest checkpoint; delete older step assets
            olds = []
            for x in store.assets():
                m = re.match(r"kern_pretrain_step(\d+)\.pt$", x["name"])
                if m and x["name"] != name:
                    olds.append(x["id"])
            if olds:
                store.delete_assets(olds)
            log("checkpoint published %s; removed %d older" % (name, len(olds)))
        except Exception as e:
            log("checkpoint upload failed: %s" % e)

    ce0, ppl0, per0 = do_eval(step, prefix="initial ")
    maybe_upload_status(force=True, ce=ce0, ppl=ppl0, per=per0)
    if a.sample_every and a.max_steps != 0:
        for q in PROMPTS[:1]:
            log("SAMPLE initial %r -> %r" % (q, gen_sample(model, tok, eos, q)))

    stop_reason = "running"
    while True:
        elapsed = time.time() - t_run
        if a.max_steps and steps_this_run >= a.max_steps:
            stop_reason = "max_steps"
            break
        if a.max_seconds and elapsed >= a.max_seconds:
            stop_reason = "time"
            break
        if tokens_seen >= a.total_tokens:
            stop_reason = "target"
            exhausted = True
            break

        lr = lr_for(step)
        for g in opt.param_groups:
            g["lr"] = lr
        _t0 = time.time()
        x, y, used = data.make_batch(a.batch, a.seq)
        timings["data_s"] += time.time() - _t0
        if x is None:
            stop_reason = "source_end"
            exhausted = True
            break
        _t0 = time.time()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        timings["train_s"] += time.time() - _t0
        step += 1
        steps_this_run += 1
        tokens_seen += y.numel()
        last_loss = float(loss.detach())

        if step % a.log_every == 0:
            el = max(1e-6, time.time() - t_run)
            log("STEP %d tokens=%d loss=%.4f lr=%.2e tok/s=%.0f (%.0fs) src=%s" % (
                step, tokens_seen, last_loss, lr,
                (tokens_seen - tokens_at_start) / el, el,
                ",".join("%s:%d" % (k, v) for k, v in sorted(used.items()))))
            maybe_upload_status()

        if step - last_eval_step >= a.eval_every:
            ce, ppl, per = do_eval(step)
            last_metrics.update({"eval_ce": ce, "eval_ppl": ppl})
            last_eval_step = step
            maybe_upload_status(ce=ce, ppl=ppl, per=per)

        if a.sample_every and step - last_sample >= a.sample_every:
            last_sample = step
            f = fact_score(model, tok, eos, a.seq)
            last_metrics["fact"] = f
            log("FACT step=%d %d/%d" % (step, f, len(FACTS)))
            for q in PROMPTS:
                log("SAMPLE %r -> %r" % (q, gen_sample(model, tok, eos, q)))

        if time.time() - last_save >= a.save_every_seconds:
            _t0 = time.time()
            save_and_upload("periodic")
            timings["save_s"] += time.time() - _t0
            maybe_upload_status(force=True)

        if tokens_seen >= a.total_tokens:
            stop_reason = "target"
            exhausted = True
            break

    ce, ppl, per = do_eval(step, prefix="final ")
    last_metrics.update({"eval_ce": ce, "eval_ppl": ppl})
    _t0 = time.time()
    save_and_upload("end:" + stop_reason)
    timings["save_s"] += time.time() - _t0
    maybe_upload_status(force=True, ce=ce, ppl=ppl, per=per)

    elapsed = max(1e-6, time.time() - t_run)
    res = {
        "step": step,
        "tokens_seen": tokens_seen,
        "tokens_this_run": tokens_seen - tokens_at_start,
        "params_M": round(npar / 1e6, 3),
        "exhausted": bool(exhausted),
        "stop_reason": stop_reason,
        "elapsed_s": round(elapsed, 1),
        "tok_per_s": round((tokens_seen - tokens_at_start) / elapsed, 1),
        "loss": None if last_loss is None else round(float(last_loss), 4),
        "eval_ce": round(float(ce), 4),
        "eval_ppl": round(float(ppl), 3),
        "seed_step": seed_step,
        "source_tokens": {k: int(v) for k, v in sorted(source_tokens.items())},
        "cursors": data.cursors(),
        "threads": int(nthreads),
        "cpu": cpu_name or "unknown",
        "timing_s": {k: round(float(v), 1) for k, v in timings.items()},
    }
    log("DONE " + json.dumps(res, ensure_ascii=False))
    if a.result_file:
        with open(a.result_file, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

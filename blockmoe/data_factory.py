# -*- coding: utf-8 -*-
"""Kern training-material factory.

Collects real, public, free corpora inside GitHub Actions (or locally for a
smoke test), filters them, dedupes within a shard, tokenizes with Kern's own
8192 BPE tokenizer to count exact tokens, and writes compressed clean-text
shards to a rolling GitHub Release with a resumable per-source cursor.

No LLM-generated data, no paid APIs, no external model weights.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET

import requests
from tokenizers import Tokenizer

UA = {"User-Agent": "KernResearch/1.0 (training-material factory)"}
HF = "https://hf-mirror.com"
RELEASE_TAG = "kern-data-latest"
STATE_TMPL = "state-%s.json"

STOP = (" the ", " of ", " and ", " in ", " to ", " is ", " that ", " for ",
        " with ", " was ", " are ", " as ", " on ", " by ", " this ", " be ")

SOURCES = {
    "fineweb_edu": {
        "kind": "hf_parquet", "repo": "HuggingFaceFW/fineweb-edu",
        "subdir": "sample/10BT", "filter": "strict",
        "id_cols": ["url"], "text_cols": ["text"],
        "target_tokens": 500_000_000,
    },
    "openwebtext": {
        "kind": "hf_parquet", "repo": "Skylion007/openwebtext",
        "subdir": "plain_text", "filter": "strict",
        "id_cols": ["url"], "text_cols": ["text"],
        "target_tokens": 250_000_000,
    },
    "wikipedia": {
        "kind": "hf_parquet", "repo": "wikimedia/wikipedia",
        "subdir": "20231101.en", "filter": "strict",
        "id_cols": ["title", "url"], "text_cols": ["text"],
        "target_tokens": 300_000_000,
    },
    "finemath": {
        "kind": "hf_parquet", "repo": "HuggingFaceTB/finemath",
        "subdir": "finemath-4plus", "filter": "math",
        "id_cols": ["url", "id"], "text_cols": ["text"],
        "target_tokens": 150_000_000,
    },
    "code": {
        "kind": "hf_json_gz", "repo": "codeparrot/codeparrot-clean",
        "subdir": "", "filter": "code",
        "text_cols": ["code", "content", "text"],
        "target_tokens": 300_000_000,
    },
    "books": {"kind": "gutenberg", "filter": "strict",
              "target_tokens": 150_000_000},
    "pubmed": {"kind": "pubmed", "filter": "pubmed",
               "target_tokens": 300_000_000},
    "qa": {"kind": "qa", "filter": "qa", "target_tokens": 0},
}


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S", time.gmtime()), msg), flush=True)


# ----------------------------------------------------------------------------
# storage backends
# ----------------------------------------------------------------------------
class ReleaseStore:
    def __init__(self, repo, token, tag):
        self.repo = repo
        self.tag = tag
        self.s = requests.Session()
        self.s.headers.update({
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })
        self.api = "https://api.github.com/repos/" + repo
        self.release = self._ensure_release()
        self.release_id = self.release["id"]

    def _ensure_release(self):
        r = self.s.get(self.api + "/releases/tags/" + self.tag, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code != 404:
            raise RuntimeError("get release %s: %s" % (r.status_code, r.text[:200]))
        r = self.s.post(self.api + "/releases", json={
            "tag_name": self.tag,
            "name": "Kern training data factory (rolling)",
            "body": "Rolling release of real public training-material shards "
                    "built by blockmoe/data_factory.py. See per-source state-*.json.",
            "draft": False, "prerelease": False,
        }, timeout=30)
        if r.status_code not in (200, 201):
            # tag may exist without release; try again
            r2 = self.s.get(self.api + "/releases/tags/" + self.tag, timeout=30)
            if r2.status_code == 200:
                return r2.json()
            raise RuntimeError("create release %s: %s" % (r.status_code, r.text[:200]))
        return r.json()

    def assets(self):
        out = []
        url = self.api + "/releases/%s/assets?per_page=100" % self.release_id
        while url:
            r = self.s.get(url, timeout=30)
            r.raise_for_status()
            out.extend(r.json())
            nx = r.links.get("next", {}).get("url")
            url = nx
        return out

    def get_json(self, name):
        for a in self.assets():
            if a["name"] == name:
                r = self.s.get(self.api + "/releases/assets/%s" % a["id"],
                               headers={"Accept": "application/octet-stream"}, timeout=60)
                if r.status_code != 200:
                    raise RuntimeError("download %s: %s" % (name, r.status_code))
                return r.json()
        return None

    def _delete(self, name):
        for a in self.assets():
            if a["name"] == name:
                self.s.delete(self.api + "/releases/assets/%s" % a["id"], timeout=30)

    def put_json(self, name, obj):
        raw = json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8")
        self._delete(name)
        url = "https://uploads.github.com/repos/%s/releases/%s/assets?name=%s" % (
            self.repo, self.release_id, urllib.parse.quote(name))
        r = self._retry_upload(url, raw, "application/json")
        if r.status_code not in (200, 201):
            raise RuntimeError("upload %s: %s %s" % (name, r.status_code, r.text[:200]))

    def put_file(self, name, path):
        self._delete(name)
        url = "https://uploads.github.com/repos/%s/releases/%s/assets?name=%s" % (
            self.repo, self.release_id, urllib.parse.quote(name))
        with open(path, "rb") as f:
            data = f.read()
        r = self._retry_upload(url, data, "application/gzip")
        if r.status_code not in (200, 201):
            raise RuntimeError("upload %s: %s %s" % (name, r.status_code, r.text[:200]))

    def _retry_upload(self, url, data, ctype):
        last = None
        for i in range(4):
            try:
                r = requests.post(url, data=data, headers={
                    "Authorization": "Bearer " + self.s.headers["Authorization"].split(" ", 1)[1],
                    "Accept": "application/vnd.github+json",
                    "Content-Type": ctype,
                }, timeout=(30, 600))
                if r.status_code in (200, 201):
                    return r
                last = r
                if r.status_code not in (422, 429, 500, 502, 503, 504):
                    return r
            except Exception as e:
                last = e
            time.sleep(3 * (i + 1))
        if isinstance(last, Exception):
            raise last
        return last


class LocalStore:
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def get_json(self, name):
        p = os.path.join(self.root, name)
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
        return None

    def put_json(self, name, obj):
        p = os.path.join(self.root, name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)

    def put_file(self, name, path):
        import shutil
        shutil.copy2(path, os.path.join(self.root, name))


# ----------------------------------------------------------------------------
# filters / cleaning
# ----------------------------------------------------------------------------
def english(t, min_len=180, min_letters=100, ascii_r=0.97, letters_r=0.55,
            min_stop=4, stop_density=4.0):
    n = len(t)
    if n < min_len:
        return False
    letters = 0
    ascii_l = 0
    for c in t:
        if c.isalpha():
            letters += 1
            if ("a" <= c <= "z") or ("A" <= c <= "Z"):
                ascii_l += 1
    if letters < min_letters or letters / n < letters_r:
        return False
    if ascii_l / letters < ascii_r:
        return False
    low = t.lower()
    st = sum(low.count(w) for w in STOP)
    if st < min_stop or st * 1000.0 / n < stop_density:
        return False
    return True


def math_ok(t):
    n = len(t)
    if n < 200:
        return False
    if n > 200000:
        t = t[:200000]
        n = len(t)
    printable = sum(1 for c in t if c == "\n" or c == "\t" or 32 <= ord(c) < 127 or ord(c) > 127)
    if printable / n < 0.98:
        return False
    ascii_chars = sum(1 for c in t if ord(c) < 128 or c in "\u00a0")
    if ascii_chars / n < 0.93:
        return False
    letters = sum(1 for c in t if c.isalpha())
    if letters / n < 0.22:
        return False
    digits = sum(1 for c in t if c.isdigit())
    mathish = sum(t.count(x) for x in ("\\", "$", "=", "^", "+", "/", "{", "}"))
    if digits + mathish < 12:
        return False
    low = t.lower()
    st = sum(low.count(w) for w in STOP)
    if st < 2:
        return False
    return True


def code_ok(t):
    n = len(t)
    if n < 200:
        return False
    if n > 250000:
        return False
    good = 0
    for c in t:
        o = ord(c)
        if c in "\n\t\r" or 32 <= o < 127 or o > 127:
            good += 1
    if good / n < 0.97:
        return False
    ascii_chars = sum(1 for c in t if 32 <= ord(c) < 127 or c in "\n\t\r")
    if ascii_chars / n < 0.90:
        return False
    lines = t.split("\n")
    if len(lines) < 6:
        return False
    if n / len(lines) > 260:  # minified / one-line blob
        return False
    if sum(1 for l in lines if len(l) > 400) / len(lines) > 0.15:
        return False
    # reject near-empty/whitespace-only or obvious generated junk
    nonws = sum(1 for c in t if not c.isspace())
    if nonws < 120:
        return False
    return True


def pubmed_ok(t):
    return english(t, min_len=180, min_letters=80, ascii_r=0.93, letters_r=0.45,
                   min_stop=2, stop_density=2.5)


def clean_web(t):
    t = t.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"\n{4,}", "\n\n\n", t)
    return t.strip()


def strip_gutenberg(t):
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", t, re.I | re.S)
    if m:
        t = t[m.end():]
    m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", t, re.I | re.S)
    if m:
        t = t[:m.start()]
    t = re.sub(r"\n{4,}", "\n\n\n", t)
    return t.strip()


# ----------------------------------------------------------------------------
# context that writes shards and checkpoints state
# ----------------------------------------------------------------------------
class Ctx:
    def __init__(self, source, cfg, store, tok, state, args):
        self.source = source
        self.cfg = cfg
        self.store = store
        self.tok = tok
        self.state = state
        self.args = args
        self.t0 = time.time()
        self.deadline = self.t0 + args.max_seconds
        self.run_tokens = 0
        self.shard = None
        self.shard_docs = 0
        self.shard_tokens = 0
        self.shard_chars = 0
        self.shard_seen = set()
        self.stop_now = False
        self.stats = {"rows": 0, "pass": 0, "drop_filter": 0, "drop_dup": 0,
                      "drop_short_tok": 0, "chars": 0, "tokens": 0, "docs": 0}
        self.state.setdefault("cumulative", {})
        for k in self.stats:
            self.state["cumulative"].setdefault(k, 0)
        self.target = args.target_tokens or cfg.get("target_tokens") or 0
        self.cum_before = self.state.get("cumulative", {}).get("tokens", 0)
        self._open_shard()

    def _open_shard(self):
        seq = self.state.get("next_seq", 0)
        self.shard_seq = seq
        path = os.path.join(self.args.workdir, "%s-%05d.jsonl.gz.part" % (self.source, seq))
        self.shard_path = path
        self.shard = gzip.open(path, "wt", encoding="utf-8", compresslevel=6)
        self.shard_docs = 0
        self.shard_tokens = 0
        self.shard_chars = 0
        self.shard_seen = set()
        self.shard_t0 = time.time()

    def check_stop(self):
        if self.stop_now:
            return False
        if time.time() >= self.deadline:
            self.stop_now = True
            return False
        if self.args.run_tokens and self.run_tokens >= self.args.run_tokens:
            self.stop_now = True
            return False
        return True

    def process(self, doc_id, text, filter_name=None, extra=None):
        if not self.check_stop():
            return False
        self.stats["rows"] += 1
        fn = filter_name or self.cfg["filter"]
        if fn == "strict":
            text = clean_web(text) if not getattr(self, "preserve_newlines", False) else text
            ok = english(text)
        elif fn == "math":
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            if len(text) > 200000:
                text = text[:200000]
            ok = math_ok(text)
        elif fn == "code":
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            ok = code_ok(text)
        elif fn == "pubmed":
            text = clean_web(text)
            ok = pubmed_ok(text)
        elif fn == "qa":
            text = (text or "").replace("\x00", " ").strip()
            ok = len(text) >= 20
        else:
            raise ValueError("unknown filter " + fn)
        if not ok:
            self.stats["drop_filter"] += 1
            return True
        dedupe_text = text if fn == "qa" else text[:300]
        h = hashlib.md5(dedupe_text.encode("utf-8", "replace")).digest()
        if h in self.shard_seen:
            self.stats["drop_dup"] += 1
            return True
        self.shard_seen.add(h)
        ntok = len(self.tok.encode(text).ids) + 1  # +1 for EOS, same as clean rail
        if ntok < 12:
            self.stats["drop_short_tok"] += 1
            return True
        rec = {"text": text, "src": self.source, "id": str(doc_id)[:300]}
        if extra:
            rec.update(extra)
        self.shard.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.shard_docs += 1
        self.shard_tokens += ntok
        self.shard_chars += len(text)
        self.run_tokens += ntok
        self.stats["pass"] += 1
        self.stats["tokens"] += ntok
        self.stats["chars"] += len(text)
        self.stats["docs"] += 1
        if self.target and self.cum_before + self.stats["tokens"] >= self.target:
            self.state["exhausted"] = True
            self.state["stop_reason"] = "target"
            self.stop_now = True
        if self.shard_tokens >= self.args.shard_tokens:
            self.flush_shard()
            self._open_shard()
            if not self.check_stop():
                return False
        if self.stop_now:
            return False
        if time.time() >= self.deadline:
            self.stop_now = True
            return False
        if self.args.max_docs and self.stats["rows"] >= self.args.max_docs:
            self.stop_now = True
            return False
        return True

    def flush_shard(self):
        if not self.shard:
            return
        self.shard.close()
        self.shard = None
        if self.shard_docs == 0:
            try:
                os.remove(self.shard_path)
            except OSError:
                pass
            return
        seq = self.shard_seq
        out = os.path.join(self.args.workdir, "%s-%05d.jsonl.gz" % (self.source, seq))
        os.replace(self.shard_path, out)
        h = hashlib.sha256()
        size = os.path.getsize(out)
        with open(out, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        elapsed = time.time() - self.shard_t0
        manifest = {
            "source": self.source, "seq": seq, "file": os.path.basename(out),
            "sha256": h.hexdigest(), "bytes": size,
            "docs": self.shard_docs, "tokens": self.shard_tokens,
            "chars": self.shard_chars, "filter": self.cfg["filter"],
            "elapsed_s": round(elapsed, 1),
            "tokens_per_s": round(self.shard_tokens / max(elapsed, 1e-6), 1),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "text_is_clean": True,
            "tokenizer": "kern_tok.json (8192 BPE, EOS included in token count)",
            "source_cursor_end": self.state.get("cursor"),
        }
        log("shard %s-%05d: %d docs, %d tokens, %.1f MB, %.0f tok/s; uploading" % (
            self.source, seq, self.shard_docs, self.shard_tokens, size / 1e6,
            self.shard_tokens / max(elapsed, 1e-6)))
        self.store.put_file(os.path.basename(out), out)
        self.store.put_json("manifest-%s-%05d.json" % (self.source, seq), manifest)
        self.state["next_seq"] = seq + 1
        self.state.setdefault("shards", []).append(manifest)
        self.state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        base = self.state.get("_base_cumulative", {})
        for k in self.stats:
            self.state["cumulative"][k] = base.get(k, 0) + self.stats[k]
        self.store.put_json(STATE_TMPL % self.source, self.state)
        try:
            os.remove(out)
        except OSError:
            pass

    def finish(self):
        if self.shard:
            self.flush_shard()
        base = self.state.pop("_base_cumulative", {})
        for k in self.stats:
            self.state["cumulative"][k] = base.get(k, 0) + self.stats[k]
        self.state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.store.put_json(STATE_TMPL % self.source, self.state)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def download_file(url, dest, expected=None, timeout=(30, 180)):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        if expected is None or os.path.getsize(dest) == expected:
            return dest
    tmp = dest + ".part"
    last = None
    for attempt in range(4):
        try:
            with requests.get(url, headers=UA, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            f.write(chunk)
            if expected is not None and os.path.getsize(tmp) != expected:
                raise IOError("size mismatch %d != %d" % (os.path.getsize(tmp), expected))
            os.replace(tmp, dest)
            return dest
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise last


def hf_list_files(repo, subdir, suffixes):
    prefix = (subdir.strip("/") + "/") if subdir else ""
    out = []
    page = 0
    while True:
        url = "%s/api/datasets/%s/tree/main%s?limit=1000" % (
            HF, repo, ("/" + prefix.rstrip("/")) if prefix else "")
        r = requests.get(url, headers=UA, timeout=30)
        if r.status_code != 200:
            raise RuntimeError("hf tree %s/%s: %s %s" % (repo, subdir, r.status_code, r.text[:150]))
        arr = r.json()
        for x in arr:
            if x.get("type") == "file" and x["path"].startswith(prefix) and x["path"].endswith(suffixes):
                out.append({"path": x["path"], "size": x.get("size")})
        if len(arr) < 1000:
            break
        page += 1
        if page > 20:
            break
    out.sort(key=lambda x: x["path"])
    return out


def hf_url(repo, path):
    return "%s/datasets/%s/resolve/main/%s" % (HF, repo, urllib.parse.quote(path))


# ----------------------------------------------------------------------------
# sources
# ----------------------------------------------------------------------------
def run_hf_parquet(ctx, cfg, state):
    import pyarrow.parquet as pq
    files = hf_list_files(cfg["repo"], cfg["subdir"], (".parquet",))
    log("hf parquet %s/%s: %d files" % (cfg["repo"], cfg["subdir"], len(files)))
    cur = state.setdefault("cursor", {"file": 0, "row": 0})
    fi = int(cur.get("file", 0))
    ro = int(cur.get("row", 0))
    while fi < len(files) and not ctx.stop_now:
        fi_info = files[fi]
        local = os.path.join(ctx.args.workdir, "cache", ctx.source, os.path.basename(fi_info["path"]))
        log("file %d/%d %s (%.1f MB, row_offset=%d)" % (
            fi + 1, len(files), fi_info["path"], (fi_info.get("size") or 0) / 1e6, ro))
        download_file(hf_url(cfg["repo"], fi_info["path"]), local, expected=fi_info.get("size"))
        pf = pq.ParquetFile(local)
        names = pf.schema_arrow.names
        text_col = next((c for c in cfg["text_cols"] if c in names), None)
        if text_col is None:
            log("no text column in %s among %s; skipping file" % (names, cfg["text_cols"]))
            fi += 1; ro = 0
            state["cursor"] = {"file": fi, "row": ro}
            continue
        id_cols = [c for c in cfg.get("id_cols", []) if c in names]
        row_pos = 0
        for batch in pf.iter_batches(batch_size=2048, columns=[text_col] + id_cols):
            n = batch.num_rows
            if row_pos + n <= ro:
                row_pos += n
                continue
            d = batch.to_pydict()
            start = max(0, ro - row_pos)
            for j in range(start, n):
                if ctx.stop_now:
                    break
                text = d[text_col][j]
                if text is None:
                    text = ""
                if not isinstance(text, str):
                    text = str(text)
                doc_id = ""
                if id_cols:
                    doc_id = "|".join(str(d[c][j]) for c in id_cols if d[c][j] is not None)
                row_pos_j = row_pos + j
                ok = ctx.process(doc_id, text)
                ro = row_pos_j + 1
                state["cursor"] = {"file": fi, "row": ro}
                if not ok or ctx.stop_now:
                    break
            row_pos += n
            if ctx.stop_now:
                break
        if not ctx.stop_now:
            fi += 1
            ro = 0
            state["cursor"] = {"file": fi, "row": ro}
            log("finished file %s; cursor -> file %d/%d, row 0" % (fi_info["path"], fi, len(files)))
            try:
                os.remove(local)
            except OSError:
                pass
        # persist cursor occasionally (shard flushes already persist)
        if ctx.shard_docs == 0:
            ctx.store.put_json(STATE_TMPL % ctx.source, state)
    if fi >= len(files) and not ctx.stop_now:
        state["exhausted"] = True
        state["stop_reason"] = "source_end"
        log("source %s exhausted" % ctx.source)


def run_hf_json_gz(ctx, cfg, state):
    files = hf_list_files(cfg["repo"], cfg["subdir"], (".json.gz",))
    log("hf json.gz %s/%s: %d files" % (cfg["repo"], cfg["subdir"], len(files)))
    cur = state.setdefault("cursor", {"file": 0, "line": 0})
    fi = int(cur.get("file", 0))
    lo = int(cur.get("line", 0))
    while fi < len(files) and not ctx.stop_now:
        fi_info = files[fi]
        local = os.path.join(ctx.args.workdir, "cache", ctx.source, os.path.basename(fi_info["path"]))
        log("file %d/%d %s line_offset=%d" % (fi + 1, len(files), fi_info["path"], lo))
        download_file(hf_url(cfg["repo"], fi_info["path"]), local, expected=fi_info.get("size"))
        line_no = 0
        with gzip.open(local, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                line_no += 1
                if line_no <= lo:
                    continue
                if ctx.stop_now:
                    break
                try:
                    rec = json.loads(line)
                except Exception:
                    state["cursor"] = {"file": fi, "line": line_no}
                    continue
                text = ""
                for c in cfg["text_cols"]:
                    if c in rec and isinstance(rec[c], str):
                        text = rec[c]
                        break
                doc_id = ""
                for k in ("repo_name", "path", "name", "id"):
                    if rec.get(k):
                        doc_id += str(rec[k]) + "|"
                state["cursor"] = {"file": fi, "line": line_no}
                ctx.process(doc_id.strip("|"), text)
                if ctx.stop_now:
                    break
        if not ctx.stop_now:
            fi += 1
            lo = 0
            state["cursor"] = {"file": fi, "line": lo}
            log("finished file %s; cursor -> file %d/%d" % (fi_info["path"], fi, len(files)))
            try:
                os.remove(local)
            except OSError:
                pass
        if ctx.shard_docs == 0:
            ctx.store.put_json(STATE_TMPL % ctx.source, state)
    if fi >= len(files) and not ctx.stop_now:
        state["exhausted"] = True
        state["stop_reason"] = "source_end"
        log("source %s exhausted" % ctx.source)


def run_gutenberg(ctx, cfg, state):
    cat_path = os.path.join(ctx.args.workdir, "cache", "books", "pg_catalog.csv.gz")
    download_file("https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv.gz", cat_path,
                  timeout=(30, 120))
    rows = []
    with gzip.open(cat_path, "rt", encoding="utf-8", errors="replace", newline="") as f:
        for rec in csv.DictReader(f):
            if (rec.get("Type") or "").strip() != "Text":
                continue
            lang = (rec.get("Language") or "").strip().lower()
            if not (lang == "en" or lang.startswith("en-")):
                continue
            tid = (rec.get("Text#") or "").strip()
            if not tid.isdigit():
                continue
            rows.append((int(tid), rec.get("Title", "")))
    rows.sort()
    log("gutenberg catalog: %d English texts" % len(rows))
    cur = state.setdefault("cursor", {"idx": 0})
    idx = int(cur.get("idx", 0))
    sess = requests.Session()
    sess.headers.update(UA)
    while idx < len(rows) and not ctx.stop_now:
        tid, title = rows[idx]
        urls = [
            "https://www.gutenberg.org/cache/epub/%d/pg%d.txt" % (tid, tid),
            "https://www.gutenberg.org/files/%d/%d-0.txt" % (tid, tid),
            "https://www.gutenberg.org/files/%d/%d.txt" % (tid, tid),
        ]
        text = None
        for u in urls:
            try:
                r = sess.get(u, timeout=30)
                if r.status_code == 200 and len(r.content) > 500:
                    text = r.text
                    break
            except Exception:
                continue
        state["cursor"] = {"idx": idx + 1, "last_id": tid}
        if text is not None:
            text = strip_gutenberg(text)
            ctx.process("pg%d" % tid, text, filter_name="strict")
        else:
            ctx.stats["drop_filter"] += 1
        idx += 1
        if idx % 100 == 0:
            log("books processed cursor %d/%d pass_docs %d tokens %d" % (
                idx, len(rows), ctx.stats["pass"], ctx.stats["tokens"]))
        time.sleep(0.02)
    if idx >= len(rows) and not ctx.stop_now:
        state["exhausted"] = True
        state["stop_reason"] = "source_end"
        log("source books exhausted")


def _alltext(el):
    return "".join(el.itertext()).strip()


def run_pubmed(ctx, cfg, state):
    r = requests.get("https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/", headers=UA, timeout=30)
    r.raise_for_status()
    names = sorted(set(re.findall(r'href="(pubmed\d+n\d+\.xml\.gz)"', r.text)))
    log("pubmed baseline: %d files" % len(names))
    cur = state.setdefault("cursor", {"file": 0, "doc": 0})
    fi = int(cur.get("file", 0))
    skip_docs = int(cur.get("doc", 0))
    while fi < len(names) and not ctx.stop_now:
        fn = names[fi]
        local = os.path.join(ctx.args.workdir, "cache", "pubmed", fn)
        log("pubmed file %d/%d %s doc_offset=%d" % (fi + 1, len(names), fn, skip_docs))
        download_file("https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/" + fn, local,
                      timeout=(30, 180))
        doc_idx = 0
        with gzip.open(local, "rb") as gf:
            for event, elem in ET.iterparse(gf, events=("end",)):
                if elem.tag != "PubmedArticle":
                    continue
                doc_idx += 1
                if doc_idx <= skip_docs:
                    elem.clear()
                    continue
                if ctx.stop_now:
                    elem.clear()
                    break
                pmid_el = elem.find(".//PMID")
                title_el = elem.find(".//ArticleTitle")
                title = _alltext(title_el) if title_el is not None else ""
                parts = []
                for ab in elem.findall(".//Abstract/AbstractText"):
                    txt = _alltext(ab)
                    lab = ab.get("Label")
                    if lab:
                        txt = lab + ": " + txt
                    if txt:
                        parts.append(txt)
                abstract = " ".join(parts)
                text = (title + "\n" + abstract).strip() if title else abstract
                doc_id = "pmid:" + (pmid_el.text.strip() if pmid_el is not None and pmid_el.text else str(doc_idx))
                state["cursor"] = {"file": fi, "doc": doc_idx}
                ctx.process(doc_id, text, filter_name="pubmed")
                elem.clear()
                if ctx.stop_now:
                    break
        if not ctx.stop_now:
            fi += 1
            skip_docs = 0
            state["cursor"] = {"file": fi, "doc": 0}
            log("finished pubmed file %s; cursor -> file %d/%d" % (fn, fi, len(names)))
            try:
                os.remove(local)
            except OSError:
                pass
        else:
            state["cursor"] = {"file": fi, "doc": doc_idx}
        if ctx.shard_docs == 0:
            ctx.store.put_json(STATE_TMPL % ctx.source, state)
    if fi >= len(names) and not ctx.stop_now:
        state["exhausted"] = True
        state["stop_reason"] = "source_end"
        log("source pubmed exhausted")


def _ctx_norm(s):
    if s is None:
        return ""
    if isinstance(s, str):
        return s
    if isinstance(s, list):
        return " ".join(_ctx_norm(x) for x in s)
    if isinstance(s, dict):
        for k in ("text", "context", "contexts", "sentence", "passage"):
            if k in s:
                return _ctx_norm(s[k])
        return " ".join(_ctx_norm(v) for v in s.values())
    return str(s)


def run_qa(ctx, cfg, state):
    import pyarrow.parquet as pq
    tasks = [
        {"name": "squad", "repo": "squad", "path": "plain_text/train-00000-of-00001.parquet", "kind": "squad"},
        {"name": "pubmedqa", "repo": "pubmed_qa", "path": "pqa_labeled/train-00000-of-00001.parquet", "kind": "pubmedqa"},
        {"name": "gsm8k", "repo": "gsm8k", "path": "main/train-00000-of-00001.parquet", "kind": "gsm8k"},
    ]
    cur = state.setdefault("cursor", {"task": 0, "row": 0})
    ti = int(cur.get("task", 0))
    ro = int(cur.get("row", 0))
    while ti < len(tasks) and not ctx.stop_now:
        task = tasks[ti]
        local = os.path.join(ctx.args.workdir, "cache", "qa", task["name"] + ".parquet")
        size = None
        try:
            r = requests.get("%s/api/datasets/%s/tree/main/%s" % (HF, task["repo"], os.path.dirname(task["path"])),
                             headers=UA, timeout=30)
            if r.status_code == 200:
                for x in r.json():
                    if x.get("path") == task["path"]:
                        size = x.get("size")
        except Exception:
            pass
        log("qa dataset %s rows_from=%d" % (task["name"], ro))
        download_file("%s/datasets/%s/resolve/main/%s" % (HF, task["repo"], task["path"]),
                      local, expected=size)
        pf = pq.ParquetFile(local)
        row_pos = 0
        for batch in pf.iter_batches(batch_size=512):
            n = batch.num_rows
            if row_pos + n <= ro:
                row_pos += n
                continue
            d = batch.to_pydict()
            start = max(0, ro - row_pos)
            for j in range(start, n):
                if ctx.stop_now:
                    break
                row_pos_j = row_pos + j
                if task["kind"] == "squad":
                    q = d.get("question", [None] * n)[j] or ""
                    c = d.get("context", [None] * n)[j] or ""
                    ans = d.get("answers", [None] * n)[j]
                    if isinstance(ans, dict):
                        texts = ans.get("text") or []
                        a = texts[0] if texts else ""
                    else:
                        a = str(ans or "")
                    prompt = "Context: %s\nQuestion: %s\nAnswer:" % (_ctx_norm(c), q)
                    text = prompt + " " + a
                    did = "squad:%s" % (d.get("id", [row_pos_j])[j],)
                elif task["kind"] == "pubmedqa":
                    q = d.get("question", [None] * n)[j] or ""
                    c = _ctx_norm(d.get("context", [None] * n)[j])
                    a = d.get("long_answer", [None] * n)[j] or d.get("final_decision", [""] * n)[j]
                    prompt = "Context: %s\nQuestion: %s\nAnswer:" % (c, q)
                    text = prompt + " " + str(a)
                    did = "pubmedqa:%s" % (d.get("pubid", [row_pos_j])[j],)
                else:  # gsm8k
                    q = d.get("question", [None] * n)[j] or ""
                    a = d.get("answer", [None] * n)[j] or ""
                    prompt = "Question: %s\nAnswer:" % q
                    text = prompt + " " + str(a)
                    did = "gsm8k:%d" % row_pos_j
                state["cursor"] = {"task": ti, "row": row_pos_j + 1}
                ctx.process(str(did), text, filter_name="qa",
                            extra={"prompt": prompt, "answer": a})
                ro = row_pos_j + 1
                if ctx.stop_now:
                    break
            row_pos += n
            if ctx.stop_now:
                break
        if not ctx.stop_now:
            ti += 1
            ro = 0
            state["cursor"] = {"task": ti, "row": ro}
            log("finished qa %s; cursor task %d/%d" % (task["name"], ti, len(tasks)))
            try:
                os.remove(local)
            except OSError:
                pass
        if ctx.shard_docs == 0:
            ctx.store.put_json(STATE_TMPL % ctx.source, state)
    if ti >= len(tasks) and not ctx.stop_now:
        state["exhausted"] = True
        state["stop_reason"] = "source_end"
        log("source qa exhausted")


RUNNERS = {
    "hf_parquet": run_hf_parquet,
    "hf_json_gz": run_hf_json_gz,
    "gutenberg": run_gutenberg,
    "pubmed": run_pubmed,
    "qa": run_qa,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=sorted(SOURCES.keys()))
    ap.add_argument("--max-seconds", type=int, default=18000)
    ap.add_argument("--run-tokens", type=int, default=60_000_000,
                    help="max new tokens (incl EOS) this job; 0 = unlimited")
    ap.add_argument("--target-tokens", type=int, default=0,
                    help="per-source total token target (0 = use source default)")
    ap.add_argument("--shard-tokens", type=int, default=25_000_000)
    ap.add_argument("--max-docs", type=int, default=0, help="debug only: stop after N rows read")
    ap.add_argument("--workdir", default="/tmp/kern_data")
    ap.add_argument("--local-out", default="", help="local test store dir (skips GitHub)")
    ap.add_argument("--tok", default="")
    ap.add_argument("--result-file", default="/tmp/kern_data_result.json")
    ap.add_argument("--reset-state", action="store_true")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    args.tok = args.tok or os.environ.get("KERN_TOK", os.path.join(here, "kern_tok.json"))
    cache_root = os.path.join(args.workdir, "cache")
    os.makedirs(cache_root, exist_ok=True)
    args.workdir = os.path.join(args.workdir, "out")
    os.makedirs(args.workdir, exist_ok=True)

    if args.local_out:
        store = LocalStore(args.local_out)
    else:
        repo = os.environ.get("GITHUB_REPOSITORY", "")
        token = os.environ.get("GH_TOKEN", "") or os.environ.get("GITHUB_TOKEN", "")
        if not repo or not token:
            raise SystemExit("GITHUB_REPOSITORY and GH_TOKEN/GITHUB_TOKEN required")
        store = ReleaseStore(repo, token, os.environ.get("KERN_DATA_TAG", RELEASE_TAG))

    src = args.source
    cfg = SOURCES[src]
    name = STATE_TMPL % src
    state = store.get_json(name)
    if state is None or args.reset_state:
        state = {"source": src, "filter": cfg["filter"], "next_seq": 0, "shards": [],
                 "cumulative": {}, "cursor": {}, "updated_utc": None}
    target = args.target_tokens or cfg.get("target_tokens") or 0
    if state.get("exhausted") and not args.reset_state:
        reason = state.get("stop_reason", "source_end")
        cur_tokens = state.get("cumulative", {}).get("tokens", 0)
        if reason == "target" and target and cur_tokens < target:
            log("source %s was target-exhausted at %d tokens; new target %d -> resuming" % (
                src, cur_tokens, target))
            state["exhausted"] = False
            state.pop("stop_reason", None)
        else:
            log("source %s is already marked exhausted (%s); nothing to do" % (src, reason))
            res = {"source": src, "exhausted": True, "tokens": 0, "shards": 0,
                   "elapsed_s": 0, "message": "already exhausted"}
            json.dump(res, open(args.result_file, "w"))
            return
    state["target_tokens"] = target

    tok = Tokenizer.from_file(args.tok)
    log("source=%s kind=%s filter=%s cursor=%s next_seq=%s" % (
        src, cfg["kind"], cfg["filter"], state.get("cursor"), state.get("next_seq")))
    base = dict(state.get("cumulative", {}))
    state["_base_cumulative"] = base
    shards_start = int(state.get("next_seq", 0))
    # cumulative totals kept separately; Ctx.finish writes base + this run
    ctx = Ctx(src, cfg, store, tok, state, args)
    try:
        RUNNERS[cfg["kind"]](ctx, cfg, state)
    except Exception as e:
        log("ERROR: %s: %s" % (type(e).__name__, str(e)[:300]))
        ctx.finish()
        raise
    ctx.finish()
    res = {
        "source": src, "exhausted": bool(state.get("exhausted")),
        "tokens": ctx.stats["tokens"], "docs": ctx.stats["docs"],
        "rows": ctx.stats["rows"], "pass": ctx.stats["pass"],
        "drop_filter": ctx.stats["drop_filter"], "drop_dup": ctx.stats["drop_dup"],
        "shards": int(state.get("next_seq", 0)) - shards_start,
        "next_seq": state.get("next_seq", 0),
        "target_tokens": target,
        "cumulative_tokens": state.get("cumulative", {}).get("tokens", 0),
        "stop_reason": state.get("stop_reason"),
        "elapsed_s": round(time.time() - ctx.t0, 1),
        "tok_per_s": round(ctx.stats["tokens"] / max(1e-6, time.time() - ctx.t0), 1),
        "cursor": state.get("cursor"),
    }
    try:
        json.dump(res, open(args.result_file, "w", encoding="utf-8"), indent=1)
    except Exception:
        pass
    log("DONE %s" % json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Summarize the rolling data release: real per-source counts from state assets."""
import json
import os
import re
import subprocess
import sys

import requests

SOURCES = ["fineweb_edu", "openwebtext", "wikipedia", "finemath", "code", "books", "pubmed", "qa"]


def get_creds():
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GH_TOKEN", "") or os.environ.get("GITHUB_TOKEN", "")
    if repo and token:
        return repo, token
    here = os.path.dirname(os.path.abspath(__file__))
    url = None
    for cand in (here, os.path.join(here, ".."), os.path.join(here, "..", "ghtrain"),
                 os.path.join(here, "ghtrain")):
        try:
            url = subprocess.check_output(["git", "-C", cand, "remote", "get-url", "origin"],
                                          text=True, stderr=subprocess.DEVNULL).strip()
            break
        except Exception:
            continue
    if not url:
        raise SystemExit("no git remote with origin found")
    m = re.search(r"https://([^:@/]+):([^@]+)@github\.com/([^/]+)/([^/.]+?)(?:\.git)?$", url)
    if not m:
        raise SystemExit("cannot find repo/token")
    return m.group(3) + "/" + m.group(4), m.group(2)


def main():
    repo, token = get_creds()
    tag = os.environ.get("KERN_DATA_TAG", "kern-data-latest")
    s = requests.Session()
    s.headers.update({"Authorization": "Bearer " + token,
                      "Accept": "application/vnd.github+json",
                      "X-GitHub-Api-Version": "2022-11-28"})
    base = "https://api.github.com/repos/" + repo
    rel = s.get(base + "/releases/tags/" + tag, timeout=30)
    if rel.status_code != 200:
        print("release not found", rel.status_code)
        return
    rid = rel.json()["id"]
    assets = []
    page = 1
    while True:
        ar = s.get(base + "/releases/%s/assets?per_page=100&page=%d" % (rid, page), timeout=30)
        arr = ar.json()
        assets.extend(arr)
        if len(arr) < 100:
            break
        page += 1
    byname = {a["name"]: a for a in assets}
    print("release", tag, "assets", len(assets),
          "total_bytes", sum(a.get("size", 0) for a in assets))
    total_tok = total_docs = total_shards = total_bytes = 0
    print("%-12s %10s %10s %6s %9s %10s %-10s %-28s" % (
        "source", "tokens", "docs", "shards", "MB", "tok/s(last)", "exhausted", "cursor"))
    for src in SOURCES:
        name = "state-%s.json" % src
        if name not in byname:
            print("%-12s (no state yet)" % src)
            continue
        a = byname[name]
        r = s.get(base + "/releases/assets/%s" % a["id"],
                  headers={"Accept": "application/octet-stream"}, timeout=60)
        if r.status_code != 200:
            print("%-12s state download %s" % (src, r.status_code))
            continue
        st = r.json()
        cum = st.get("cumulative", {})
        toks = cum.get("tokens", 0)
        docs = cum.get("docs", 0)
        shards = st.get("next_seq", 0)
        b = sum(x.get("bytes", 0) for x in st.get("shards", []))
        last_tps = st.get("shards", [{}])[-1].get("tokens_per_s", 0) if st.get("shards") else 0
        print("%-12s %10d %10d %6d %9.1f %10.0f %-10s %-28s" % (
            src, toks, docs, shards, b / 1e6, last_tps,
            str(bool(st.get("exhausted"))), json.dumps(st.get("cursor"))[:28]))
        total_tok += toks
        total_docs += docs
        total_shards += shards
        total_bytes += b
    print("%-12s %10d %10d %6d %9.1f" % ("TOTAL", total_tok, total_docs, total_shards, total_bytes / 1e6))


if __name__ == "__main__":
    main()

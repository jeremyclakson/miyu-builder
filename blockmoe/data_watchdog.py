# -*- coding: utf-8 -*-
"""Watchdog for the 24h data factory chains.

Runs hourly in GitHub Actions (or manually). For each source:
- skip if a data_factory run for that source is active/queued;
- skip if the source state says exhausted;
- skip if the last 3 runs for that source all failed;
- otherwise dispatch the next data_factory run.
"""
import json
import os
import re
import sys
import urllib.parse

import requests

SOURCES = ["fineweb_edu", "openwebtext", "wikipedia", "finemath", "code", "books", "pubmed", "qa"]
API = "https://api.github.com"


def main():
    if os.environ.get("DATA_FACTORY_CHAIN") == "off":
        print("DATA_FACTORY_CHAIN=off; watchdog exiting")
        return
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GH_TOKEN", "")
    if not repo or not token:
        raise SystemExit("GITHUB_REPOSITORY and GH_TOKEN required")
    s = requests.Session()
    s.headers.update({"Authorization": "Bearer " + token,
                      "Accept": "application/vnd.github+json",
                      "X-GitHub-Api-Version": "2022-11-28"})
    base = API + "/repos/" + repo

    # recent workflow runs
    r = s.get(base + "/actions/workflows/data_factory.yml/runs?per_page=100", timeout=30)
    runs = r.json().get("workflow_runs", []) if r.status_code == 200 else []
    active = set()
    recent = {src: [] for src in SOURCES}
    for run in runs:
        title = run.get("display_title") or run.get("name") or ""
        m = re.search(r"\[([a-z_]+)\]", title)
        src = m.group(1) if m else None
        if run.get("status") in ("in_progress", "queued", "pending", "waiting", "requested"):
            if src:
                active.add(src)
        if src in recent and run.get("status") == "completed":
            recent[src].append(run.get("conclusion"))

    # release state for exhausted flags
    rel = s.get(base + "/releases/tags/kern-data-latest", timeout=30)
    exhausted = set()
    if rel.status_code == 200:
        rid = rel.json()["id"]
        assets = []
        page = 1
        while True:
            ar = s.get(base + "/releases/%s/assets?per_page=100&page=%d" % (rid, page), timeout=30)
            if ar.status_code != 200:
                break
            arr = ar.json()
            assets.extend(arr)
            if len(arr) < 100:
                break
            page += 1
        for a in assets:
            if a["name"].startswith("state-") and a["name"].endswith(".json"):
                src = a["name"][len("state-"):-len(".json")]
                if src not in SOURCES:
                    continue
                try:
                    rr = s.get(base + "/releases/assets/%s" % a["id"],
                               headers={"Accept": "application/octet-stream"}, timeout=30)
                    st = rr.json()
                    if st.get("exhausted"):
                        exhausted.add(src)
                except Exception:
                    pass

    dispatch = []
    for src in SOURCES:
        if src in active:
            print("skip %s: active" % src)
            continue
        if src in exhausted:
            print("skip %s: exhausted" % src)
            continue
        tail = recent[src][:3]
        if len(tail) >= 3 and all(x == "failure" for x in tail):
            print("skip %s: 3 consecutive failures" % src)
            continue
        dispatch.append(src)

    print("dispatching:", dispatch)
    payload = {
        "ref": "main",
        "inputs": {
            "source": "", "max_seconds": os.environ.get("MAX_SECONDS", "18000"),
            "run_tokens": os.environ.get("RUN_TOKENS", "60000000"),
            "shard_tokens": os.environ.get("SHARD_TOKENS", "25000000"),
            "reset_state": "false",
        },
    }
    for src in dispatch:
        payload["inputs"]["source"] = src
        r = s.post(base + "/actions/workflows/data_factory.yml/dispatches", json=payload, timeout=30)
        print("dispatch", src, r.status_code, r.text[:120])
    return 0


if __name__ == "__main__":
    sys.exit(main())

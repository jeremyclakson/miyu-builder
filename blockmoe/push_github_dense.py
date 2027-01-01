# -*- coding: utf-8 -*-
"""Inside OpenI: publish dense Kern checkpoints + eval artifacts to GitHub Release.

Rolling tag kern-dense-latest; each time a watched file's mtime changes the
old same-name asset is deleted and the new file uploaded. Small eval/log files
are published alongside the weights. Token: /tmp/code/kern/ghtok.txt (moved to
/tmp/.ghtok, chmod 600, never printed).
"""
import os
import shutil
import time

import requests

REPO = "jeremyclakson/miyu-builder"
TAG = "kern-dense-latest"
API = "https://api.github.com/repos/" + REPO
SRCS = [
    "/tmp/output/dense_ckpt.pt",
    "/tmp/output/dense_clean_ckpt.pt",
    "/tmp/output/dense_sft.pt",
    "/tmp/output/final_eval.txt",
    "/tmp/output/final_eval.json",
    "/tmp/output/final_metrics.json",
    "/tmp/output/clean_rail_stats.json",
    "/tmp/output/sft_history.json",
    "/tmp/output/dense.log",
    "/tmp/output/dense_clean.log",
    "/tmp/output/dense_sft.log",
]

if os.path.exists("/tmp/code/kern/ghtok.txt"):
    shutil.move("/tmp/code/kern/ghtok.txt", "/tmp/.ghtok")
    os.chmod("/tmp/.ghtok", 0o600)
TOK = open("/tmp/.ghtok", encoding="utf-8").read().strip()
H = {"Authorization": "Bearer " + TOK, "Accept": "application/vnd.github+json"}
last = {}


def ensure_release():
    rel = requests.get(API + "/releases/tags/" + TAG, headers=H, timeout=30)
    if rel.status_code == 404:
        rel = requests.post(API + "/releases", headers=H, json={
            "tag_name": TAG, "name": "Kern dense latest",
            "body": "Auto-published from OpenI Biren: self-owned dense LM checkpoints + eval artifacts",
        }, timeout=30)
    rel.raise_for_status()
    return rel.json()


def publish(path):
    name = os.path.basename(path)
    raw = open(path, "rb").read()
    try:
        import torch
        if name.endswith(".pt"):
            ck = torch.load(path, map_location="cpu", weights_only=False)
            step, held = ck.get("step"), ck.get("heldout")
            extra = "step %s held %s" % (step, held)
        else:
            extra = ""
    except Exception:
        extra = ""
    j = ensure_release()
    rid = j["id"]
    for a in j.get("assets", []):
        if a["name"] == name:
            requests.delete(API + "/releases/assets/" + str(a["id"]), headers=H, timeout=30)
    up = "https://uploads.github.com/repos/" + REPO + "/releases/%d/assets?name=%s" % (rid, name)
    r = requests.post(up, headers={**H, "Content-Type": "application/octet-stream"},
                      data=raw, timeout=600)
    print(time.strftime("%H:%M:%S", time.gmtime()), "UPLOAD", r.status_code, name,
          len(raw), "bytes", extra, flush=True)


while True:
    try:
        for p in SRCS:
            if os.path.exists(p):
                m = os.path.getmtime(p)
                if m > last.get(p, 0):
                    last[p] = m
                    publish(p)
    except Exception as e:
        print("ERR", str(e)[:160], flush=True)
    time.sleep(60)

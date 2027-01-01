# -*- coding: utf-8 -*-
"""Download final Kern artifacts from OpenI Jupyter Contents API (pinned TLS).

Usage:
  python pull_final.py kern/dense_clean_ckpt.pt=dense_clean_ckpt.pt \
                      kern/final_eval.txt=final_eval.txt ...
Files land in ./artifacts/ next to this script.
"""
import base64
import hashlib
import http.client
import json
import os
import socket
import ssl
import sys

IP, PORT, SNI = "101.69.200.162", 30443, "ingress.local"
PIN = "b756de19ba336852"
BASE = "/notebook_m21d5e4366fc4652b63d8eaef9b2bd1b_task0/api/contents/"
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


def fetch(remote):
    ctx = ssl._create_unverified_context()
    c = http.client.HTTPSConnection(IP, PORT, timeout=600, context=ctx)
    c.sock = ctx.wrap_socket(socket.create_connection((IP, PORT), 30),
                             server_hostname=SNI)
    fp = hashlib.sha256(c.sock.getpeercert(binary_form=True)).hexdigest()[:16]
    if fp != PIN:
        raise RuntimeError("pin mismatch " + fp)
    c.request("GET", BASE + remote + "?content=1")
    r = c.getresponse()
    data = r.read()
    c.close()
    if r.status != 200:
        raise RuntimeError("HTTP %d for %s" % (r.status, remote))
    j = json.loads(data.decode("utf-8"))
    if j.get("format") == "base64":
        return base64.b64decode(j["content"])
    return j.get("content", "").encode("utf-8")


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    for pair in sys.argv[1:]:
        remote, local = pair.split("=", 1)
        raw = fetch(remote)
        p = os.path.join(OUTDIR, local)
        with open(p, "wb") as f:
            f.write(raw)
        print("GOT", remote, "->", p, len(raw), "bytes", flush=True)

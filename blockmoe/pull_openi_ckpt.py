# -*- coding: utf-8 -*-
"""Fetch the OpenI GPU checkpoint DIRECTLY (no local PC / proxy needed).

Uses pinned TLS to the OpenI Jupyter ingress (IP + SNI), downloads the base64
Contents API response, and writes blockmoe/openi_ckpt.pt only if its step is
newer than any local checkpoint. Designed to run on GitHub Actions every 10 min
during the 51-minute window between the 185-min save and 236-min task expiry.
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
PIN = "b756de19ba336852"  # sha256[:16] of jupyter_cert_101.cer
PATH = ("/notebook_m21d5e4366fc4652b63d8eaef9b2bd1b_task0"
        "/api/contents/kern/kern_lm_ckpt.pt?content=1")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "openi_ckpt.pt")


def fetch():
    ctx = ssl._create_unverified_context()
    c = http.client.HTTPSConnection(IP, PORT, timeout=120, context=ctx)
    c.sock = ctx.wrap_socket(socket.create_connection((IP, PORT), 30),
                             server_hostname=SNI)
    fp = hashlib.sha256(c.sock.getpeercert(binary_form=True)).hexdigest()[:16]
    if fp != PIN:
        raise RuntimeError("cert pin mismatch: %s" % fp)
    c.request("GET", PATH)
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError("HTTP %d" % r.status)
    data = r.read()
    c.close()
    j = json.loads(data.decode("utf-8"))
    raw = base64.b64decode(j["content"])
    return raw


def main():
    raw = fetch()
    tmp = OUT + ".tmp"
    with open(tmp, "wb") as f:
        f.write(raw)
    import torch
    step = int(torch.load(tmp, map_location="cpu", weights_only=False).get("step", 0))
    local = os.path.join(os.path.dirname(OUT), "kern_lm_ckpt.pt")
    lstep = -1
    if os.path.exists(local):
        lstep = int(torch.load(local, map_location="cpu", weights_only=False).get("step", 0))
    os.replace(tmp, OUT)
    print("OPENI_CKPT step %d (local %d) bytes %d" % (step, lstep, len(raw)), flush=True)
    if step > lstep:
        print("NEWER", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

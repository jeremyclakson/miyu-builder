# -*- coding: utf-8 -*-
"""Local auto-handoff: pull OpenI brain checkpoint -> GitHub Release -> dispatch Actions.

No credentials printed. Runs on the local PC while it is on; if PC is shut down,
the handoff cannot fire (OpenI -> US Actions direct route times out).
"""
import base64
import hashlib
import http.client
import json
import os
import socket
import ssl
import subprocess
import time

IP, PORT, SNI = "101.69.200.162", 30443, "ingress.local"
PIN = "b756de19ba336852"
PATH = ("/notebook_m21d5e4366fc4652b63d8eaef9b2bd1b_task0"
        "/api/contents/kern/brain_ckpt.pt?content=1")
OUT = r"D:\model\jiansu\blockmoe\brain_ckpt.pt"
REPO = "jeremyclakson/miyu-builder"
TAG = "brain-ckpt-latest"


def fetch():
    ctx = ssl._create_unverified_context()
    c = http.client.HTTPSConnection(IP, PORT, timeout=180, context=ctx)
    c.sock = ctx.wrap_socket(socket.create_connection((IP, PORT), 30), server_hostname=SNI)
    if hashlib.sha256(c.sock.getpeercert(binary_form=True)).hexdigest()[:16] != PIN:
        raise RuntimeError("cert pin mismatch")
    c.request("GET", PATH)
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError("HTTP %d" % r.status)
    j = json.loads(r.read().decode("utf-8"))
    c.close()
    return base64.b64decode(j["content"])


def main():
    print("handoff watcher started", flush=True)
    last_step = -1
    for i in range(60):
        try:
            raw = fetch()
            tmp = OUT + ".tmp"
            with open(tmp, "wb") as f:
                f.write(raw)
            import torch
            ck = torch.load(tmp, map_location="cpu", weights_only=False)
            step = int(ck.get("step", 0))
            fact = ck.get("fact")
            if step > last_step:
                os.replace(tmp, OUT)
                last_step = step
                print("GOT step %d fact %s bytes %d" % (step, fact, len(raw)), flush=True)
                # publish to GitHub Release (delete old asset first)
                assets = subprocess.run(
                    ["gh", "release", "view", TAG, "-R", REPO, "--json", "assets"],
                    capture_output=True, text=True).stdout
                try:
                    for a in json.loads(assets).get("assets", []):
                        subprocess.run(["gh", "release", "delete-asset", TAG, a["name"],
                                        "-R", REPO, "-y"], capture_output=True)
                except Exception:
                    subprocess.run(["gh", "release", "create", TAG, "-R", REPO,
                                    "--title", "KernBrain checkpoint", "--notes", "resumable"],
                                   capture_output=True)
                r = subprocess.run(["gh", "release", "upload", TAG, OUT + "#brain_ckpt.pt",
                                    "-R", REPO, "--clobber"], capture_output=True, text=True)
                print("RELEASE", r.returncode, r.stderr[:120], flush=True)
                subprocess.run(["gh", "workflow", "run", "capability.yml", "-R", REPO],
                               capture_output=True, text=True)
                print("DISPATCHED capability.yml", flush=True)
            else:
                os.remove(tmp)
        except Exception as e:
            print("wait:", str(e)[:90], flush=True)
        time.sleep(300)
    print("handoff watcher done", flush=True)


if __name__ == "__main__":
    main()

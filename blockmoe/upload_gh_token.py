# -*- coding: utf-8 -*-
"""Send local gh CLI token to OpenI container as a private file (never printed)."""
import subprocess
import requests

BASE = "https://localhost:8443/notebook_m21d5e4366fc4652b63d8eaef9b2bd1b_task0/api/contents"
CA = r"D:\model\jiansu\certs\local_ca.pem"
tok = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=20).stdout.strip()
if not tok:
    raise SystemExit("no gh token")
s = requests.Session()
s.get(BASE.replace("/api/contents", "/lab"), verify=CA, timeout=20)
xsrf = s.cookies.get("_xsrf", "")
import urllib.parse
r = s.put(BASE + "/kern/ghtok.txt?_xsrf=" + urllib.parse.quote(xsrf),
          json={"type": "file", "format": "text", "content": tok},
          verify=CA, timeout=60)
print("token upload status", r.status_code)

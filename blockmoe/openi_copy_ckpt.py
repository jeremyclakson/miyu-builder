# -*- coding: utf-8 -*-
"""Inside OpenI: copy brain_ckpt.pt into Jupyter-visible /tmp/code/kern every 60s."""
import os
import shutil
import time

SRC = "/tmp/output/brain_ckpt.pt"
DST = "/tmp/code/kern/brain_ckpt.pt"
last = 0
while True:
    try:
        if os.path.exists(SRC):
            m = os.path.getmtime(SRC)
            if m > last:
                shutil.copyfile(SRC, DST)
                last = m
                print("COPIED", os.path.getsize(DST), flush=True)
    except Exception as e:
        print("ERR", str(e)[:80], flush=True)
    time.sleep(60)

# -*- coding: utf-8 -*-
"""Startup file for an OpenI job: report the real environment, then optionally
run a task. Keep it dependency-light (torch only)."""
import os
import sys

import torch

print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    try:
        p = torch.cuda.get_device_properties(0)
        print("vram GB", round(p.total_memory / 1e9, 1), "cuda cores", getattr(p, "multi_processor_count", "?"))
    except Exception as e:
        print("props err", e)
print("cpu count", os.cpu_count())
try:
    print("ram GB", round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1))
except Exception:
    pass
print("cwd", os.getcwd())

# optional task: KERN_TASK=serve|train
task = os.environ.get("KERN_TASK", "")
if task == "serve":
    os.execv(sys.executable, [sys.executable, "blockmoe/serve.py"])
elif task == "train":
    os.execv(sys.executable, [sys.executable, "blockmoe/train.py", "--smoke"])

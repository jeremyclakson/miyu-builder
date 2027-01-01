# -*- coding: utf-8 -*-
"""容器内火车模式单行覆盖监视器(不换行、不累积、中文)。

用法: cd /tmp/code/kern && python -u watch_kern.py     Ctrl+C 退出
"""
import os
import re
import signal
import subprocess
import sys
import time

LOCK = "/tmp/watch_kern.lock"
signal.signal(signal.SIGINT, lambda *_: os._exit(0))
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))


def single_instance():
    try:
        old = int(open(LOCK).read().strip())
        cmd = open("/proc/%d/cmdline" % old, "rb").read().decode("utf-8", "replace")
        if "watch_kern.py" in cmd:
            os.kill(old, signal.SIGTERM)
    except Exception:
        pass
    with open(LOCK, "w") as f:
        f.write(str(os.getpid()))


LOG = "/tmp/output/stream.log"
RAIL = "/tmp/code/kern/tokens.bin"
SEQ = 192


def gpu():
    try:
        s = subprocess.run("brsmi", shell=True, executable="/bin/bash",
                           capture_output=True, text=True, timeout=3).stdout
        s = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", s)
        for l in s.splitlines():
            if "P0" in l and "|" in l:
                p = [x.strip() for x in l.split("|")]
                if len(p) >= 5:
                    q = p[1].split()
                    pwr = q[2].rstrip("W") if len(q) > 2 else "?"
                    util = p[3].split()[0].rstrip("%") if p[3].split() else "?"
                    mem = round(float(p[2].split()[0].replace("MiB", "")) / 1024, 1)
                    return "%s%% %sW %.1fG" % (util, pwr, mem)
    except Exception:
        pass
    return "---"


def status():
    try:
        lines = [l.strip() for l in open(LOG, encoding="utf-8", errors="replace")
                 if l.strip().startswith("step ")]
        if not lines:
            return "等待步进", 0
        p = lines[-1].split()
        # step 124000 loss 2.9483 heldout 3.3643 pos 1846144/9032820 unseen 7186676 | 109381 tok/s
        k = round(int(p[-3]) / 1000) if len(p) > 3 and p[-3].isdigit() else "?"
        u = int(p[p.index("unseen") + 1]) if "unseen" in p else 0
        return "步%s held%s %sk/s" % (p[1], p[5], k), u
    except Exception:
        return "无日志", 0


def main():
    single_instance()
    last = "---"
    try:
        while True:
            g = gpu()
            if g != "---":
                last = g
            sz = os.path.getsize(RAIL) // 2 // (SEQ + 1) if os.path.exists(RAIL) else 0
            st, unseen = status()
            line = "[%s] %s | %s | 轨%.1fB词 前方未训%.1fM窗" % (
                time.strftime("%H:%M", time.gmtime()), last, st,
                sz * (SEQ + 1) / 1e9, unseen / 1e6)
            sys.stdout.write("\r\033[K" + line[:90])
            sys.stdout.flush()
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n退出", flush=True)


if __name__ == "__main__":
    main()

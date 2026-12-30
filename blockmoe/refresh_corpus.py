# -*- coding: utf-8 -*-
"""Inside OpenI: periodically fold newly harvested text into training corpus
and restart kern_lm.py from the latest checkpoint (optimizer preserved).

Order: STOP training -> append unique docs -> restart. Never append while the
training process is reading the corpus (avoids torn JSON lines).
"""
import hashlib
import json
import os
import subprocess
import time

HERE = "/tmp/code/kern"
MAIN = os.path.join(HERE, "clean_lang_v2.jsonl")
NEW = "/tmp/output/bulk_cc_2.jsonl"
CKPT = "/tmp/output/kern_lm_ckpt.pt"
LOG = "/tmp/output/lang_v2.log"
seen = set()
if os.path.exists(MAIN):
    for l in open(MAIN, encoding="utf-8", errors="replace"):
        try:
            seen.add(hashlib.sha1(json.loads(l)["text"][:300].encode()).digest())
        except Exception:
            pass
last_size = 0
print("REFRESH_READY seen", len(seen), flush=True)


def launch():
    args = ["setsid", "nohup", "python", "-u", "kern_lm.py",
            "--device", "privateuseone", "--data", "clean_lang_v2.jsonl",
            "--d", "256", "--ff", "512", "--blocks", "192", "--seq", "192",
            "--batch", "96", "--steps", "2000000", "--lr", "2e-3",
            "--log-every", "500", "--max-seconds", "8500",
            "--save-every-seconds", "600",
            "--resume", "/tmp/output/kern_lm_ckpt.pt",
            "--ckpt", "/tmp/output/kern_lm_ckpt.pt"]
    with open(LOG, "w", encoding="utf-8") as fo:
        subprocess.Popen(args, cwd=HERE, start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=fo,
                         stderr=subprocess.STDOUT)
    print("LAUNCHED batch 96", flush=True)


while True:
    try:
        if not os.path.exists(NEW):
            raise RuntimeError("no new file")
        sz = os.path.getsize(NEW)
        if sz <= last_size + 5_000_000:
            raise RuntimeError("too little new data")
        subprocess.run(["pkill", "-f", "^python -u kern_lm.py"], check=False)
        time.sleep(4)
        # repair possible torn last line from earlier concurrent append
        with open(MAIN, "rb+") as fr:
            fr.seek(0, os.SEEK_END)
            end = fr.tell()
            if end > 0:
                fr.seek(end - 1)
                if fr.read(1) != b"\n":
                    fr.seek(0)
                    pos = 0
                    while True:
                        chunk = fr.read(1 << 20)
                        if not chunk:
                            break
                        idx = chunk.rfind(b"\n")
                        if idx >= 0:
                            pos += idx + 1
                    fr.truncate(pos)
        added = 0
        with open(MAIN, "a", encoding="utf-8") as fout, \
             open(NEW, "r", encoding="utf-8", errors="replace") as fin:
            for l in fin:
                try:
                    t = json.loads(l)["text"]
                except Exception:
                    continue
                if len(t) < 180:
                    continue
                h = hashlib.sha1(t[:300].encode()).digest()
                if h in seen:
                    continue
                seen.add(h)
                fout.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                added += 1
        last_size = sz
        print("FOLDED", added, "docs -> total", len(seen), flush=True)
        if added >= 500 and os.path.exists(CKPT):
            launch()
    except Exception as e:
        print("WAIT:", str(e)[:100], flush=True)
    time.sleep(1200)

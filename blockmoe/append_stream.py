# -*- coding: utf-8 -*-
"""Append newly harvested text to the training rail (tokens.bin) as uint16.

Training (kern_stream.py) remaps the file automatically and moves its cursor
forward onto fresh tokens -- never restarts, never re-reads old tokens.
"""
import array
import concurrent.futures
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/tmp/code/kern")
from kern_lm import _enc_chunk  # noqa
from tok_util import special_id

TOK = "/tmp/code/kern/kern_tok.json"
RAIL = "/tmp/code/kern/tokens.bin"
SRC = "/tmp/output/bulk_cc_4.jsonl"
OFF = "/tmp/output/cc4_offset.txt"
EOS = special_id(TOK, "[EOS]")


def main():
    offset = int(open(OFF).read().strip()) if os.path.exists(OFF) else 0
    print("APPEND_STREAM ready, offset", offset, "rail", os.path.getsize(RAIL) // 2, "tokens", flush=True)
    while True:
        time.sleep(60)
        try:
            if not os.path.exists(SRC):
                continue
            with open(SRC, "r", encoding="utf-8", errors="replace") as f:
                f.seek(offset)
                lines = f.readlines()
                new_off = f.tell()
            if not lines:
                continue
            chunks = [lines[i:i + 2000] for i in range(0, len(lines), 2000)]
            raw = array.array("I")
            ctx = mp.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=12, mp_context=ctx) as ex:
                for ids in ex.map(_enc_chunk, [(TOK, c) for c in chunks]):
                    if len(ids) > 40:
                        raw.extend(ids)
                        raw.append(EOS)
            with open(RAIL, "ab") as f:
                f.write(np.asarray(raw, dtype=np.uint16).tobytes())
            offset = new_off
            open(OFF, "w").write(str(new_off))
            print("APPENDED", len(raw), "tokens -> rail now", os.path.getsize(RAIL) // 2, flush=True)
        except Exception as e:
            print("ERR", str(e)[:120], flush=True)


if __name__ == "__main__":
    main()

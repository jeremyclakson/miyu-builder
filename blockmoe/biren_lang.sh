#!/bin/bash
# Stage 1 basic-language pretraining on OpenI Biren GPU (native privateuseone).
# Run inside the OpenI notebook terminal: bash /tmp/code/kern/biren_lang.sh
set -euo pipefail
cd /tmp/code/kern
[ -f kern_tok.json ] || python train_bpe.py
RES=""
[ -f /tmp/output/kern_lm_ckpt.pt ] && RES="--resume /tmp/output/kern_lm_ckpt.pt"
python -u kern_lm.py --device privateuseone --data clean_lang.jsonl \
  --d 256 --ff 512 --blocks 192 --seq 192 --batch 32 \
  --steps 20000 --lr 1e-3 --log-every 100 --max-seconds 9000 \
  --save-every-seconds 600 $RES --ckpt /tmp/output/kern_lm_ckpt.pt 2>&1 | tee /tmp/output/lang_biren.log

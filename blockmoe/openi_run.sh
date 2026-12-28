#!/usr/bin/env bash
# OpenI 启智 community free-GPU entrypoint for Kern TRUE pretraining.
# Run inside an OpenI training container with NVIDIA GPU (or set DEVICE=npu).
set -euo pipefail
cd "$(dirname "$0")"

pip install --quiet "torch" "tokenizers==0.23.3" requests || true
DEVICE="${DEVICE:-cuda}"
AMP="${AMP:---amp}"
MAX_SEC="${MAX_SEC:-10200}"     # ~2h50m, fits a 3h/day free quota
BATCH="${BATCH:-32}"

# Build clean continuous text from the public corpus committed in the repo.
[ -s clean_text.jsonl ] || python clean_corpus.py
[ -f kern_tok.json ] || python train_bpe.py

RES=""
[ -f kern_lm_ckpt.pt ] && RES="--resume kern_lm_ckpt.pt"

python -u kern_lm.py --device "$DEVICE" $AMP \
  --d 256 --ff 512 --blocks 192 --seq 256 --batch "$BATCH" \
  --steps 20000 --lr 3e-3 --log-every 100 --max-seconds "$MAX_SEC" \
  $RES --ckpt kern_lm_ckpt.pt 2>&1 | tee openi_train.log

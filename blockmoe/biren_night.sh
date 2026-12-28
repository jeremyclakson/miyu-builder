#!/bin/bash
# Nightly 3h TRUE pretraining on our Biren BI-V100 32GB (privateuseone/supa).
# Resumes from kern_lm_ckpt.pt (CPU tensors, compatible with Actions CPU chain).
set -euo pipefail
cd "$(dirname "$0")"

SDK=/usr/local/birensupa/sdk/1.9.0.0.rc1
export LD_LIBRARY_PATH=$(find /usr/local/birensupa -name '*.so*' -printf '%h\n' 2>/dev/null | sort -u | tr '\n' ':')$LD_LIBRARY_PATH
export PYTHONPATH=$SDK/sulib/lib:$PYTHONPATH
export PATH=$SDK/brcc/bin:$PATH

[ -s clean_text.jsonl ] || python clean_corpus.py
[ -f kern_tok.json ] || python train_bpe.py
RES=""
[ -f kern_lm_ckpt.pt ] && RES="--resume kern_lm_ckpt.pt"

# 10200s = 2h50m; seq<=192 / batch<=32 is the measured fast region on BI-V100.
python -u kern_lm.py --device privateuseone \
  --d 256 --ff 512 --blocks 192 --seq 192 --batch 32 \
  --steps 20000 --lr 3e-3 --log-every 100 --max-seconds "${MAX_SEC:-10200}" \
  $RES --ckpt kern_lm_ckpt.pt 2>&1 | tee biren_night.log

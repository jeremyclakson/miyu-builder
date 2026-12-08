# BlockMoE

Disk-backed block-sparse model: a shared backbone plus a pool of small expert
blocks that are loaded on demand. This is the "many small experts + only load
tens of MB + train one piece at a time" architecture, implemented honestly and
measured.

## Components

| file | purpose |
|---|---|
| `bsmodel.py` | `BlockMoE` (backbone + routed blocks), `BlockStore` (disk blocks, LRU, int8) |
| `data_gen.py` | multi-domain data from the Nvidia API (35 rpm token bucket, key from env) |
| `train.py` | joint phase -> per-block phase -> multi-domain router alignment; resumable |

## How it works

- **Parameter pool on disk**: each block is its own `.pt` file. `BlockStore`
  keeps a bounded LRU resident set; the rest stay on disk.
- **Sequence-level routing**: a small router pools the backbone state and picks
  top-k blocks for the whole sequence. (Per-token linear routing was measured to
  be unable to separate domains: accuracy ~ chance.)
- **Train one block at a time**: freeze backbone and other blocks, train one
  block on its domain, save it. Then align the shared router on all domains at
  once (sequential router training overwrites earlier domains).
- **int8 storage**: ~4x smaller blocks, dequantized on load (measured 3.96x,
  0.75% relative output drift).
- **Resumable**: checkpoint = model + optimizer + step, carried between
  GitHub Actions jobs via artifacts. Incompatible configs restart cleanly.

## Measured (CPU, reproducible)

Smoke, 4 blocks, 142k params: routing 1.0, forgetting all negative.

Scaled smoke, 8 blocks, d=128, 2.14M params, 1.06 MB/block: routing 1.0,
forgetting ~0 (two domains +0.007/+0.004, rest negative).

Nvidia real data (6 domains, kimi-k3.1-pro), 6 blocks, d=128, 1.63M params,
1.06 MB/block, cloud CPU 32 min: routing 1.0 on all 6 domains, forgetting 5/6
negative (worst +0.019). Checkpoint (with optimizer) 19.6 MB.

Resume is cross-run: the workflow pulls the latest `blockmoe-ckpt` artifact with
`gh run download`, so a 6h job can be chained.

## Honest boundaries

- Character-level tokenizer; small corpus; no general free-text claim.
- Sparse activation means *effective* capacity tracks the activated blocks, not
  the total pool size. "Total params B" is not "ability B".
- Reaching a frontier model's ability needs frontier-scale compute; CPU training
  cannot close that gap. This architecture is about memory/serving efficiency
  and incremental training, not about beating that limit.
- No heldout data is uploaded; API key lives only in a GitHub secret.

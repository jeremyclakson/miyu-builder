# Kern 预训练主链（GitHub Actions，连续 24h 自链）

## 目标与边界

- 用自有的 `kern-data-latest` 数据（1.97B tokens，见 `DATA_FACTORY.md`）从零/自有基线继续训练自有语言模型。
- 完全自有：自有 8192 BPE tokenizer（`kern_tok.json`）、自有 Transformer 权重、自有 LM head；**不下载/不使用任何开源基座权重，不调用 API，不做蒸馏**。
- 训练在 GitHub Actions 上执行，不在本机训练；本机只做代码检查和小型离线单测。
- 只报实测数字：每个 6h 块的 token/s、heldout CE、吞吐、保存的 step 都以日志和 Release 状态文件为准。

## 入口

- `blockmoe/kern_pretrain.py`：训练器（流式读取 Release 分片 → 在线分词 → 训练 → 断点/状态上传）
- `.github/workflows/pretrain.yml`：6h Actions job，结束自动 dispatch 下一块；`PRETRAIN_CHAIN=off` 可停止自链
- 状态：Release `kern-pretrain-latest` 的 `pretrain-status.json`
- 权重：Release `kern-pretrain-latest` 的 `kern_pretrain_stepNNNNNNNN.pt`（只保留最新一份）
- 种子：首次运行从 `kern-dense-latest` 的 `dense_ckpt.pt`（自有 13.9M 基线，old step 30660）加载模型权重；之后只加载自己的最新 checkpoint（含 optimizer、step、per-source cursor）

## 模型

与既有 dense 基线同结构、同权重名，便于复用自有种子：

- Dense causal decoder Transformer：`d=384, layers=6, heads=6, ff=1536, seq=192, vocab=8192`
- 参数量：**13.867M**；tied embedding/head；learned positional embedding
- loss：全 token next-token cross entropy（无 prompt mask）
- 优化器：AdamW（lr=3e-4，warmup 300 steps，cosine 按 2B token 预算衰减，wd=0.1，grad clip 1.0）

## 数据与隔离

- 直接在线读取 `kern-data-latest` 的 `.jsonl.gz` 文本分片（不落地本机；Actions 按需下载）
- 混合比例（按窗口采样）：fineweb_edu 25%、openwebtext 12%、wikipedia 15%、finemath 8%、code 15%、books 8%、pubmed 14%、qa 3%
- 物理隔离 holdout：每个多分片来源的**最后一个分片**不参与训练，只做 heldout eval：
  - `fineweb_edu-00026 / openwebtext-00012 / wikipedia-00016 / finemath-00009 / code-00016 / books-00008 / pubmed-00016`
  - 共 224 个固定窗口（每源 32 个窗口 × 193 tokens）
- 每个来源有独立文档游标（shard index + line count）随 checkpoint 保存；断点续训不会从头重复已读文档
- 每个来源本地 shuffle 窗口缓冲（128 窗口）后再按比例混合

## 断点与自链

- 每 1800s 及结束时保存：模型权重 + AdamW 状态 + step + tokens_seen + 各源 cursor + 每源 token 计数 + seed provenance
- checkpoint 先以带 step 的新文件名上传成功，再删除旧文件（防止上传中断丢最新权重）
- 每个 job `max_seconds=19800`（5.5h），workflow job timeout 6h；正常结束后若未达 token 目标、未失败 3 次、未出现 STOP，则自动 dispatch 下一块
- 停止方式：把仓库变量 `PRETRAIN_CHAIN` 设为 `off`，或提交 `blockmoe/PRETRAIN_STOP` / `blockmoe/STOP`
- 兜底看门狗：`.github/workflows/pretrain_watchdog.yml` 在 pretrain workflow `completed`（`workflow_run` 事件）以及每 30 分钟 cron 时检查；若 `pretrain.yml` 没有 in_progress/queued/waiting/pending 的运行且未停链、最近 3 个 completed run 不是全失败，就自动 dispatch 下一块。workflow_run 提供完成即恢复，cron 提供兜底；在检查前 sleep 15s 让正常自链先创建下一块。已用 workflow_dispatch 实测：active=1 时正确跳过，不重复启动。注意：截至 13:55 UTC 尚未看到该 workflow 的 schedule 运行（同 repo 的 data_watchdog schedule 只在 10:28 UTC 出现过一次），因此不能只依赖 cron；workflow_run 是更可靠的事件兜底。本机 OpenCode 定时检查关机后不会运行，与 GitHub watchdog 无关。

## 实测 smoke（2027-01-02 04:08–04:10 UTC，run 53246213250）

- seed 加载成功：`loaded seed weights: old_step=30660 (fresh optimizer/data cursor)`
- 初始 heldout CE **5.3356**（ppl 207.6），各源：books 6.164 / code 4.797 / finemath 5.434 / fineweb_edu 5.230 / openwebtext 5.453 / pubmed 5.020 / wikipedia 5.250
- 2 步训练：tokens_seen=6144，最后 loss=4.9579；heldout CE 5.3356 → 5.3117
- 端到端 smoke 51.2s（含 seed 69MB + 数据分片/7 个 holdout 分片下载、初始+final eval、fact/生成样本、167MB checkpoint 与 status 上传）；2 步训练自身远快于此
- checkpoint 上传成功：`kern_pretrain_step00000002.pt` 167,377,787 bytes；status 上传成功

## 线程/利用率微基准（2027-01-02 08:31–09:01 UTC，Actions 独立 runner，合成 batch 16×192）

- 同一个 GitHub Actions repo 的 `ubuntu-latest` 硬件不固定；4 次采样 CPU 不同，纯 step 速度差异很大：
  - Intel Xeon 6975P-C：1 线程 1676 / 2 线程 3105 / 3 线程 2563 / 4 线程 **3238 tok/s**（中位）
  - AMD EPYC 9V74：1 线程 975 / 2 线程 **1858** / 3 线程 1799 / 4 线程 1601 tok/s
  - AMD EPYC 9V45：1 线程 896 / 2 线程 **1692** / 3 线程 1645 / 4 线程 1481 tok/s
  - AMD EPYC 7763：1 线程 852 / 2 线程 **1614** / 3 线程 1436 / 4 线程 1308 tok/s
- 结论：AMD EPYC runner 上 4 vCPU 是 2 物理核 + SMT，4 线程比 2 线程慢 12–19%；Intel 上 2 线程只慢约 4%、4 线程最快。已给 `kern_pretrain.py` 加 `--threads`（默认 0 自动：CPU 名含 AMD 且 >=2 核用 2 线程，否则用 `cpu_count()`），并在启动日志/status/result 记录 `cpu`、`threads` 和 `timing_s`（data/train/eval/save/status 分项）。
- 其他实测（AMD 环境）：`torch.autocast(bfloat16)` 约 55 tok/s（EPYC 无 AVX512-BF16/AMX，软件仿真，禁用）；fused AdamW、batch 8/16/32/64 无明显提升；`torch.compile` 纯 step 约 +3.5%，但首次编译耗时数分钟且改动风险大，暂不采用；224 个 holdout 窗口 forward-only eval 约 10s（折合每 200 步约 3% 开销）。
- timing 实测（第二块，Intel Xeon Platinum 8573C，4 线程）：累计 elapsed 13,775s 中 train 13,174.2s（95.6%）、eval 306.0s（2.2%，约每 200 步一次）、status 上传 133.9s（1.0%）、save/upload 102.1s（0.7%）、data 43.7s（0.3%）；纯训练 step 吞吐约 2891 tok/s，端到端 2765 tok/s。剩余可优化空间主要是监控类开销（约 4.4%）；可把 status 120s→300s、eval 200→400/500 步、save 1800→3600s，但会牺牲监控分辨率和故障恢复粒度，暂不改。

## 第一个 5.5h 块实测（run 53248578234，2027-01-02 04:31:42–10:02:48 UTC，已成功完成）

- 结果：`stop_reason=time`、`exhausted=false`、elapsed 19,825.8s（5.508h），step **11501**，tokens_seen **35,331,072**（本块 35,324,928），端到端 **1781.8 tok/s**；最终 loss 3.8405，heldout CE **3.9653** / ppl **52.735**（起点 5.3356 / 207.6）
- 最终分源 holdout CE：fineweb_edu 4.276 / openwebtext 4.404 / wikipedia 4.385 / finemath 4.740 / code 2.130 / books 4.271 / pubmed 3.551
- 最终 checkpoint：`kern_pretrain_step00011501.pt`（167,377,915 bytes，10:02:47Z 上传并替换旧文件）；每约 30min 一次 SAVED+upload，SAVED→published 约 6–18s
- 自动续链验证：10:02:52Z workflow 自动 dispatch 下一块，新 run `53282004072` 于 10:02:52Z 启动、使用 main 最新代码（head 6e972e2e，含 `cpu=`/`threads=`/`timing_s`）；`PRETRAIN_CHAIN=on`。
- 注意：该块日志显示 04:32:30 initial eval 5.3117 → 10:02:30 final eval 3.9653；期间 FACT 在 2–4/12 波动，生成样本仍不连贯（如 Water boils at → 重复/跑题），只说明 CE 在下降，不代表通用能力。

## 第二块运行现状（2027-01-02 13:53 UTC 实测）

- 当前 run `53282004072`：in_progress，2027-01-02 10:02:52Z 启动；CPU=Intel Xeon Platinum 8573C，threads=4（非 AMD，走 4 线程策略）
- status：step **23900**，tokens_seen **73,420,800**（本块 38,089,728；累计从 2 步 smoke 之后的新 token），本轮端到端 **2765.1 tok/s**（13,775s）
- loss 3.9717，lr 2.999e-4；heldout CE **3.7860** / ppl **44.081**（较第一块末 3.9653 继续下降）
- 分源 holdout CE：fineweb_edu 4.1017 / openwebtext 4.2407 / wikipedia 4.1680 / finemath 4.5778 / code 1.9989 / books 4.0562 / pubmed 3.3590
- FACT 4/12（仅 NLL 候选跟踪，不当作能力）；checkpoint 最新 `kern_pretrain_step00022851.pt`（13:34:08Z，167,377,915 bytes）
- 按本块 2765 tok/s 粗算约 239M tokens/天；1.97B 全量约 8–9 天连续跑完（实际随 runner CPU/队列波动）
- 已修复的关键 bug（写在此防止重犯）：
  1. `SourceStream._fill_pool` 曾关闭 gzip 句柄导致每次 refill 从 shard 第 0 行重读（数据重复/游标错乱）；已保留句柄跨 refill，单元测试验证顺序推进与 resume_line。
  2. heldout eval target dtype int32 报错；已转 long。
  3. `last_eval` 变量名被步数标记覆盖导致初始 eval 崩溃；已拆成 `last_eval_state` / `last_eval_step`。
  4. 自链失败计数会把历史失败算进来；workflow 已改为：当前成功（result 文件存在）直接续链，只有当前失败且前 2 个 completed run 也失败才停。旧调试失败 run 已通过 API 删除，避免污染连续计数。
- 运维：设置仓库变量 `PRETRAIN_CHAIN=off` 可停止后续链；提交 `blockmoe/PRETRAIN_STOP` 或 `blockmoe/STOP` 也会停链。监控读 Release `kern-pretrain-latest` 的 `pretrain-status.json`（本地临时脚本 `C:\Users\ASUS\AppData\Local\Temp\opencode\check_status_latest.py`）。
- 现状边界：这是 13.9M 小模型从自有 30,660 步基线继续在新 1.97B 语料上训练；目前只证明了 loss/holdout CE 下降，生成样本仍不连贯，不能宣称通用能力已达成。

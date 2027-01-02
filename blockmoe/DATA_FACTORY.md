# Data Factory: 24h 训练材料流水线

> 目标：在 GitHub Actions 上持续采集/清洗/去重/分词计数公开免费真实材料，落到滚动 GitHub Release；
> 训练端不再缺材料。无付费 API、无 LLM 生成/蒸馏数据、无开源模型权重。

## 1. 材料源（全部公开免费）

| source | 来源 |  modality / 用途 | 入口 |
|---|---|---|---|
| `fineweb_edu` | HuggingFaceFW/fineweb-edu `sample/10BT` | 高质量英文网页 | hf-mirror parquet |
| `openwebtext` | Skylion007/openwebtext `plain_text` | 通用英文网页 | hf-mirror parquet |
| `wikipedia` | wikimedia/wikipedia `20231101.en` | 百科知识 | hf-mirror parquet (41 shards) |
| `finemath` | HuggingFaceTB/finemath `finemath-4plus` | 数学/推理文本 | hf-mirror parquet (64 shards) |
| `code` | codeparrot/codeparrot-clean | 源代码 | hf-mirror json.gz (56 files) |
| `books` | Project Gutenberg catalog (English Text#) | 长文/文学/历史 | gutenberg.org txt |
| `pubmed` | NCBI PubMed baseline (1334 xml.gz) | 生物医学标题+摘要 | ftp.ncbi.nlm.nih.gov |
| `qa` | SQuAD train、PubMedQA labeled train、GSM8K train | 真实人工 QA / 指令格式 | hf-mirror parquet |

不纳入：任何 LLM 输出/蒸馏数据、需付费或私有数据、评测 heldout（单独隔离，绝不写入 Release）。
注意：各上游数据集本身的许可/条款归原发布方；本流水线只做研究与本地自用，来源与 hash 全部记账。

## 2. 产物（Release `kern-data-latest`）

- `shard-<source>-<seq>.jsonl.gz`：清洗后的文本分片。每行 JSON：
  - 普通源：`{"text": "...", "src": "<source>", "id": "<provenance id>"}`
  - `qa` 源额外带 `prompt`、`answer`，同时 `text` 为拼接文本。
  - 文本已按源过滤；**不是 token 文件**，训练时可流式读取并用 `kern_tok.json` 分词（CPU 实测 >20万 tok/s，可忽略）。
- `manifest-<source>-<seq>.json`：doc 数、精确 BPE token 数（含每文档 1 个 EOS）、字符数、压缩字节、sha256、耗时、过滤配置。
- `state-<source>.json`：断点游标、累计统计、`exhausted` 标记、已产分片列表；用于跨 6h job 续跑与去重。
- 每源独立并发组 `data-factory-<source>`；6h job 内默认 `max_seconds=18000`，结束前上传并派发下一 job；
  连续失败由 `data_watchdog.yml` 每小时补链（连续 3 次失败暂停）。
- 总开关：仓库 Actions variable `DATA_FACTORY_CHAIN=off` 停止链与 watchdog 补链。

## 3. 过滤与去重

- 英文严格过滤（沿用干净 rail）：len≥180、letters≥100、ASCII 字母占字母≥0.97、字母密度≥0.55、停用词≥4 且密度≥4/1000。
- 数学：ASCII≥0.93、字母密度≥0.22、至少含数字/数学符号、停用词≥2。
- 代码：长度 200–250k、ASCII 可打印≥0.90、≥6 行、拒绝 minified 长行、非空白字符≥120。
- PubMed：标题+摘要，放宽 ASCII 0.93、停用词≥2。
- 每个分片内按文本前 300 字符 MD5 去重；跨分片/跨源全局去重暂未做（上游 FineWeb/OWT 本身已去重；后续可加全局 hash 账本）。
- token 计数：`kern_tok.json` 编码长度 + 1（EOS），与干净 rail 口径一致。

## 4. 运行方式

```bash
# 手动 smoke（本地）
python blockmoe/data_factory.py --source books --run-tokens 60000 --shard-tokens 25000 \
  --max-seconds 60 --workdir /tmp/kern_data --local-out /tmp/df_out

# Actions 全量链（每个源由 watchdog/手动 dispatch 启动）
gh workflow run data_factory.yml -f source=fineweb_edu -f max_seconds=18000 \
  -f run_tokens=60000000 -f shard_tokens=25000000
```

watchdog 每小时检查每个源是否 active/queued、是否 exhausted、是否连续 3 次失败，缺链则补发。

## 5. 实测记录（只写真实数字）

首次 Actions smoke（每源 `run_tokens=1.5M`、`shard_tokens=0.8M`，https://github.com/jeremyclakson/miyu-builder/actions run 5323887xxxx，2027-01-02 02:57 UTC）：

| source | tokens | docs | rows | drop_filter | drop_dup | elapsed_s | tok/s (端到端含上传) | 分片实测 tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fineweb_edu | 1,501,244 | 1,120 | 1,121 | 1 | 0 | 15.7 | 95,845 | 133k–857k |
| openwebtext | 1,502,109 | 1,056 | 1,062 | 5 | 1 | 11.9 | 125,702 | 274k–522k |
| wikipedia | 1,509,214 | 165 | 167 | 2 | 0 | 13.9 | 108,961 | 261k–536k |
| finemath | 1,502,371 | 817 | 866 | 47 | 2 | 11.3 | 132,645 | 378k–784k |
| code | 1,501,424 | 350 | 356 | 2 | 4 | 11.2 | 134,034 | 363k–1.22M |
| books | 1,529,304 | 11 | 11 | 0 | 0 | 16.0 | 95,861 | 102k–270k |
| pubmed | 1,500,312 | 4,542 | 8,441 | 3,899 | 0 | 11.3 | 132,943 | 388k–566k |
| qa (旧去重 bug) | 1,500,048 | 8,646 | 30,716 | 0 | 22,070 | 11.4 | 131,053 | 369k–707k |

- 结论：**数据生产不是瓶颈**。Actions runner 上每源端到端约 10 万 tok/s（速度受 GitHub Release 上传与启动开销影响，单分片处理 26万–122万 tok/s）。
- QA smoke 发现首段 300 字符去重会把同 context 不同问题误删（drop_dup=22,070），已改为 QA 用全文 hash 去重；`qa` state 已重置重跑。
- 8 源 smoke 后累计已入库 10.5M tokens / 15,651 docs / 11.6 MB（14 个 shard，Release `kern-data-latest`，2027-01-02 03:00 UTC 报告）。
- 生产目标（每源累计 token 上限，达到即 `exhausted` 停链）：fineweb_edu 500M、openwebtext 250M、wikipedia 300M、finemath 150M、code 300M、books 150M、pubmed 300M、qa 全量（约 20M）→ 合计约 **1.97B tokens**；按约 1.3 bytes/token 预计 Release 约 2.5 GB。
- 生产默认：`run_tokens=60M/job`、`shard_tokens=25M`、`max_seconds=18000`；每源一个并发锁，完成后链下一 job；全部达成目标后自动停止并由 watchdog 保持停止。
- 训练端下一步：直接按源下载 shard → 流式 tokenize → 训练/多路复用资产；本流水线只负责真实材料供给与账本。

### 5.1 首次全量结果（2027-01-02 03:00–03:24 UTC，约 24 分钟）

全部 8 源达成目标并 `exhausted=true` 自动停链；Release `kern-data-latest` 共 **230 个资产**（111 shard + 111 manifest + 8 state），总计 **2,237,961,575 bytes（2.24 GB）**：

| source | tokens | docs | shards | MB | 最终 cursor | 备注 |
|---|---:|---:|---:|---:|---|---|
| fineweb_edu | 500,001,938 | 382,132 | 27 | 703.7 | file 0 row 383,689 | 首个 parquet 的一部分（到目标停） |
| openwebtext | 250,003,637 | 176,301 | 13 | 339.9 | file 1 row 77,289 | 前 2 个 parquet 的一部分 |
| wikipedia | 300,004,352 | 230,419 | 17 | 386.4 | file 1 row 83,497 | 前 2 个 parquet 的一部分 |
| finemath | 150,001,055 | 82,888 | 10 | 144.6 | file 0 row 87,390 | 首个 parquet 的一部分 |
| code | 300,012,292 | 62,820 | 17 | 145.2 | file 0 line 70,740 | CodeParrot 首个 json.gz 的一部分 |
| books | 150,118,804 | 812 | 9 | 155.4 | idx 833 / 62013 | 前 833 本英文 Gutenberg 书 |
| pubmed | 300,000,255 | 965,895 | 17 | 349.8 | file 61 doc 2,800 | 前 62 个 baseline xml.gz 一部分 |
| qa | 22,269,027 | 95,980 | 1 | 12.8 | task 3 / 0 | SQuAD train + PubMedQA labeled train + GSM8K train |
| **TOTAL** | **1,972,411,360** | **1,997,247** | **111** | **2237.8** | | 全部 exhausted |

- 端到端生产速度：约 1.97B tokens / 24 min ≈ **1.37M tokens/s（8 源并行合计，含下载/过滤/分词/上传/链式启动与串行排队）**。
- 去重/质量注意：去重仅在单个 shard 内（文本前缀 MD5；QA 用全文 MD5），跨 shard/跨源未做全局去重；各源内容为对应游标之前的部分（不是全量源），若需全量/更均匀覆盖可提高 `target_tokens` 并加文件步进采样。
- 评测隔离：qa 只取 train split；SQuAD validation、PubMedQA test、GSM8K test 等未进入 Release。最终评测集/holdout 仍必须保持物理隔离。
- 扩量方法：改 `SOURCES[src]["target_tokens"]` 后重新 dispatch 该源即可从 cursor 续跑（target 型 exhausted 会自动恢复）；或 `reset_state=true` 重跑（会从头，注意清理旧 shard）。
- 说明：本 Release 为公开仓库上的滚动训练数据，体积约 2.24 GB；之后若继续扩大请先评估仓库/Release 容量与使用条款。

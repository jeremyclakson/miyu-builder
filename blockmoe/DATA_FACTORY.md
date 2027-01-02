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

待首次 Actions smoke/全量后补充：各源 tok/s、drop 原因分布、Release 分片大小、24h 累计 token。

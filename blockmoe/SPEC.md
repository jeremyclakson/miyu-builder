# Kern 项目说明（目标 · 现状 · 问题 · 计划）

> 最后更新：2026-12-17。所有数字均为实测，未测的不写。

## 1. 目标

1. **本地优先**：推理不依赖任何付费 API；隐私数据不出机器。
2. **自有架构**：BlockMoE —— 共享骨干 + 磁盘分块专家，只加载/计算需要的块。
3. **自有权重格式**：4KiB 对齐、可索引、可选 int4（scale 独立存储）。
4. **可验证能力**：代码修复、结构化输出、工具调用、沙箱 agent，全部用可执行指标衡量。
5. **老硬件可用**：目标是在 i5-7/16GB + GTX1070 8GB 这类配置上跑起来；当前开发机是 Celeron N3150 / 3.9GB / Intel HD。
6. **速度目标**：小激活模型 ~15 tok/s；大模型以"能跑"为准。

## 2. 已实现（有代码、有测试）

| 模块 | 文件 | 状态 |
|---|---|---|
| 分块稀疏模型 | `bsmodel.py` | 序列级路由、块内 LRU、int8 存储 |
| 私有格式转换 | `convert.py` / `private_store.py` | bf16 无损 / int4 4×，manifest 原子写 |
| 流式运行时（9B Qwen） | `../streamllm/runtime.py` | meta 建模型 + 逐层物化，数值与参考一致 |
| 分页 KV 存储 | `../streamllm/paged_kv.py` | 4KiB 页 + 页表 + LRU，完整性通过 |
| 可执行评测 | `eval_suite.py` | 6 个代码任务 + 失败回喂重写 |
| 沙箱 agent | `agent_env.py` / `kern_solve.py` | 4 个可验证任务；沙箱副本、不碰原文件 |
| 数据采集 | `harvest_data.py` | StackExchange / Wikipedia / arXiv 真实数据 |
| 个性化数据 | `build_personal_data.py` | 项目语料 + 用户偏好 |
| 自动规划 | `planner_agent.py` | 让免费模型在容器里写 PLAN/HANDOFF（弱模型常回退） |
| 云端接力 | `.github/workflows/blockmoe.yml` | 断点续训 + 看门狗 |

## 3. 实测数字（诚实）

- 路由准确率：6 域 1.0；逐块训练遗忘为 0/负。
- heldout：最新一轮 `heldout_mean 0.0923`，train `0.0177`，gap `0.0746`（域 3 仍差：0.353）。
- 可执行评测：`pass_rate = 0.0`（6 个代码任务全部未过）→ 模型还不能真正写对代码。
- 9B 流式前向（3.9GB 机器）：约 203 s/token（I/O 138s + 计算 65s），输出正确。
- int4：19.3GB → 4.83GB（4×），重建误差约 10%（分组 64，RTN）。
- 壁仞 GPU：matmul 数值正确（与 CPU 误差 1e-3），设备 `supa`/`privateuseone`。

## 4. 当前问题（按严重度）

1. **pass_rate = 0**：模型能学格式，但写不出通过测试的代码。根因：数据量小、模型小、字节级上下文短。
2. **数据量不足**：每轮几十~几百条，1.14 亿参数很容易记住。
3. **planner 回退**：免费弱模型不吐严格 JSON；已改为"agent 写文件 + 校验"，但仍常回退默认计划。
4. **长任务无法在 notebook 60 秒调用内跑完**：已改为后台 `Popen` + 日志文件。
5. **壁仞环境非默认**：kernel 需要手动设 `LD_LIBRARY_PATH/PYTHONPATH/PATH` 并 `import torch_br`，设备名为 `privateuseone`。
6. **自定义后端算子不全**：布尔掩码原地写不支持（已改 index_select）；其它算子可能还会踩坑。
7. **浏览器证书**：已用本地 CA + 反向代理解决（上游证书指纹固定校验）。

## 5. 硬件

- 开发机：Celeron N3150 4 核，3.9GB 内存，Intel HD Graphics（约 3 GFLOP/s）。
- OpenI 调试机：壁仞 BI-V100 32GB 显存，128 核，2TB 内存；镜像 `biren-pytorch210-c2net-20261103`。
- 目标部署机：i5 第 7 代 + 16GB + GTX1070 8GB（用户所述）。

## 6. GPU 训练配方（最大化榨干硬件）

- 环境：`blockmoe/gpu_train.sh`（SDK 路径 + `--device privateuseone`）。
- 配置：`d=1536, ff=6144, blocks=12, seqlen=512, batch=96`（约 4.5 亿参数）。
- 数据：`seed_personal.jsonl`（真实 StackExchange 修复 + 项目代码 + 用户偏好）。
- 步数：joint 100 / block 100 / router 300。
- 验收：`/tmp/kern_big_results.json` 的 heldout、路由、每块大小；再看 `eval_suite` 的 pass_rate。

## 7. 验收标准

- heldout_mean 不再显著高于 train_mean（gap < 0.05）。
- pass_rate ≥ 0.15（从小做起）。
- 单块大小 30–60MB；路由准确率 ≥ 0.9。
- 训练可断点续接，失败有看门狗。

## 8. 护栏

- 沙箱执行，绝不直接改用户文件。
- 每轮 checkpoint 上传 artifact，可回滚。
- 连续 3 次失败自动停止，避免烧额度。
- 不把 holdout/私有数据上传到公开仓库。

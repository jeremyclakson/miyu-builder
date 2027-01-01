# 见素 / Kern 项目巧思索引（上下文压缩恢复用）

> 2027-01-01 找回。按“前提 → 模型训练 → 数据知识 → 系统 Agent → 硬件运维 → 已否定路线”整理。
> 每条都给出原始文件位置和已实测数字；不要重新从通用大模型经验推导。

## 0. 最高优先级前提（用户亲自纠正，必须先读）

来源：`DESIGN_PRINCIPLES.md`、`HANDOFF_WORKBUDDY.md`、`blockmoe/ROADMAP.md`、`blockmoe/PROGRESS.md`

1. **本地、私密、自有**：本地推理替代付费 API；不用开源基座做翻译器/底座；不用蒸馏/模板假数据；架构、分词器、权重全自有。
2. **CPU / action 架构是刻意设计**：不是“GPU 大模型缩水版”。CPU 设计 + action CPU（动作选择架构 + 指令执行模型）+ 集显协同；老硬件目标 i5-7/16G/GTX1070，开发机 Celeron N3150/3.9G。
3. **架构蓝本**：念头在集显（并行向量变换、多轮迭代）+ 翻译器在 CPU（低延迟确定性映射）+ 粗粒度同步；先做 A/B/C 负载替身测瓶颈。
4. **自由文本是硬要求**，但**禁止把确定性规则/查表输出当模型能力**——模型必须有动作能力，出错能继续尝试/修正；环境验证器/沙箱/测试判定属于工具层，可以确定性。
5. **不要用参数量/显存/语料规模/主流 scaling 规律判定“做不到”**；能力来自架构 + 动作闭环。同时诚实报实测数字、失败和未实现项。
6. **“学会思考”不是让小模型吐 CoT**：把中间产物显式化（契约）+ **提议 → 校验 → 修正** 循环。
7. **路线铁律**（2026-12-29）：预训练完成前主线只有预训练；完成后所有下游（带材料问答、指令跟随、代码修复、工具/agent、零遗忘记忆）都是微调/SFT/验证器奖励 RL，不再另起新架构/换目标函数。
8. **当前对标**：SenseNova 6.9（只做裁判/基线，不做训练数据/老师）；近期交付=多步工具链（规划→选算子→执行→验证）。

## 1. 模型 / 训练巧思

| 巧思 | 实测/结论 | 文件 |
|---|---|---|
| 自研 BPE 翻译层 | 8192 BPE，~3.5 字符/token；专门 token：UNK=0 EOS=1 PAD=2；不用外部 tokenizer | `blockmoe/train_bpe.py`, `kern_tok.json`, `tok_util.py` |
| 连续文本真预训练 | 全 token CE（无 prompt mask），不是 QA 对；先预训练后微调 | `blockmoe/kern_lm.py`, `dense_train.py` |
| 稠密因果 Transformer 主线 | 放弃 FineMoE 序列路由（输出崩塌）；dense 13.9M（d384/L6/H6/ff1536/seq192/tied emb）Biren 快速路 ~40–50k tok/s | `dense_train.py` |
| 正确 next-token 错位 + EOS 目标 | 旧 SFT 缺错位导致复述崩溃；正确 SFT 应让 logits[t] 预测 token[t+1]，答案末尾 `[EOS]` 作为监督目标；生成遇 EOS/PAD 截断 | `dense_sft.py`, `sft_train.py`(旧 bug 参考) |
| 对比 / 判别式目标 | next-token CE+prompt mask 的局部最优是“忽略问题输出高频字节”；改 4 选 1 排序：heldout 0.205→0.375（d96, 400 步）；真事实最高 5/8 但抖动 → 必须存/恢复 Adam 动量 | `contrastive.py`, `contrastive_fast.py`, `PROGRESS.md` |
| 反记忆训练 | 变量重命名等价增强 + anti-memory loss floor + 重命名验证集；9/9 pass，但只证明“学函数不背字面”，不算通用能力 | `anti_mem.py`, `antimem_min.py` |
| 结构性零遗忘（append-only 记忆槽） | 共享骨干冻结；新事实只分配/训练新 slot，旧 slot 永不改写 → 8 事实逐学 8/8 零遗忘（构造保证，不靠正则） | `append_memory.py`, `append_memory_v2.py`, `append_diag.py` |
| KernBrain（下一代数架构原型） | 无 LM head、无词表 softmax、无 next-token CE；d=768 连续状态 + K 条并行假设 × L 步潜在演化；目标=潜状态预测+真问答对比+假设多样性；输出结构化动作/候选，语言仅薄翻译边界 | `kern_brain.py`, `PROGRESS.md` 2026-12-29 |
| BlockMoE | 共享骨干 + 磁盘分块专家；序列级路由 top-k；逐块训练抗遗忘；6 域 routing 1.0；int8 存储 3.96×（0.75% 漂移）；int4 4×（19.3G→4.83G，group64 RTN ~10% 误差）；4KiB 对齐私有格式；分页 KV 4KiB 页+LRU；流式逐层物化 9B 权重在 3.9G 机器 203s/token 数值正确 | `bsmodel.py`, `private_store.py`, `SPEC.md`, `../streamllm/runtime.py`, `paged_kv.py` |
| 规模扫描结论 | 443 train/49 heldout：17M→2.707, 57M→2.635, 101M→2.635, 201M→2.636；**57M 后走平，瓶颈是数据不是参数** | `scale_sweep_results.md` |
| 训练量教训 | char-LSTM 200 步 loss 2.4 乱码被误判“网络不行”；训到 1500 步 loss 0.63 可读中文——**训不够不能否定模型** | `cognition/TRAINING_INSIGHT.md` |
| 192 细粒度专家 | 总参 114M 不变，激活 4.72M→0.59M，4.2× 提速；PAD/EOS 分离 | `PROGRESS.md` 2026-12-25 |
| Biren 原生适配 | 禁 `nn.TransformerEncoderLayer`、`torch.eye/masked_fill`；自写 NativeBlock（Linear/matmul/softmax/LayerNorm/GELU）+ bmm；无 `to_cpu_fallback`；shape 适配优先 | `kern_brain.py`, `ROADMAP.md`, `SPEC.md` |

## 2. 数据 / 知识巧思

- **知识放检索，小模型只学“读材料 → 执行”**；验证器（单测/支持度）当硬裁判；零遗忘只追加记忆。整个链条缺的是能读懂指令做变换的生成模型，所以回到真预训练。文件：`PROGRESS.md` 2026-12-27。
- **真实数据、无模板**：qa_all 12,812 条真实问答（Wikipedia cloze + StackExchange）；Wikipedia 句子还原成“填好空的真实百科句子”避免同一骨架循环（`clean_corpus.py`）。`build_qa_data.py`：A) question→short answer；B) question+material→answer（学提取）。
- **MinHash 数据事故**：全局近重复把真实 QA 从 29,264 砍到 776（StackExchange 共享模板被误杀）→ 改成 QA 只精确去重、doc 限量 1:1；后用 39,774 篇 Wikipedia 生成 12,272 cloze 补到 ~13,000。
- **物理 heldout 隔离**：5 文件 + 913 条指纹剔除，不碰 heldout；`make_bench.py` 从 heldout 造 200 道外部闭卷题；`sensenova69_baseline.json`（18 真事实 SenseNova 17/18）。
- **数据组成要审计（今晚刚发现）**：旧 rail 10.3 亿 token 里 78% 是污染前缀（多语言 CC、48–73% 窗口含 U+FFFD），只有 22% 干净；全 rail 只有 512 个 EOS。正在重建 `tokens_clean.bin`（严格 ASCII 英文过滤 + 文档级 EOS + 去重）。
- **源可达性实测**：arXiv/PubMed/CommonCrawl/Wikipedia EN+ZH 直连 200；HuggingFace/hf-mirror 不可达；Wikipedia 8GB 直下在 OpenI 被限流 → 数据在容器内采集/生成，不经本地 PC 或 GitHub→容器批量搬运（用户明确拒绝）。
- **对比目标数据**：真实问答与 cloze 1:1 平衡（cloze 95% 会淹没真问答）；跨轮保存/恢复优化器状态。

## 3. 系统 / Agent 巧思

- **HDC 位运算与心算**：XOR+popcount 比 fp32 快 11×（8.79ms vs 95.9ms）；“去浮点”不等于快（无 BLAS int32 慢 244×）；结构化三元组 `bind(subject,RS) xor bind(relation,RR) xor bind(object,RO)` 可 unbind 到 sim=10000；多跳链在向量空间直接传递 object HV→下跳 subject HV，不回文本、不选词；整句 bundle 失败教训（相似度 5000–5093 随机）；`hv_rotl` 原地边读边写 bug。文件：`hdcsem/HDC_ADVANTAGE.md`, `mnemos/REPORT.md`, `mnemos/DIRECT_SPEAK.md`。
- **契约层 CCD**：typed contract（schema_version/entities/rules/inputs/render/acceptance）+ 确定性 no-throw 验证器 + 投影隔离/deep-copy；提议→校验→修正；已知缺口：entity_ids 空/重复放行、expr/assert 不交叉校验、project_raw 未实现等（`bench/ccd_contract.py`, `HANDOFF_WORKBUDDY.md`）。
- **Agent 工具闭环**：`agent_env.py` 严格 JSON actions `{list|read|write|shell|finish}`，在一次性沙箱目录执行，按最终状态判分；`kern_solve.py` 非破坏性副本、禁止破坏性命令、有界轮数、HANDOFF 交证据；`planner_agent.py` 让模型在沙箱写文件而不是吐 JSON 解析。
- **8082 unified API**（OpenAI 兼容，`jiansu-unified`，base `http://127.0.0.1:8082/v1`）：`/v1/repair`（冻结 146 算子目录选一个→应用→受限 AST+净化环境+隔离目录+6s 超时执行→PASS/FAIL/INVALID，dev 4/10）；`/v1/agent`（+budget 1..8，独立候选 best-of-N 搜索+验证器：10 题 4/10→10/10；40 题 16/40→38/40→40/40；诚实标注 `gain_source=search_and_verifier`, `learning_claim=false`，不是学会规划）。文件：`CAPABILITY_CARD.md`, `leader/taskdata/build/repair_closed_loop_v0_shell.py`。
- **本地 chatgen / OpenAI 兼容服务**：无 key、127.0.0.1、stream、tool_calls（write/read/pwsh/glob/grep）、reasoning_content 思考区、temperature/top_p/seed/max_tokens，端到端 socket 中位 2.41ms；dsh 等本地 agent 可直接接。文件：`chatgen/REPORT.md`。
- **多专家 / 细胞分裂 / blackboard**：7–12 个领域小专家（2–4MB/个）+ 语义路由；`swarm` 动态增殖专家 + blackboard 共享工作区（demo 10 元素→10 个专家→产出 index.html；诚实边界：内容粗糙、占位模板）。
- **自动工作流 / 信箱唤醒**：leader 文件协议派活→worker 交回→daemon 自动收集+补活；harness 后台任务收到新消息自动唤醒会话（`wait_message.py` 模式）。
- **与主流不同的路线**：`DISCUSSION.md` 五脑洞：蒸馏轨迹（后被用户禁止蒸馏路线）、用云端模型做 held-out 裁判、HDC 给 BM25 加速、常驻编排器+blackboard、多模态走“图像→文字描述”折中、工具反馈闭环。

## 4. 评测 / 诚实纪律

- **预注册 + 物理隔离 + 负结果归档**：agent-budget v0 dev 全 0/24 归档；toolcall v0 48/96=abstain 平凡解归档；repair closed loop 只算 search/verifier 增益不算学习；HDC 生成 v4 预填模板不算能力。文件：`bench/*_V0_ARCHIVE.md`。
- **真实数据评测**：MiniF2F 486 题（59 POLY / 269 UNKNOWN / 158 HARD）；自动提取 22 题→6 道恒等式内核严格验证（10.4µs/题）；保留假设后 6/34→14/34（Evo 12 轮，自动学到 premise-subst 权重最高 1.35）。文件：`realbench/REPORT.md`, `learn/REPORT.md`。
- **只报实测**：18 真事实 SenseNova 6.9 = 17/18（裁判基线，不做老师）；200 heldout 宽集基线目前只跑了 id 0（0/1）就断了，需补完。

## 5. 硬件 / 运维巧思

- OpenI 调试容器：Biren BI-V100 32GB，128 核，2TB 内存；任务时长上限 ~236 分钟，重启后需重装 `tokenizers==0.23.3`、`import torch_br`、设备 `privateuseone`；持久盘 `/tmp/code`（Jupyter 根）+ `/tmp/output`（结果下载），`/workspace` ephemeral。
- Biren shape 教训：d768/12 块 seq≤192 bs≤32 约 0.05–0.12s/step；seq256/batch48 触发慢 fallback（141s/step）；dense batch≥128/bf16 autocast 也进慢路；batch64 快路 ~40–50k tok/s。**先测 shape 再扩模型**。
- 断点续训 + 每 600s 保存 + 滚动 GitHub Release 自动发布（`push_github_dense.py`：`kern-dense-latest`，支持 `dense_ckpt/dense_clean_ckpt/dense_sft` + 评测/日志，mtime 变化删旧同名资产重传；token 在 `/tmp/.ghtok` 600 权限不打印）。
- 云端 Actions 双链（采集 + 训练）互唤醒；artifact 传 checkpoint；远程 OpenI 用 pin TLS（证书指纹 b756de19…）+ Jupyter terminal websocket 执行；本地浏览器代理 pinned_proxy.py 8443 已起。

## 6. 已否定 / 教训（不要再走）

- FineMoE 序列路由导致生成崩溃；per-token 路由约随机。
- 旧 SFT 无 next-token 错位 → 答案复述/循环。
- 多语言 CC 无 content-language 头导致旧 rail 78% 污染；clean_* 文件也需再按严格英文过滤（27–35% 行不达标）。
- 整句 HDC bundle 相似度无判别力；HDC 生成去掉预填即崩。
- 逐题刷 bug 不通用；反记忆机制是训练质量工具不是能力来源。
- 数据量不足时加参数无用（57M 走平）；每轮 resume 重置 Adam 动量导致指标抖。
- 不能靠模板胶水/规则查表冒充模型能力；不能把蒸馏/云端模型输出说成自主进化。

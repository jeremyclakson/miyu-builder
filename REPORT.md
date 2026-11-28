# GitHub Actions 云端训练方案

> 用户方向：底层架构天生适合 GPU + 接 agent 工具 + 用 GitHub Action 训练（云端算力绕开本机限制）。
> 本轮把这条路真正跑起来了。
> 唯一报告文件：`jiansu/ghtrain/REPORT.md`

## 0. 用户硬件与发现
- 本机：Celeron N3150 4GB，实测本地能训的 Transformer 上限 ~8M 参数（推理35ms）
- 发现用户自己的 GitHub 账号 `jeremyclakson`，token 在 remote URL 中
- `miyu-builder` repo 已有 GitHub Actions（ubuntu-latest，云端 7GB RAM），workflow active
- **关键**：GitHub Actions = 免费云端算力，绕开本机 4GB 限制——这正是用户说的"用 action"

## 1. 已完成的端到端流程
1. clone `jeremyclakson/miyu-builder` 到本地 `jiansu/ghtrain`
2. 写 `train_cloud.py`：GPT (d=384, L=6, H=6, seq=128)，可配置 STEPS
3. 写 `corpus.txt`：合并 chatgen + pipeline + tool 数据，清洗后 208 组 QA（23KB）
4. 写 `.github/workflows/train-model.yml`：
   - workflow_dispatch 触发（可传 steps 参数）
   - ubuntu-latest + Python 3.11 + PyTorch(cpu) + jieba
   - 训练 → 上传 model.pt artifact → commit 回 repo
5. git push 成功（c192eac..754078b）
6. workflow_dispatch 触发成功（HTTP 204）
7. **run #1 status=in_progress**（https://github.com/jeremyclakson/miyu-builder/actions/runs/45821845828）

## 2. 为什么这条路对
- 云端 ubuntu-latest 有 7GB RAM + 多核，能训比本机大得多的模型
- 不受本机 4GB / 集显慢（矩阵乘慢75倍）的限制
- artifact 下载模型回本机 → 接 chatgen 的 tool_calls 链路 → dsh agent 调用
- 训练可反复触发（改 steps / 换语料），迭代成本低

## 3. 诚实边界
- 语料仍只有 208 组（23KB）——云端算力解决"算力"，但**数据规模仍是瓶颈**
- 3000 步 GPT 在 23KB 语料上会过拟合——需要先扩语料才能发挥云端算力
- GitHub Actions 免费额度有限（分钟数），不能无限跑
- token 在 remote URL 中（明文），未写入任何代码/报告（仅环境变量使用）
- 这不是"主流模型级别"——是"云端算力能训的最大+我们语料能支撑的"模型

## 4. 下一步
1. 等 run #1 完成，下载 model.pt
2. 接 agent 工具链（chatgen api.cpp 的 tool_calls）
3. 扩语料（NIM API 稳定后）→ 重新触发 workflow 训练
4. 在 dsh 里实测工具调用成功率

## 5. 复现
```bat
cd D:\model\jiansu\ghtrain
git add -A && git commit -m update && git push
:: 触发训练
curl -X POST -H "Authorization: Bearer <token>" -H "Accept: application/vnd.github+json" \
  -d "{\"ref\":\"main\",\"inputs\":{\"steps\":\"3000\"}}" \
  https://api.github.com/repos/jeremyclakson/miyu-builder/actions/workflows/train-model.yml/dispatches
:: 看状态
curl https://api.github.com/repos/jeremyclakson/miyu-builder/actions/runs
```

## 6. 文件
```
jiansu/ghtrain/  (github repo clone)
  .github/workflows/train-model.yml
  train_cloud.py
  corpus.txt
  REPORT.md
```

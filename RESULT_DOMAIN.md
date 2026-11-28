# 领域专家（python）训练结果

> 文件：`jiansu/ghtrain/RESULT_DOMAIN.md`

## 0. 流程完全跑通
- 云端 workflow `domain-expert` run #1：success
- 云端拉 GitHub python 仓库 → 提取语料 → 训 0.78M 专家 → artifact 2.8MB
- 下载回本机 3MB，加载成功
- 4 个领域（java/c/web/algorithms）并行触发（run #2-#5）

## 1. 生成质量（诚实：很差）
```
seed: Python function -> <unk> x60
seed: 用户: 什么是列表 -> <unk> x60
seed: def main -> _<unk>_<unk>(self, <unk>), ...
```
几乎全是 `<unk>`。

## 2. 根因（不是架构，是词表错配）
- 训练语料是**代码**（英文标识符、语法符号为主）
- 测试 prompt 用中文/混合词 → 大量词不在训练词表 → `<unk>`
- 但 `def main` → `def xxx(self,...)` 说明它**学出了 Python 语法结构**——领域数据确实起作用

## 3. 真正的问题
词级模型在"跨语言 prompt + 代码语料"上天然错配。要解决得：
1. **char/byte 级建模**（不管什么语言都能编码，无 `<unk>`）——这是正解
2. 或 prompt 和语料同语言（都用英文/代码）
3. 或扩大词表 + 子词切分（BPE）

## 4. 结论
- ✅ 云端分领域训练流水线跑通（拉数据+训练+artifact，全自动，2.8MB专家）
- ✅ 权重确实小
- ❌ 词级专家在代码领域质量差（`<unk>` 洪水）
- **下一步：改 char/byte 级建模**，消除 `<unk>`，让代码专家真正可用

## 5. 文件
```
jiansu/ghtrain/experts/python_expert.pt(3MB), test_domain.py, domain_samples.txt
```

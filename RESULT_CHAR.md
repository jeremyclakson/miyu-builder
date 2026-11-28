# Char 级领域专家结果

> 文件：`jiansu/ghtrain/RESULT_CHAR.md`

## 0. 流程
- run #6（char级 python，3000步）success
- artifact expert-python 3.8MB（词级是2.8MB）
- 下载 4.1MB，char vocab 3630，1.07M 参数

## 1. 生成质量（诚实：仍差，但问题变了）
```
def main -> "ter and the server and the server and the server..." (重复循环)
用户: 什么是列表 -> "的 [C++](https://youtube...)..." (混入链接)
Python function -> " to the server and the server..." (重复循环)
```
- ✅ `<unk>` 消失了（char 级成功解决词表错配）
- ❌ 新问题：贪心解码陷入重复循环（char 级 LSTM 的经典问题）
- ❌ 混入链接/无关内容（GitHub 语料里的 README 链接被学了）

## 2. 根因
1. **贪心 argmax**：char 级每步选最高概率字符，容易陷入 "and the server" 循环
   → 需要采样/温度/top-k 打破循环
2. **语料含链接**：`[C++](https://...)` 被学进去 → 抓取时过滤 markdown 链接不彻底
3. **3000步不够/语料杂**：GitHub python 仓库包含大量文档、README，不只是纯代码

## 3. 结论
- ✅ char 级解决了 `<unk>`（用户方向对：不该用词表）
- ❌ 光换 char 级不够，生成质量仍不可用
- 真正要可用需要：① 采样解码（温度/top-k）② 更纯的代码语料（去链接/README）③ 更多训练

## 4. 下一步选项
- 改解码为 top-k 采样（代码改动小，可能显著改善重复）
- 语料清洗：只留代码文件（.py），去掉 .md/README/链接
- 这两个都做，再触发一次云端训练（1分钟）

## 5. 文件
```
jiansu/ghtrain/experts_char/python_expert.pt(4.1MB), test_char.py, char_samples.txt
```

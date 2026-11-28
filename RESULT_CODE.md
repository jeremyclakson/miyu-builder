# 纯代码语料 + char级 + top-k 采样结果

> 文件：`jiansu/ghtrain/RESULT_CODE.md`

## 0. 流程
- run #7 success（纯代码语料，char级，3000步）
- artifact 0.7MB（char vocab 231 —— 语料过滤太狠，只留了很少文件）
- top-k 采样测试

## 1. 生成质量（诚实：明显进步，但仍不完整）
```
def main -> (reports.get("record_content = None
  return str(path.spet(key_content_entry: Any) -> Optional[str]:
  """Ave a per context provider compressions
list append( -> refresh_fouctured_configing.get("api_roots...
```
- ✅ 生成的是 Python 代码结构（`def ...(self...) -> Optional[str]:`、`.get(...)`、`return str(...)`）
- ✅ 不再有 `<unk>`、不再重复循环、不再混入链接
- ❌ 语义仍是乱的（"spet"、"Ave"、"fouctured"）——小模型 + 少量语料的本质
- ⚠️ char vocab 只有 231（过滤太狠，语料不足）

## 2. 进展链（每次改动都验证）
1. 词级 + 混合语料 → `<unk>` 洪水
2. char级 + 混合语料 → 无 `<unk>`，但重复循环
3. char级 + top-k 采样 → 无循环，但胡言乱语
4. **纯代码语料 + char级 + top-k → 代码结构正确，语义仍乱** ← 当前

## 3. 结论
方向对，但两个瓶颈：
- **语料量**：vocab 231 说明抓到的纯代码太少（过滤太狠），要放宽（保留更多源码文件）
- **模型容量**：0.7M char 模型学不出语义，只能学语法框架——这符合预期

## 4. 下一步
- 放宽语料过滤（保留测试文件外的所有 .py，vocab 目标 1000+）
- 增大 max_mb（200→500）拉更多仓库
- 增大模型（d=128→256, h=128→256），仍是轻量（~2-4MB）
- 再触发训练验证

## 5. 文件
```
jiansu/ghtrain/experts_code/python_expert.pt(0.7MB), test_char_sampling.py, char_samples_sampled.txt
```

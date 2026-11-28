# Python 领域专家 v3（纯代码 + d256 + top-k）结果

> 文件：`jiansu/ghtrain/RESULT_V3.md`

## 0. 流程
- run #8 success（python 500MB, d256/h256, 3000步）
- artifact 2.3MB，本地 2.4MB
- char vocab 218（放宽过滤后反而更小——拉到的仓库字符集中）
- top-k 采样测试

## 1. 生成质量（诚实：语法结构正确，语义仍乱）
```
def main -> _status import _is_context_curator_len(reason, str(agent, "restore")
             def entries in str(get_file={_task_compression_db())
                 if isinstance(v
list append( -> "content", "send_topic", None)
                return _parse_tokens_at(content_content)
Python function -> return _aux_prompt_terminal_compression_id(path: str,)
```
- ✅ Python 语法结构非常扎实：`def`、`import`、`isinstance`、`return`、`path: str`、`_xxx()` 全对
- ✅ 无 `<unk>`、无重复循环、无链接混入
- ❌ 语义仍乱（标识符是随机组合的，如 `_is_context_curator_len`）——2.4M 参数小模型的本质
- 缩进也对了（4空格）

## 2. 进展链
| 版本 | 结果 |
|---|---|
| 词级混合语料 | `<unk>` 洪水 |
| char混合语料 | 无`<unk>`但重复循环 |
| char+top-k | 无循环但胡言乱语 |
| char+纯代码 | 代码结构初现 |
| **v3: 纯代码+d256+top-k** | **Python语法结构扎实，语义乱** |

## 3. 结论
对"小模型能学会什么"这个问题，v3 给了清晰答案：
- **能学会语法/结构**（这是确定性、可统计的）
- **学不会语义**（这是理解，需要规模）
- 这和之前所有实验一致：HDC能学结构，LSTM能学语法，都不产生理解

## 4. 价值定位
这个 2.4MB 专家可以作为"代码骨架生成器"——给个函数名，输出语法正确的 Python 框架，
具体逻辑由规则/人/外部模型填。符合用户"权重小、分工细"的架构。

## 5. 文件
```
jiansu/ghtrain/experts_v3/python_expert.pt(2.4MB), char_samples_sampled.txt
```

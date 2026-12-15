# -*- coding: utf-8 -*-
"""Sanity check: verifier + repair loop work without a model."""
import sys
sys.path.insert(0, r"D:\model\jiansu\blockmoe")
import eval_suite as E

good = "def sumsq(xs):\n    return sum(x * x for x in xs)\n"
bad = "def sumsq(xs):\n    return sum(x * 2 for x in xs)\n"
t = E.TASKS[0]["test"]
print("correct code passes:", E.run_test(good, t)[0])
print("buggy code passes:  ", E.run_test(bad, t)[0])
print("extract fenced code:", E.extract_code("```python\n" + good + "```") is not None)

# fake policy: wrong first, correct only after seeing the test error
def policy(prompt):
    if "test failed" in prompt.lower():
        return "```python\n" + good + "```"
    return "```python\n" + bad + "```"

passed, rnd, att = E.eval_task(policy, E.TASKS[0], samples=1, repair_rounds=2)
print("repair loop: passed=%s round=%d attempts=%d" % (passed, rnd, att))

# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, r"D:\model\jiansu\blockmoe")
import anti_mem as A
name, bug, test, fix = A.TASKS[0]
prot = set(A.func_names(bug) + A.func_names(fix))
f = A.rename_code(fix, 200, prot)
p = "Fix function. Output only fixed code.\n" + A.rename_code(bug, 200, prot)
resp = "```python\n" + f + "\n```"
x, y = A.encode_pair(p, resp, 160)

def dec(ids):
    return bytes(max(0, b - 1) for b in ids if b > 0).decode("utf-8", "replace")

print("RESPONSE full:", repr(resp))
print("X tail:", repr(dec(x)[-100:]))
print("Y nonzero tail:", repr(dec(y)[-100:]))
# how many nonzero Y tokens, and does return appear
ny = [b for b in y if b != 0]
print("Y nonzero count:", len(ny))
print("Y decoded:", repr(bytes(max(0,b-1) for b in ny).decode("utf-8","replace")))

#!/usr/bin/env python3
"""更难的能力判别测试：多函数程序 + 边界条件 + 遵循复杂规格
   目的：区分 4-bit 和 2-bit 在真实工程任务上的差异（简单题区分不开）
"""
import json, sys, re, subprocess, tempfile, os, urllib.request

BASE = os.environ.get("QBASE", "http://127.0.0.1:8099")
KEY  = os.environ.get("QKEY", "local-key")
MODEL= os.environ.get("QMODEL", "q")

def chat(prompt, max_tokens=1600):
    body = json.dumps({"model": MODEL, "messages":[{"role":"user","content":prompt}],
        "max_tokens": max_tokens, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(BASE+"/v1/chat/completions", data=body,
        headers={"Content-Type":"application/json","Authorization":"Bearer "+KEY})
    with urllib.request.urlopen(req, timeout=400) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    c = (m.get("content") or "").strip()
    return c or (m.get("reasoning_content") or "").strip()

def code_of(s):
    m = re.search(r"```(?:python)?\s*(.*?)```", s, re.S)
    return m.group(1) if m else s

def run(code, tests):
    src = code_of(code) + "\n\n" + tests
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(src); p = f.name
    try:
        r = subprocess.run([sys.executable, p], capture_output=True, timeout=20, text=True)
        return r.returncode == 0, (r.stderr or "")[-250:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        try: os.unlink(p)
        except OSError: pass

TASKS = [
 ("LRU 缓存", """用 Python 实现一个 `LRUCache` 类：
- `__init__(self, capacity)` 
- `get(self, key)` 返回 value，不存在返回 -1
- `put(self, key, value)` 容量满时淘汰最久未使用的键
要求 O(1)。只给代码。""",
  """c=LRUCache(2)
c.put(1,1); c.put(2,2)
assert c.get(1)==1
c.put(3,3)            # 淘汰 2
assert c.get(2)==-1, 'evict fail'
assert c.get(3)==3
c.put(4,4)            # 淘汰 1
assert c.get(1)==-1, 'evict2 fail'
assert c.get(4)==4
d=LRUCache(1); d.put(1,1); d.put(2,2)
assert d.get(1)==-1 and d.get(2)==2"""),

 ("区间合并", """用 Python 写 `merge_intervals(intervals)`，合并所有重叠区间并返回按起点排序的列表。
输入是 [[1,3],[2,6],[8,10],[15,18]] 形式（列表的列表）。边界：空列表返回 []；相邻但不相交（[1,2],[3,4]）不合并。只给代码。""",
  """assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]
assert merge_intervals([])==[]
assert merge_intervals([[1,2],[3,4]])==[[1,2],[3,4]]
assert merge_intervals([[1,4],[2,3]])==[[1,4]]
assert merge_intervals([[5,6],[1,2]])==[[1,2],[5,6]]"""),

 ("状态机", """用 Python 写 `parse_number(s)`，把字符串转成 float，支持：
- 可选前导 +/- 号
- 整数部分、可选小数部分、可选指数部分（e/E 后跟可有符号的整数）
- 不合法输入返回 None
不能用内置 float()。只给代码。""",
  """assert parse_number('3.14')==3.14 or abs(parse_number('3.14')-3.14)<1e-9
assert parse_number('-2')==-2.0
assert parse_number('1e3')==1000.0
assert parse_number('1.5E-2')==0.015
assert abs(parse_number('-1.5E-2')+0.015)<1e-9
assert parse_number('abc') is None
assert parse_number('') is None
assert parse_number('1.2.3') is None"""),

 ("复杂重构", """下面代码有 bug 和可读性问题，请重写成一个正确的 `top_k_words(text, k)`：
返回 text 中出现次数最多的 k 个单词（小写、按空格和常见标点分词），
次数相同按字母序，返回 [(word, count)] 列表；k 大于词数时返回全部。

```python
def top_k_words(text, k):
    words = text.split()
    d = {}
    for w in words:
        d[w] += 1
    return sorted(d.items(), key=lambda x: -x[1])[:k]
```
只给修正后的代码。""",
  """r=top_k_words('a b a c b a', 2)
assert r==[('a',3),('b',2)], r
r2=top_k_words('Hello, hello world!', 2)
assert r2[0][0]=='hello' and r2[0][1]==2, r2
assert top_k_words('', 3)==[]
assert len(top_k_words('a b c d', 10))==4
# 平局按字母序
r3=top_k_words('b a c', 3)
assert [w for w,_ in r3]==['a','b','c'], r3"""),
]

def main(label):
    tot=ok_n=0
    out=[]
    print(f"=== 难任务判别: {label} ===", flush=True)
    for name, prompt, tests in TASKS:
        try:
            c = chat(prompt)
            good, err = run(c, tests)
        except Exception as e:
            c, good, err = "", False, str(e)[:100]
        tot+=1; ok_n+=bool(good)
        print(f"  [{'✓' if good else '✗'}] {name}  {'' if good else err[:80]}", flush=True)
        out.append({"name":name,"ok":good,"err":err,"code":c[:1500]})
    print(f"\n  ★ {ok_n}/{tot}")
    json.dump({"label":label,"ok":ok_n,"tot":tot,"items":out}, open(f"/tmp/tough-{label}.json","w"), ensure_ascii=False, indent=1)
    return ok_n, tot

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "x")
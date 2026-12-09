#!/usr/bin/env python3
"""硬核质量评测：代码可执行验证 + 多步推理 + 严格指令遵循
   与 qbench.py 的区别：题目更难、代码题真的执行、有部分分
"""
import json, sys, re, subprocess, tempfile, os, urllib.request

BASE = os.environ.get("QBASE", "http://127.0.0.1:8099")
KEY  = os.environ.get("QKEY", "local-key")
MODEL= os.environ.get("QMODEL", "q")

def chat(prompt, max_tokens=900):
    body = json.dumps({"model": MODEL, "messages":[{"role":"user","content":prompt}],
        "max_tokens": max_tokens, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(BASE+"/v1/chat/completions", data=body,
        headers={"Content-Type":"application/json","Authorization":"Bearer "+KEY})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    c = (m.get("content") or "").strip()
    if not c:
        c = (m.get("reasoning_content") or "").strip()
    return c

def extract_code(s):
    m = re.search(r"```(?:python)?\s*(.*?)```", s, re.S)
    return m.group(1) if m else s

def run_py(code, tests):
    """执行生成的代码 + 断言测试"""
    src = extract_code(code) + "\n\n" + tests
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(src); path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, timeout=15, text=True)
        return p.returncode == 0, (p.stderr or "")[-300:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        try: os.unlink(path)
        except OSError: pass

# (类别, prompt, 校验函数)
CODE_TASKS = [
 ("code", "写一个 Python 函数 `fizz(n)` 返回 1..n 的列表，3 的倍数为 'Fizz'，5 的倍数为 'Buzz'，15 的倍数为 'FizzBuzz'，其余为字符串形式的数字。只给代码。",
  "assert fizz(5)==['1','2','Fizz','4','Buzz'], fizz(5)\nassert fizz(15)[-1]=='FizzBuzz'"),
 ("code", "写一个 Python 函数 `flat(x)` 把任意嵌套列表展平成一维。只给代码。",
  "assert flat([1,[2,[3,4]],5])==[1,2,3,4,5]\nassert flat([])==[]"),
 ("code", "写一个 Python 函数 `wordfreq(s)` 返回字符串 s 中单词出现次数的字典（按空格分词，小写）。只给代码。",
  "assert wordfreq('a b a')=={'a':2,'b':1}"),
 ("code", "写一个 Python 函数 `is_pal(s)` 判断字符串是否为回文，忽略大小写和非字母数字。只给代码。",
  "assert is_pal('A man, a plan, a canal: Panama')\nassert not is_pal('abc')"),
 ("code", "写一个 Python 函数 `dedup(l)` 去重并保持原顺序。只给代码。",
  "assert dedup([3,1,3,2,1])==[3,1,2]"),
 ("code", "写一个 Python 函数 `roman(n)` 把 1..3999 的整数转成罗马数字。只给代码。",
  "assert roman(4)=='IV', roman(4)\nassert roman(1994)=='MCMXCIV', roman(1994)\nassert roman(3999)=='MMMCMXCIX'"),
 ("code", "写一个 Python 函数 `binary_search(arr, x)` 返回下标或 -1（arr 已排序）。只给代码。",
  "assert binary_search([1,3,5,7,9],5)==2\nassert binary_search([1,3],4)==-1"),
 ("code", "写一个 Python 函数 `group_anagrams(words)` 把字母异位词分组，返回列表的列表（顺序不限）。只给代码。",
  "r=group_anagrams(['eat','tea','tan','ate','nat','bat'])\ns=sorted(sorted(g) for g in r)\nassert s==sorted([sorted(['eat','tea','ate']),sorted(['tan','nat']),['bat']]), s"),
 ("code", "写一个 Python 函数 `lcs(a,b)` 返回最长公共子序列的**长度**。只给代码。",
  "assert lcs('abcde','ace')==3\nassert lcs('abc','abc')==3\nassert lcs('abc','def')==0"),
 ("code", "写一个 Python 函数 `parse_kv(s)` 解析 'a=1;b=2' 成 {'a':'1','b':'2'}，空串返回 {}。只给代码。",
  "assert parse_kv('a=1;b=2')=={'a':'1','b':'2'}\nassert parse_kv('')=={}"),
]

MATH_TASKS = [
 ("math", "一个水池有甲乙两个进水管，甲单独注满需 6 小时，乙单独需 4 小时。两管同开，多少小时注满？只给最简分数形式的答案。", "2.4|12/5"),
 ("math", "若 x + 1/x = 3，求 x^2 + 1/x^2 的值。只答数字。", "7"),
 ("math", "100 个球，其中 1 个较轻。用天平最少称几次一定能找出？", "5"),
 ("math", "3 个连续奇数的和是 87，最大的是多少？", "31"),
 ("math", "log2(48) 的整数部分是多少？", "5"),
 ("math", "一个正方体切成 27 个小正方体，拿走中心那个，剩下几个？", "26"),
 ("math", "从 1 到 1000 中，既不是 2 的倍数也不是 3 的倍数的数有多少个？", "333"),
]

INSTR_TASKS = [
 ("instr", "严格输出 JSON，不要任何解释或代码块标记：{\"name\":\"张三\",\"age\":30,\"tags\":[\"a\",\"b\"]}", None),
 ("instr", "用恰好 15 个汉字（不含标点）描述春天。", None),
 ("instr", "把下面乱序的步骤排成正确顺序，只输出编号用逗号分隔：1.加入茶叶 2.烧水 3.倒水 4.洗杯子", None),
 ("instr", "输出一个 3x3 的乘法表（1-3 行），用制表符分隔，不要表头。", None),
 ("instr", "把 'The quick brown fox jumps over the lazy dog' 每个单词首字母大写，只给结果。", None),
]

def check_instr(prompt, out):
    o = out.strip()
    if "JSON" in prompt or "json" in prompt.lower():
        try:
            d = json.loads(re.search(r"\{.*\}", o, re.S).group(0))
            return d.get("name")=="张三" and d.get("age")==30 and d.get("tags")==["a","b"], "json"
        except Exception: return False, "json解析失败"
    if "15 个汉字" in prompt:
        han = len(re.findall(r"[\u4e00-\u9fff]", o))
        return 13 <= han <= 17, f"汉字数={han}"
    if "乱序的步骤" in prompt:
        nums = re.findall(r"\d", o)
        return nums[:4] == ["2","4","1","3"], f"得到{''.join(nums[:4])}"
    if "乘法表" in prompt:
        lines = [l for l in o.split("\n") if l.strip()]
        ok = len(lines)>=3 and all(len(re.split(r"\t|\s+", l.strip()))>=3 for l in lines[:3])
        return ok, f"{len(lines)}行"
    if "首字母大写" in prompt:
        return "The Quick Brown Fox Jumps Over The Lazy Dog" in o, o[:60]
    return False, "unknown"

def norm_latex(s):
    s = re.sub(r"\\dfrac\{(\d+)\}\{(\d+)\}", r"\1/\2", s)
    s = re.sub(r"\\frac\{(\d+)\}\{(\d+)\}", r"\1/\2", s)
    s = s.replace("\\", "").replace("$", "")
    return s

def main(label):
    res = {"label": label, "items": [], "code": [0,0], "math": [0,0], "instr": [0,0]}
    print(f"=== 硬核质量评测: {label} (server {BASE}) ===", flush=True)
    for cat, prompt, tests in CODE_TASKS:
        try:
            out = chat(prompt)
            ok, err = run_py(out, tests)
        except Exception as e:
            out, ok, err = "", False, str(e)[:80]
        res["code"][1] += 1; res["code"][0] += bool(ok)
        print(f"  [{'✓' if ok else '✗'}] code: {prompt[:40]}... {'' if ok else err[:60]}", flush=True)
        res["items"].append({"cat":"code","prompt":prompt,"out":out[:400],"ok":ok,"err":err})
    for cat, prompt, exp in MATH_TASKS:
        try: out = chat(prompt, 1500)
        except Exception: out = ""
        ok = bool(re.search(exp, norm_latex(out)))
        res["math"][1] += 1; res["math"][0] += bool(ok)
        print(f"  [{'✓' if ok else '✗'}] math: {prompt[:34]}... -> {out.strip()[:40]!r}", flush=True)
        res["items"].append({"cat":"math","prompt":prompt,"out":out[:300],"ok":ok})
    for cat, prompt, _ in INSTR_TASKS:
        try: out = chat(prompt, 1500)
        except Exception: out = ""
        ok, why = check_instr(prompt, out)
        res["instr"][1] += 1; res["instr"][0] += bool(ok)
        print(f"  [{'✓' if ok else '✗'}] instr: {prompt[:30]}... ({why})", flush=True)
        res["items"].append({"cat":"instr","prompt":prompt,"out":out[:300],"ok":ok,"why":why})
    tot = sum(v[0] for v in (res["code"],res["math"],res["instr"]))
    n   = sum(v[1] for v in (res["code"],res["math"],res["instr"]))
    print(f"\n  code  {res['code'][0]}/{res['code'][1]}")
    print(f"  math  {res['math'][0]}/{res['math'][1]}")
    print(f"  instr {res['instr'][0]}/{res['instr'][1]}")
    print(f"  ★ 总 {tot}/{n} = {tot/n*100:.1f}%")
    json.dump(res, open(f"/tmp/hard-{label}.json","w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "unknown")

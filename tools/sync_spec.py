"""README規範、程式註解與程式碼三者之間的轉換與核對。

用法（在專案根目錄執行）：
    python tools/sync_spec.py check       只檢查，不修改任何檔案；有不一致時結束碼為1
    python tools/sync_spec.py to-code     以README的條文改寫程式註解
    python tools/sync_spec.py to-readme   以程式註解改寫README的條文

三者的對應方式：
    README條文  <->  註解的條文區塊      逐字相同，可無損互轉
    註解的〈引文〉 ->  條文語句            引文必須逐字出自該函式所屬的條文
    符號對照     ->  程式變數與數學符號  變數必須存在於該函式，符號必須出現於README
    其他引用     ->  條號、節號、表號    必須存在於README；每個函式與類別都必須有說明

條文區塊的寫法（│為README的一行，┊為同一行過長時的續行，續行直接相接、不加空白）：
    ┌─ 規範 G-01
    │ **年齡。** ...
    └─
"""
from __future__ import annotations
import ast
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
PARAMS = ROOT / "sminet" / "core" / "params.py"
OTHER_NUMBERING = ("build_article.py", "build_paper.py", "paper_docx.py", "paper_data.py", "paper_layout.py")      # 短文與論文另有自己的節號與表號
WIDTH = 100                                    # 註解行的目標顯示寬度（全形字算2）

CLAUSE = re.compile(r"^\*\*\[([DAVGT]-\d\d)\] ", re.M)
STOP = re.compile(r"^(?:\*\*\[[DAVGTR]-\d\d\] |#{1,6} |<!--/條文-->|<!--區塊:)", re.M)
BLOCK = re.compile(r"<!--區塊:(\S+?)-->\n(.*?)\n<!--/區塊-->", re.S)
BOX = re.compile(r"^([ \t]*)┌─ 規範 (\S+)[ \t]*\n(.*?)^[ \t]*└─[ \t]*$", re.S | re.M)
ROW = re.compile(r"^\| ([^|\n]+?) \| `(\w+)` \| `[^`]+` \| ([^|\n]+?) \|$", re.M)
FIELD = re.compile(r"^    # 〔(.*?)〕(.*)\n    (\w+): (?:tuple|float|int) = ", re.M)


def code_files():
    """參與核對的程式檔：sminet的全部模組與verify.py。"""
    return [*sorted((ROOT / "sminet").rglob("*.py")), ROOT / "verification" / "verify.py"]


# ---------------- README ----------------
def readme_spans(text):
    """{條號或區塊名: (起, 迄)}；條文不含行首的「**[條號] 」以外的任何改寫。"""
    out = {}
    for m in CLAUSE.finditer(text):
        n = STOP.search(text, m.end())
        a, b = m.start(), n.start() if n else len(text)
        out[m[1]] = (a, a + len(text[a:b].rstrip()))
    for m in BLOCK.finditer(text):
        out[m[1]] = m.span(2)
    return out


def readme_clauses(text):
    """條號或區塊名對應的條文；條文去掉行首的條號，改由區塊標題承載。"""
    return {k: re.sub(r"^\*\*\[[A-Z]-\d\d\] ", "**", text[a:b]) for k, (a, b) in readme_spans(text).items()}


def readme_params(text):
    """表3：{程式名稱: (符號, 說明)}"""
    part = text.split("### 3.3 參數表", 1)[1].split("### 3.4", 1)[0]
    return {m[2]: (m[1], m[3]) for m in ROW.finditer(part)}


# ---------------- 註解的折行與還原 ----------------
def _width(s):
    """字串的顯示寬度；全形字算2。"""
    return sum(2 if unicodedata.east_asian_width(c) in "WFA" else 1 for c in s)


def _tokens(line):
    """不可拆開的最小單位：數學式、程式碼、連續的半形字，以及單一全形字（連同其後的收尾標點）。"""
    return re.findall(r"(?:\$`[^`]*`\$|`[^`]*`|[!-~]+|[^!-~])[，。；：、）」》〉’”]*", line)


def wrap(text, indent=""):
    """將條文轉為註解行；每一行README文字以│開頭，續行以┊開頭。"""
    out, room = [], WIDTH - _width(indent) - 2
    for line in text.split("\n"):
        cur, first = "", True
        for t in _tokens(line):
            if cur and _width(cur) + _width(t) > room:
                out.append(f"{indent}{'│' if first else '┊'} {cur}")
                cur, first = "", False
            cur += t
        out.append(f"{indent}{'│' if first else '┊'} {cur}" if cur or not first else f"{indent}│")
    return "\n".join(out)


def unwrap(body):
    """wrap的反函數。"""
    out = []
    for raw in body.rstrip("\n").split("\n"):
        s = raw.lstrip(" \t")
        if s[:1] == "│":
            out.append(s[2:])
        elif s[:1] == "┊" and out:
            out[-1] += s[2:]
        elif s:
            raise ValueError(f"條文區塊內有無法辨識的一行：{raw!r}")
    return "\n".join(out)


# ---------------- 程式 ----------------
def code_clauses(files=None):
    """{條號或區塊名: (檔案, 條文)}；同一條號出現兩次即為錯誤。"""
    out = {}
    for f in files or code_files():
        for m in BOX.finditer(f.read_text("utf-8")):
            if m[2] in out:
                raise ValueError(f"{m[2]}的條文區塊重複出現於{f.name}與{out[m[2]][0].name}")
            out[m[2]] = (f, unwrap(m[3]))
    return out


def code_params(text=None):
    """params.py各欄位上方的註解：{程式名稱: (符號, 說明)}，與readme_params對應。"""
    text = PARAMS.read_text("utf-8") if text is None else text
    return {m[3]: (m[1], m[2]) for m in FIELD.finditer(text)}


def to_code():
    """README → 註解。只改寫既有區塊的內容，不新增也不移動區塊。"""
    text = README.read_text("utf-8")
    spec, par, n = readme_clauses(text), readme_params(text), 0
    for f in code_files():
        old = f.read_text("utf-8")

        def box(m):
            if m[2] not in spec:
                raise ValueError(f"{f.name}的{m[2]}不存在於README")
            return f"{m[1]}┌─ 規範 {m[2]}\n{wrap(spec[m[2]], m[1])}\n{m[1]}└─"
        new = BOX.sub(box, old)
        if f == PARAMS:
            new = FIELD.sub(lambda m: m[0].replace(f"〔{m[1]}〕{m[2]}", "〔{}〕{}".format(*par[m[3]]), 1), new)
        if new != old:
            f.write_text(new, "utf-8")
            n += 1
    return n


def to_readme(text=None):
    """註解 → README。回傳改寫後的README全文。"""
    text = README.read_text("utf-8") if text is None else text
    code = {k: v for k, (_, v) in code_clauses().items()}
    for k, (a, b) in sorted(readme_spans(text).items(), key=lambda x: -x[1][0]):
        if k in code:
            body = code[k] if not re.fullmatch(r"[A-Z]-\d\d", k) else code[k].replace("**", f"**[{k}] ", 1)
            text = text[:a] + body + text[b:]
    par = code_params()
    head, rest = text.split("### 3.3 參數表", 1)
    mid, tail = rest.split("### 3.4", 1)

    def row(m):
        s, d = par.get(m[2], (m[1], m[3]))
        return m[0].replace(f"| {m[1]} |", f"| {s} |", 1)[:-len(m[3]) - 2] + f"{d} |"
    return head + "### 3.3 參數表" + ROW.sub(row, mid) + "### 3.4" + tail


# ---------------- 引文與符號對照 ----------------
def plain(s):
    """去除GitHub數學標記，使註解可寫成$...$。"""
    return s.replace("$`", "$").replace("`$", "$")


def annotated(files=None):
    """逐一取出含條文的函式或類別：(檔案, 名稱, 條號串列, 原始碼, AST節點)。"""
    for f in files or code_files():
        src = f.read_text("utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                ids = [a.value for d in node.decorator_list if isinstance(d, ast.Call) and getattr(d.func, "id", "") in ("spec", "theorem") for a in d.args]
                if ids:
                    yield f, node.name, ids, "\n".join(src.splitlines()[node.lineno - 1:node.end_lineno]), node      # 取整行，才包含最後一行行尾的註解


def names_in(node):
    """函式內出現的識別字：變數、參數、屬性與類別欄位。"""
    out = {node.name}
    for x in ast.walk(node):
        for a in ("id", "arg", "attr", "name"):
            v = getattr(x, a, None)
            if isinstance(v, str):
                out.add(v)
    return out


def check_quotes(text):
    """〈引文〉須逐字出自函式所屬條文；符號對照的變數須存在於函式、符號須出現於README。回傳(引文數, 符號數, 錯誤)。"""
    spec = {k: plain(v) for k, v in readme_clauses(text).items()}
    full, nq, ns, bad = plain(text), 0, 0, []
    loose = {f: len(re.findall(r"〈[^〉]+〉", BOX.sub("", f.read_text("utf-8")))) for f in code_files()}      # 尚未歸屬於任何條文的引文數
    for f, name, ids, src, node in annotated():
        body = BOX.sub("", src)
        scope = "\n".join(spec.get(i, "") for i in ids)
        for q in re.findall(r"〈([^〉]+)〉", body):
            nq += 1
            loose[f] -= 1
            if q not in scope and not (re.fullmatch(r"\$[^$]+\$", q) and q[1:-1] in scope):      # 單一公式可只引用其中連續的一段
                bad.append(f"{f.name}:{name} 引文不在{'、'.join(ids)}：{q}")
        have = names_in(node)
        for left, sym in re.findall(r"^\s*([\w\[\]., ]+?) ↔ (\$[^$]+\$)", body, re.M):
            ns += 1
            for v in re.findall(r"[A-Za-z_]\w*", left):
                if v not in have:
                    bad.append(f"{f.name}:{name} 沒有變數{v}")
            if sym[1:-1] not in full:
                bad.append(f"{f.name}:{name} 符號未見於README：{sym}")
    bad += [f"{f.name}有{n}則引文不在任何標記條號的函式之內" for f, n in loose.items() if n]
    return nq, ns, bad


def check_refs(text):
    """註解引用的條號、節號與表號都必須存在；函式與類別都必須有說明。回傳(引用數, 有說明的物件數, 錯誤)。"""
    have = {*re.findall(r"\*\*\[([DAVGTR]-\d\d)\]", text), *re.findall(r"F-\d", readme_clauses(text)["前置條件"])}
    have |= {f"{x}節" for x in re.findall(r"^#{2,3} (\d+(?:\.\d+)?)", text, re.M)} | {f"表{x}" for x in re.findall(r"^表(\d)　", text, re.M)}
    n, docs, bad = 0, 0, []
    for f in [*code_files(), *sorted((ROOT / "tools").glob("*.py")), *sorted((ROOT / "tests").glob("*.py"))]:
        src = f.read_text("utf-8")
        refs = re.findall(r"(?<![A-Za-z0-9-])([DAVGTR]-\d\d|F-\d)(?!\d)", src)
        if f.name not in OTHER_NUMBERING:
            refs += [f"{x}節" for x in re.findall(r"第(\d+(?:\.\d+)?)節", src)] + [f"表{x}" for x in re.findall(r"(?<!代)表(\d)(?!\d)", src)]
        n += len(refs)
        bad += [f"{f.name}引用了不存在的{x}" for x in refs if x not in have]
        if f.name == "clean_room.py" or f.parent.name == "tests":      # 前者為第三方原稿，不予改寫
            continue
        for scope in [m := ast.parse(src), *(c for c in m.body if isinstance(c, ast.ClassDef))]:
            for c in scope.body:
                if isinstance(c, (ast.FunctionDef, ast.ClassDef)) and c.name != "__init__":
                    docs += 1
                    if not ast.get_docstring(c):
                        bad.append(f"{f.name}的{c.name}沒有說明")
    return n, docs, bad


def check():
    """回傳(統計, 錯誤串列)。"""
    text = README.read_text("utf-8")
    spec, code = readme_clauses(text), code_clauses()
    bad = [f"README有而註解沒有：{k}" for k in spec if k not in code] + [f"註解有而README沒有：{k}" for k in code if k not in spec]
    bad += [f"{k}的條文與{code[k][0].name}的註解不同" for k in spec if k in code and code[k][1] != spec[k]]
    a, b = readme_params(text), code_params()
    bad += [f"參數{k}的符號或說明不同" for k in {*a, *b} if a.get(k) != b.get(k)]
    if not bad and to_readme(text) != text:
        bad.append("由註解還原的README與原文不同")
    nq, ns, q = check_quotes(text)
    nr, nd, r = check_refs(text)
    return dict(條文=len(code), 參數=len(b), 引文=nq, 符號對照=ns, 條號節號表號之引用=nr, 有說明的函式與類別=nd), bad + q + r


def main(argv):
    """命令列入口；回傳結束碼。"""
    if len(argv) != 1 or argv[0] not in ("check", "to-code", "to-readme"):
        print(__doc__)
        return 2
    if argv[0] == "to-code":
        print(f"已改寫{to_code()}個檔案")
    elif argv[0] == "to-readme":
        README.write_text(to_readme(), "utf-8")
        print("已由註解改寫README.md")
    info, bad = check()
    print("、".join(f"{k}{v}" for k, v in info.items()))
    print("一致" if not bad else "\n".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

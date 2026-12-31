"""由docs/論文/模型與方法.md產生Word檔。需要pandoc與python-docx，不需要本專案的其他套件。

執行：python tools/paper_docx.py
"""
import hashlib
import json
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "docs" / "論文"


def convert(t):
    """GitHub數學標記改為pandoc的寫法，並去除標記用的註解。"""
    t = re.sub(r"<!--.*?-->\n?", "", t)
    t = re.sub(r"```math\n(.*?)\n```", lambda m: f"$${m[1]}$$", t, flags=re.S)
    return re.sub(r"\$`([^`]+)`\$", lambda m: f"${m[1]}$", t)


WIDTH, GAP = 9411, 440                                    # 版面寬度（16.6公分）與圖表和正文的間距（22點），單位為1/20點
WHOLE = ("表19", "表20")                                  # 各占滿一頁的表格
LAYOUT = Path(__file__).resolve().parent / "word_layout.json"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
SPACED = ("表6　", "表19　", "表20　")                            # 列距加大的表格，方便閱讀
FIGURE = re.compile(r"(!\[\]\(圖/\w+\.png\))\n\n\*\*(圖\d+　[^*]+)\*\* *(.*)\n")
TABLE = re.compile(r"\*\*(表\d+　[^*]+)\*\*\n\n((?:\|.*\n)+)(?:\n(註：.*)\n)?")


def width(s):
    """文字的顯示寬度，以全形字為1。"""
    return sum(1 if unicodedata.east_asian_width(c) in "WFA" else 0.5 for c in s)


def fit(rows, room=48):
    """表格各欄占版面寬度的比例；自然寬度未超過版面時傳回空清單。過寬時只縮窄最寬的幾欄。"""
    line = rows.strip().split("\n")
    cells = [re.sub(r"\$[^$]*\$", "xxx", x).strip("|").split("|") for x in line if not re.fullmatch(r"[|:\- ]+", x)]
    need = [max(width(c[j].strip()) for c in cells) + 1.4 for j in range(len(cells[0]))]
    if sum(need) <= room:
        return []
    low, high = 0.0, max(need)
    for _ in range(40):                                   # 二分搜尋欄寬的上限，使總寬恰為版面寬度
        cap = (low + high) / 2
        low, high = (low, cap) if sum(min(w, cap) for w in need) > room else (cap, high)
    share = [100 * min(w, high) / sum(min(x, high) for x in need) for w in need]
    part = [int(s) for s in share]                        # pandoc只保留兩位小數，因此以最大餘數法使合計恰為100
    for j in sorted(range(len(need)), key=lambda j: part[j] - share[j])[:100 - sum(part)]:
        part[j] += 1
    return [k / 100 for k in part]


def column_filter(t):
    """依次序設定各表欄寬的pandoc Lua過濾器；空清單表示維持自然寬度。"""
    rows = ",".join("{" + ",".join(f"{w:.2f}" for w in fit(m[2])) + "}" for m in TABLE.finditer(t))
    return f"""local widths, n = {{{rows}}}, 0
function Table(t)
  n = n + 1
  for i, w in ipairs(widths[n]) do t.colspecs[i][2] = w end
  return t
end
"""


def styled(t):
    """為圖、標題、說明與表格的註加上段落樣式，供main設定字型、對齊與間距。"""
    div = lambda name, text: f'::: {{custom-style="{name}"}}\n{text}\n:::\n\n' if text else ""
    t = FIGURE.sub(lambda m: div("Figure Image", m[1]) + div("Figure Title", m[2]) + div("Figure Text", m[3]), t)
    return TABLE.sub(lambda m: div("Table Title", m[1]) + m[2] + "\n" + div("Table Note", m[3]), t)


def wrap(parts):
    """把一個圖或表的標題、內容與說明裝進單格的外框表格，使其不跨頁；傳回外框。"""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls, qn
    box = parse_xml(f'<w:tbl {nsdecls("w")}><w:tblPr><w:tblW w:w="{WIDTH}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar></w:tblPr>'
                    f'<w:tblGrid><w:gridCol w:w="{WIDTH}"/></w:tblGrid><w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc><w:tcPr><w:tcW w:w="{WIDTH}" w:type="dxa"/></w:tcPr></w:tc></w:tr></w:tbl>')
    cell = box.find(".//" + qn("w:tc"))
    for x in parts:
        cell.append(x)
    if parts[-1].tag == qn("w:tbl"):                      # 儲存格必須以段落結束
        cell.append(parse_xml(f'<w:p {nsdecls("w")}><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/></w:pPr></w:p>'))
    for x, side in ((parts[0], "before"), (parts[-1], "after")):      # 外框自有間距，內部的首尾不再留白
        if x.tag == qn("w:p"):
            s = x.get_or_add_pPr().get_or_add_spacing()
            s.set(qn(f"w:{side}"), "0")
    return box


def pin(box, place):
    """把外框固定在所在頁面的頁首（top）或頁尾（bottom），正文由上下避開。"""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls, qn
    top, bottom = (0, GAP) if place == "top" else (GAP, 0)
    pr = box.find(qn("w:tblPr"))
    pr.insert(0, parse_xml(f'<w:tblpPr {nsdecls("w")} w:leftFromText="0" w:rightFromText="0" w:topFromText="{top}" w:bottomFromText="{bottom}" w:vertAnchor="margin" w:horzAnchor="margin" w:tblpXSpec="center" w:tblpYSpec="{place}"/>'))
    pr.insert(1, parse_xml(f'<w:tblOverlap {nsdecls("w")} w:val="never"/>'))


def take_blocks(doc):
    """由文件中取出全部的圖與表：[(編號, 外框, 原位置之後的段落), …]，並傳回其餘的正文段落。"""
    from docx.oxml.ns import qn
    name = lambda x: (x.find(qn("w:pPr")).find(qn("w:pStyle")).get(qn("w:val")) if x.tag == qn("w:p") and x.find(qn("w:pPr")) is not None and x.find(qn("w:pPr")).find(qn("w:pStyle")) is not None else "")
    text = lambda x: "".join(t.text or "" for t in x.iter(qn("w:t")))
    ids = {s.name: s.style_id for s in doc.styles}
    image, title, note, body = ids["Figure Image"], ids["Table Title"], (ids["Figure Title"], ids["Figure Text"], ids["Table Note"]), []
    todo, blocks = list(doc.element.body), []
    while todo:
        x = todo.pop(0)
        if name(x) in (image, title):
            parts = [x]
            while todo and (name(todo[0]) in note or name(x) == title and len(parts) == 1):
                parts.append(todo.pop(0))
            key = re.match(r"[圖表]\d+", text(parts[1] if name(x) == image else x))[0]
            blocks.append([key, parts, len(body)])
        elif x.tag == qn("w:p"):
            body.append(x)
    for b in blocks:
        for x in b[1]:
            x.getparent().remove(x)
        b[1] = wrap(b[1])
    return blocks, body


def place_blocks(doc):
    """依tools/word_layout.json把圖表固定在頁首或頁尾；沒有版面資料或正文已改變時，圖表留在原位置，仍不跨頁。"""
    blocks, body = take_blocks(doc)
    plan = json.loads(LAYOUT.read_text("utf-8")) if LAYOUT.exists() else {}
    fresh = plan.get("正文指紋") == body_mark(body)
    for key, box, at in blocks:
        spot = plan["圖表"].get(key) if fresh else None
        if spot and spot[0] != "page":
            pin(box, spot[0])
            body[spot[1]].addprevious(box)
        else:                                             # 占滿一頁的表格由新的一頁開始
            body[min(at, len(body) - 1)].addprevious(box)
            if spot or key in WHOLE:
                box.find(".//" + W + "p").get_or_add_pPr().get_or_add_pageBreakBefore()
    if not fresh:
        print("Word的圖表位置須重新計算：python tools/paper_layout.py（需要Microsoft Word）")


def body_mark(body):
    """正文各段文字的指紋，用來判斷版面資料是否仍然適用。"""
    return hashlib.sha256("\n".join("".join(t.text or "" for t in x.iter() if t.tag.endswith("}t")) for x in body).encode()).hexdigest()[:16]


def main():
    """輸出論文的Word檔。"""
    build(place_blocks).save(str(PAPER / "模型與方法.docx"))
    print(PAPER / "模型與方法.docx")


def build(arrange):
    """由論文產生Word文件，套用三線表、字型、圖表標題與間距，最後以arrange安排圖表的位置。"""
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor
    out = Path(tempfile.mkdtemp()) / "p.docx"
    text = (PAPER / "模型與方法.md").read_text("utf-8")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "p.md").write_text(styled(convert(text)), "utf-8")
        (Path(d) / "w.lua").write_text(column_filter(convert(text)), "utf-8")
        subprocess.run(["pandoc", f"{d}/p.md", "-f", "markdown-implicit_figures+autolink_bare_uris", "-o", str(out), "--columns=9999", "--lua-filter", f"{d}/w.lua", "--resource-path", str(PAPER)], check=True)
    doc = Document(str(out))
    for s in doc.sections:
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.left_margin = s.right_margin = Cm(2.2)
        s.top_margin = s.bottom_margin = Cm(2.3)

    def face(style, latin="Times New Roman", cjk="新細明體", size=None, bold=None):
        style.font.name = latin
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            fonts.attrib.pop(qn(a), None)
        fonts.set(qn("w:eastAsia"), cjk)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.italic = False if bold is not None else style.font.italic
        if size:
            style.font.size = Pt(size)
        if bold is not None:
            style.font.bold = bold

    def space(style, before, after, line=None, indent=0.0, center=False, keep=False):
        q = style.paragraph_format
        q.space_before, q.space_after, q.keep_with_next = Pt(before), Pt(after), keep
        q.left_indent = q.right_indent = Cm(indent)
        if line:
            q.line_spacing = Pt(line)
        if center:
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    size = {"heading 1": 18, "heading 2": 15, "heading 3": 13, "heading 4": 12}
    style = {}
    for s in doc.styles:
        if s.type == 1:
            name = (s.name or "").lower()
            style[s.name] = s
            face(s, size=size.get(name), bold=True if name in size else None)
    for n in ("First Paragraph", "Body Text"):
        style[n].font.size = Pt(11.5)
        style[n].paragraph_format.line_spacing = 1.35
    for n in ("Figure Title", "Table Title", "Figure Text", "Table Note"):      # 圖表文字用較小的黑體，與正文的明體區分
        face(style[n], "Arial", "微軟正黑體", 9, n.endswith("Title"))
    space(style["Figure Image"], 20, 5, center=True, keep=True)
    space(style["Figure Title"], 0, 2, 12.5, center=True, keep=True)
    space(style["Figure Text"], 0, 20, 12, 1.0)
    space(style["Table Title"], 20, 4, 12.5, center=True, keep=True)
    space(style["Table Note"], 2, 20, 12, 0.4)
    style["Source Code"].paragraph_format.keep_together = True          # 演算法不跨頁，並用等寬字型對齊步驟
    style["Source Code"].paragraph_format.line_spacing = Pt(12)
    for s in doc.styles:
        if s.name == "Verbatim Char":
            face(s, "Courier New", "微軟正黑體", 7.8)
    for q in doc.paragraphs:
        n = q.style.name
        if n in ("Figure Text", "Table Note"):
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER if width(q.text) < (45 if n == "Figure Text" else 50) else WD_ALIGN_PARAGRAPH.JUSTIFY
    for n, s in enumerate(doc.inline_shapes, 1):
        w = Cm(14.1 if n in (2, 3, 13) else 16.4)         # 較高的圖略縮，可以與另一個圖表排在同一頁
        s.width, s.height = w, int(s.height * w / s.width)
    for b in doc.tables:
        b.alignment = WD_TABLE_ALIGNMENT.CENTER
        pr = b._tbl.tblPr
        for old in pr.findall(qn("w:tblBorders")):
            pr.remove(old)
        edge = OxmlElement("w:tblBorders")
        for side in ("top", "bottom"):
            e = OxmlElement(f"w:{side}")
            for a, v in (("val", "single"), ("sz", "10"), ("space", "0"), ("color", "000000")):
                e.set(qn(f"w:{a}"), v)
            edge.append(e)
        look = pr.find(qn("w:tblLook"))                   # 依OOXML規定，框線須排在tblLook之前
        look.addprevious(edge) if look is not None else pr.append(edge)
        while len(b._tbl.tblGrid) < len(b._tbl.tr_lst[0].tc_lst):      # 自然寬度的表格，pandoc沒有寫出欄位定義
            b._tbl.tblGrid.append(OxmlElement("w:gridCol"))
        size, grid = pr.find(qn("w:tblW")), b._tbl.tblGrid.findall(qn("w:gridCol"))
        if float(size.get(qn("w:w"))) == 0:               # 自然寬度的表格：依各欄最長的內容設定欄寬
            letters = lambda c: width("".join(x.text or "" for x in c._tc.iter(qn("w:t")))) + 0.6 * sum(len(x.text or "") for x in c._tc.iter() if x.tag.endswith("math}t"))
            wide = [180 * (max(letters(r.cells[j]) for r in b.rows) + 1.5) for j in range(len(grid))]
        else:                                             # 折行的表格：欄寬合計等於版面寬度
            wide = [float(g.get(qn("w:w"))) for g in grid]
            wide = [v / sum(wide) * WIDTH for v in wide]
        wide = [round(v) for v in wide]
        size.set(qn("w:w"), str(sum(wide)))
        size.set(qn("w:type"), "dxa")
        fixed = OxmlElement("w:tblLayout")                # 欄寬固定，不由Word重新調整
        fixed.set(qn("w:type"), "fixed")
        for old in pr.findall(qn("w:tblLayout")):
            pr.remove(old)
        edge.addnext(fixed)
        for g, v in zip(grid, wide):
            g.set(qn("w:w"), str(v))
        for r in b.rows:
            for c, v in zip(r.cells, wide):
                c.width = v * 635                         # 1/20點換算為EMU
        above = b._tbl.getprevious()                      # 表格的標題
        name = "".join(x.text or "" for x in above.iter(qn("w:t")))
        full = name.startswith(WHOLE)                     # 占滿一頁的表格，字與行距略小
        after, line, font = (3.6, 10.8, 8.3) if full else (7.5 if name.startswith(SPACED) else 1.5, 12.5, 9)
        for i, row in enumerate(b.rows):
            if i == 0:
                row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for c in row.cells:
                if i == 0:
                    tc = c._tc.get_or_add_tcPr()
                    for old in tc.findall(qn("w:tcBorders")):
                        tc.remove(old)
                    e, x = OxmlElement("w:tcBorders"), OxmlElement("w:bottom")
                    for a, v in (("val", "single"), ("sz", "6"), ("space", "0"), ("color", "000000")):
                        x.set(qn(f"w:{a}"), v)
                    e.append(x)
                    tc.append(e)
                for q in c.paragraphs:
                    q.paragraph_format.space_before = Pt(0.5 if full else 1.5)
                    q.paragraph_format.space_after = Pt(after)
                    q.paragraph_format.line_spacing = Pt(line)
                    for x in q.runs:
                        x.font.size = Pt(font)
    out.unlink()
    arrange(doc)
    return doc


if __name__ == "__main__":
    main()

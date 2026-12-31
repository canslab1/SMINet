"""把論文每張圖與每個表的數據寫成一個Excel檔，每張圖表各一個工作表。只用標準函式庫，不需要openpyxl。

由build_paper.py在重畫全部圖之後呼叫；輸出為docs/論文/圖表數據.xlsx。

工作表的版面：第1列為標題，第2列為圖表說明，第3列為資料來源；第5列起為數據，各面板或各部分由左至右並排，中間空一欄。
"""
import re
import zipfile
from xml.sax.saxutils import escape

DATA, SOURCE = {}, {}                                      # {圖名或表號: [(區塊標題, 欄名, 各列), …]}與{圖名或表號: 資料來源}
GREEK = dict(alpha="α", beta="β", gamma="γ", delta="δ", epsilon="ε", varepsilon="ε", eta="η", lambda_="λ", mu="μ", nu="ν", pi="π", rho="ρ", sigma="σ", tau="τ", phi="φ", chi="χ", ell="ℓ")
STYLES = ["General", "#,##0", "#,##0.0", "#,##0.00", "#,##0.000", "#,##0.0000"]      # 樣式4起依序為這些數字格式


def keep(name, source, *blocks):
    """保存一張圖或一個表的數據；同一個名稱重複呼叫時取代先前的內容。"""
    DATA[name], SOURCE[name] = [(t, list(h), [list(r) for r in rows]) for t, h, rows in blocks], source


def survival(x):
    """各數值的個數，以及不小於該數值的比率：[(數值, 個數, 比率), …]。"""
    import numpy as np
    v, n = np.unique(np.asarray(x), return_counts=True)
    return list(zip(v.tolist(), n.tolist(), (n[::-1].cumsum()[::-1] / n.sum()).tolist()))


def plain(s):
    """把儲存格中的LaTeX符號改為一般文字。"""
    def math(m):
        t = re.sub(r"\\(?:text|mathrm|mathcal|bar)\s*\{?(\w+)\}?", r"\1", m[1])
        t = t.replace(r"\lceil", "⌈").replace(r"\rceil", "⌉").replace(r"\lambda", "λ").replace(r"\bar", "")
        t = re.sub(r"\\([a-z]+)", lambda k: GREEK.get(k[1], k[1]), t)
        return re.sub(r"[{}\\ ]", "", t)
    return re.sub(r"\$([^$]+)\$", math, s).strip()


def cell_value(s):
    """表格文字為單純的數字時傳回(數值, 小數位數)，否則傳回文字。"""
    t = s.replace("−", "-")
    if re.fullmatch(r"-?\d[\d,]*(\.\d+)?", t):
        d = len(t.split(".")[1]) if "." in t else 0
        return float(t.replace(",", "")) if d else int(t.replace(",", "")), d
    return s


def column(j):
    """第j欄（由0起算）的英文代號。"""
    s = ""
    j += 1
    while j:
        j, r = divmod(j - 1, 26)
        s = chr(65 + r) + s
    return s


def cell(i, j, v, style=0):
    """一個儲存格的XML；v為(數值, 小數位數)時依該位數顯示。"""
    if isinstance(v, tuple):
        v, style = v[0], 5 + v[1]
    if hasattr(v, "item"):
        v = v.item()
    at = f'r="{column(j)}{i}"' + (f' s="{style}"' if style else "")
    if v is None or v == "" or isinstance(v, float) and v != v:
        return ""
    if isinstance(v, bool):
        v = "是" if v else "否"
    if isinstance(v, (int, float)):
        return f"<c {at}><v>{v!r}</v></c>"
    return f'<c {at} t="inlineStr"><is><t xml:space="preserve">{escape(str(v))}</t></is></c>'


def sheet(title, note, source, blocks):
    """一個工作表的XML。"""
    size = lambda v: sum(2 if ord(c) > 255 else 1 for c in str(v[0] if isinstance(v, tuple) else round(v, 6) if isinstance(v, float) else v))
    grid, width, j = {}, {}, 0
    put = lambda i, k, v, s=0: grid.setdefault(i, []).append((k, cell(i, k, v, s)))
    for i, (v, s) in enumerate(((title, 1), (note, 3), (f"資料來源：{source}", 3)), 1):
        put(i, 0, v, s)
    for name, head, rows in blocks:
        put(5, j, name, 1)
        for k, h in enumerate(head):
            put(6, j + k, h, 2)
            width[j + k] = min(46, max([size(h), *(size(r[k]) for r in rows[:400] if k < len(r) and r[k] is not None)]) + 2)
        for i, r in enumerate(rows, 7):
            assert len(r) == len(head), (title, name, len(r), len(head))
            for k, v in enumerate(r):
                put(i, j + k, v)
        j += len(head) + 1
        width[j - 1] = 3
    cols = "".join(f'<col min="{k + 1}" max="{k + 1}" width="{w}" customWidth="1"/>' for k, w in sorted(width.items()))
    body = "".join(f'<row r="{i}">' + "".join(x for _, x in sorted(c)) + "</row>" for i, c in sorted(grid.items()))
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetViews><sheetView workbookViewId="0"><pane ySplit="6" topLeftCell="A7" activePane="bottomLeft" state="frozen"/>'
            f'</sheetView></sheetViews><sheetFormatPr defaultRowHeight="15"/><cols>{cols}</cols><sheetData>{body}</sheetData></worksheet>')


def write(path, sheets):
    """寫出Excel檔；sheets為[(工作表名稱, 標題, 說明, 資料來源, 區塊), …]。"""
    main, rel = "http://schemas.openxmlformats.org/spreadsheetml/2006/main", "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    head = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    n = range(1, len(sheets) + 1)
    font = '<font>{}<sz val="11"/><color rgb="{}"/><name val="Arial"/></font>'
    fonts = font.format("", "FF000000") + font.format("<b/>", "FF000000") + font.format("", "FF595959")
    xf = '<xf numFmtId="{}" fontId="{}" fillId="{}" borderId="{}" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1"/>'
    styles = [xf.format(0, 0, 0, 0), xf.format(0, 1, 0, 0), xf.format(0, 1, 2, 1), xf.format(0, 2, 0, 0), *(xf.format(164 + k, 0, 0, 0) for k in range(len(STYLES)))]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", head + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
                   + "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in n) + "</Types>")
        z.writestr("_rels/.rels", head + f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/_rels/workbook.xml.rels", head + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join(f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in n)
                   + f'<Relationship Id="rId{len(sheets) + 1}" Type="{rel}/styles" Target="styles.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", head + f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>' + "".join(f'<sheet name="{escape(s[0])}" sheetId="{i}" r:id="rId{i}"/>' for i, s in zip(n, sheets)) + "</sheets></workbook>")
        z.writestr("xl/styles.xml", head + f'<styleSheet xmlns="{main}"><numFmts count="{len(STYLES)}">' + "".join(f'<numFmt numFmtId="{164 + k}" formatCode="{f}"/>' for k, f in enumerate(STYLES)) + f'</numFmts><fonts count="3">{fonts}</fonts>'
                   '<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FFE8F1FC"/><bgColor indexed="64"/></patternFill></fill></fills>'
                   '<borders count="2"><border><left/><right/><top/><bottom/><diagonal/></border><border><left/><right/><top/><bottom style="thin"><color rgb="FF7F7F7F"/></bottom><diagonal/></border></borders>'
                   f'<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="{len(styles)}">{"".join(styles)}</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')
        for i, (_, *s) in zip(n, sheets):
            z.writestr(f"xl/worksheets/sheet{i}.xml", sheet(*s))


def export(path, figures, tables):
    """依論文的編號寫出全部圖與表。figures為[(檔名, 標題, 說明), …]，tables為[(標題, Markdown各列, 註), …]。"""
    out = []
    for name, title, text in figures:
        out.append((title.split("　")[0], title, text, SOURCE[name], DATA[name]))
    for title, rows, note in tables:
        k = title.split("　")[0]
        line = [[plain(c) for c in x.strip().strip("|").split("|")] for x in rows.strip().split("\n")]
        as_text = k in ("表1",)                              # 章節編號不是數值
        body = [("表格內容", line[0], [[c if as_text else cell_value(c) for c in r] for r in line[2:]])]
        out.append((k, title, note or "", SOURCE.get(k, "作者整理"), body + DATA.get(k, [])))
    write(path, out)
    print(path, len(out), "個工作表")

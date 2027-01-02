"""計算Word檔中每張圖表的位置，使其不跨頁，並排在頁首或頁尾；結果存於tools/word_layout.json，由paper_docx.py套用。

執行：python tools/paper_layout.py [暫存檔]      需要macOS與Microsoft Word；Word第一次讀取暫存檔時，會要求授與存取權
作法：Word沒有自動排到頁首或頁尾的功能，因此先由Word量出正文各段的位置與每個圖表的高度，再逐頁決定頁首與頁尾各放哪一個，最後回到Word驗證。論文的文字或圖表改變後須重新執行。
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_docx import GAP, LAYOUT, WHOLE, body_mark, build, place_blocks, take_blocks  # noqa: E402

TOP, HEIGHT = 65.2, 711.5                                  # 版面上緣與高度（點）
LEAST = 115                                                # 有圖表的頁面，至少保留的正文高度（點）
SCRIPT = '''on run argv
	set nm to item 2 of argv
	tell application "Microsoft Word"
		with timeout of 280 seconds
			open file name (item 1 of argv)
			set d to document nm
			repaginate d
			set out to ""
			repeat with i from 3 to count of argv
				set r to collapse range (text object of bookmark (item i of argv) of d) direction collapse start
				set out to out & (item i of argv) & " " & (get range information r information type active end page number) & " " & (get range information r information type vertical position relative to page) & linefeed
			end repeat
			close d saving no
			return out
		end timeout
	end tell
end run'''


def bookmark(p, name, k):
    """在段落p的開頭加入書籤。"""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls, qn
    at = 1 if p.find(qn("w:pPr")) is not None else 0
    p.insert(at, parse_xml(f'<w:bookmarkEnd {nsdecls("w")} w:id="{k}"/>'))
    p.insert(at, parse_xml(f'<w:bookmarkStart {nsdecls("w")} w:id="{k}" w:name="{name}"/>'))


def measure(arrange, names, path):
    """以arrange安排文件、存檔並由Word開啟，傳回各書籤的{名稱: (頁, 高度)}。"""
    build(arrange).save(str(path))
    r = subprocess.run(["osascript", "-e", SCRIPT, str(path), path.name, *names], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return {a: (int(b), float(c)) for a, b, c in (x.split() for x in r.stdout.strip().split("\n"))}


def heights(path, keys):
    """各圖表含外框的高度：每個圖表各占一頁，量其後段落的位置。"""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    def arrange(doc):
        blocks, body = take_blocks(doc)
        for x in body[1:]:
            x.getparent().remove(x)
        for k, (_, box, _) in enumerate(blocks):
            body[0].addprevious(box)
            q = parse_xml(f'<w:p {nsdecls("w")}><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/></w:pPr></w:p>')
            body[0].addprevious(q)
            bookmark(q, f"b{k}", 1000 + k)
            body[0].addprevious(parse_xml(f'<w:p {nsdecls("w")}><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/></w:pPr><w:r><w:br w:type="page"/></w:r></w:p>'))
    at = measure(arrange, [f"b{k}" for k in range(len(keys))], path)
    first = at["b0"][0]
    assert all(at[f"b{k}"][0] == first + k for k in range(len(keys))), at
    return {key: at[f"b{k}"][1] - TOP for k, key in enumerate(keys)}


def flow(path, n):
    """沒有圖表時，正文各段落在連續版面上的起點。"""
    def arrange(doc):
        for k, x in enumerate(take_blocks(doc)[1]):
            bookmark(x, f"p{k}", 1000 + k)
    at = measure(arrange, [f"p{k}" for k in range(n)], path)
    return [(at[f"p{k}"][0] - 1) * HEIGHT + at[f"p{k}"][1] - TOP for k in range(n)]


def assign(blocks, tall, start):
    """逐頁安排：[(圖表, 位置, 錨定的段落), …]。已經提到的圖表優先排在頁首，本頁才提到的排在頁尾。"""
    gap, queue, out, s = GAP / 20, [b for b in blocks if b[0] not in WHOLE], [], 0.0
    origin = {k: start[at] if at < len(start) else start[-1] for k, at in blocks}
    while queue:
        room, put = HEIGHT, []
        for place in ("top", "bottom"):
            if not queue:
                break
            k = queue[0][0]
            need = tall[k] + gap
            late = origin[k] > s + 1                       # 本頁才提到
            if place == "top" and late and not (len(queue) > 1 and origin[queue[1][0]] <= s + HEIGHT - need - tall[queue[1][0]] - gap and room - need - tall[queue[1][0]] - gap >= LEAST):
                continue
            if room - need >= LEAST and origin[k] <= s + room - need:
                room -= need
                put.append((k, place))
                queue.pop(0)
        begun = lambda: [i for i, c in enumerate(start) if s - 1 <= c < s + room - 24]      # 由本頁開始的段落
        here = begun()
        while put and not here and s <= start[-1]:        # 本頁剩下的版面沒有段落由此開始，圖表無處錨定：把最後排入的圖表留到下一頁
            k = put.pop()[0]
            queue.insert(0, next(b for b in blocks if b[0] == k))
            room += tall[k] + gap
            here = begun()
        here = here or [len(start) - 1]                    # 正文已經結束：錨定於最後一段
        for j, (k, place) in enumerate(put):
            out.append([k, place, here[min(j, len(here) - 1)]])
        s += room
    return out


def check(path, keys, tall, where):
    """套用位置後由Word驗證；傳回[(圖表, 頁, 與應有位置的差距, 是否在同一頁之內), …]。"""
    from docx.oxml.ns import qn

    def arrange(doc):
        place_blocks(doc)
        for k, box in enumerate(x for x in doc.element.body if x.tag == qn("w:tbl")):
            p = box.findall(".//" + qn("w:p"))
            bookmark(p[0], f"c{k}", 3000 + k)
            bookmark(p[-1], f"d{k}", 5000 + k)
    at = measure(arrange, [f"{s}{k}" for s in "cd" for k in range(len(keys))], path)
    return [(key, at[f"c{k}"][0], round(at[f"c{k}"][1] - TOP - (0 if where[key] == "top" else HEIGHT - tall[key]), 1), at[f"c{k}"][0] == at[f"d{k}"][0]) for k, key in enumerate(keys)]


def main():
    """量測、安排、驗證並修正，最後存檔。"""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir()) / "sminet_layout_test.docx"
    info = {}

    def look(doc):
        b, body = take_blocks(doc)
        info.update(blocks=[(k, at) for k, _, at in b], n=len(body), mark=body_mark(body))
    build(look)
    keys = [k for k, _ in info["blocks"]]
    tall = heights(path, keys)
    plan = {k: [p, a] for k, p, a in assign(info["blocks"], tall, flow(path, info["n"]))}
    where = {k: p for k, (p, _) in plan.items()} | {k: "top" for k in WHOLE}
    for turn in range(8):
        LAYOUT.write_text(json.dumps({"正文指紋": info["mark"], "圖表": {**plan, **{k: ["page", 0] for k in keys if k in WHOLE}}}, ensure_ascii=False, indent=1), "utf-8")
        seen = check(path, keys, tall, where)
        spot = [(p, where[k]) for k, p, *_ in seen]
        bad = [k for j, (k, p, gap, one) in enumerate(seen) if abs(gap) > 12 or not one or spot[j] in spot[:j]]
        print(f"第{turn + 1}次：須調整", bad)
        if not bad:
            break
        for k in bad[:1]:                                 # 由前往後修正：改以下一段錨定，圖表因此移到下一頁
            plan[k][1] += 1
    print("、".join(f"{k}第{p}頁{'首' if where[k] == 'top' else '尾'}" for k, p, *_ in seen))


if __name__ == "__main__":
    main()

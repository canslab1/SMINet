"""README所引用的檢測與量測數字，是否與結果檔相符，且結果檔是否由目前的程式產生。

用法（在專案根目錄執行）：
    python tools/check_results.py         列出不符之處；有不符時結束碼為1

數字的來源：
    verification/驗證結果.json     verify.py的輸出
    verification/量測結果.json     measure.py的輸出
    verification/穩固性結果.json   robustness.py的輸出
    sync_spec.check()              條文、引文與符號對照的個數，直接計算
"""
from __future__ import annotations
import hashlib
import io
import json
import math
import sys
import tokenize
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(root=ROOT):
    """模型程式的指紋：取core、reference與analysis的全部語彙，略去註解、說明文字與空行，因此只改註解時不變。"""
    h = hashlib.sha256()
    skip = (tokenize.COMMENT, tokenize.NL, tokenize.ENCODING, tokenize.ENDMARKER)
    for f in sorted(x for d in ("core", "reference", "analysis") for x in (root / "sminet" / d).glob("*.py")):
        h.update(f.name.encode())
        last = tokenize.NEWLINE
        for t in tokenize.tokenize(io.BytesIO(f.read_bytes()).readline):
            if t.type in skip:
                continue
            if not (t.type == tokenize.STRING and last in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)):      # 自成一行的字串即說明文字
                h.update(f"{'' if t.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT) else t.string}\0{tokenize.tok_name[t.type]}\n".encode())
            last = t.type
    return h.hexdigest()[:16]


def r(x, d=0):
    """四捨五入到小數d位；以十進位計算，因此6.5得7，而不是Python預設的6。"""
    return f"{Decimal(str(x)).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP):,}"


def phrases(V, M, R, S):
    """README應該出現的語句：[(節的標題, 語句), …]。V、M、R、S依序為檢測、量測、穩固性的結果與sync_spec的統計。"""
    out = []

    def add(section, *texts):
        out.extend((section, x) for x in texts)
    v = {k.split(" ")[0]: x for k, x in V.items() if k != "程式指紋"}
    est = {k: x.split("（")[0].split("±") for k, x in v["9"]["估計"].items()}
    say = lambda k, d=3: r"=" + r(est[k][0], d) + r"\pm" + r(est[k][1], d)
    z = max(abs(float(x.split("z=")[1].rstrip("）"))) for x in v["9"]["估計"].values())
    g, e, o = v["6"], v["6b"], v["8"]
    ks = o["各項KS"]
    # ---- 檢測 ----
    add("## 9.", f"{len(v)}項檢測與全部自動化測試均已通過", f"{v['12']['案例數']}組比對",
        f"{v['1a']['規範條數']}條條文、{v['1b']['參數個數']}個參數、{v['1c']['列數']}個角色與{v['1e']['步驟數']}個執行步驟", f"等{v['1f']['項目數']}項共用的常數",
        f"以{v['1f']['刻意改錯被發現'].split('/')[1]}種刻意改錯的常數測試",
        f"{v['4']['恰違反一條之見證'].split('/')[1]}個見證結構各自恰好違反一條", f"另有{v['4']['子句之見證'].split('/')[1]}個結構分別只違反",
        f"{r(v['3']['結構總數'])}個窮舉結構中，有{v['3']['滿足全部公理']}個滿足全部公理", f"以{v['2']['反例被攔截'].split('/')[1]}個反例測試", f"定義域之外的{v['2b']['域外輸入']}種人口數與種子",
        f"在{r(v['7']['截斷等價性窮舉數'])}個組合上窮舉成立", f"另以{v['7b']['刻意錯誤被發現'].split('/')[1]}種刻意造成的錯誤測試",
        "不可能違反" + "與".join(v["3"]["此規模下不可能違反"]),
        f"對{r(v['5']['結構數'])}個隨機擾動的結構", f"{v['5']['觸及公理數']}條公理全部曾被觸發", f"有{r(v['5']['比對份額之結構數'])}個屬於D-04",
        f"{r(g['案例數'])}次生成中，{r(g['可行案例'])}次可行且逐元素相同，{g['兩者皆判不可行']}次由兩者同時判為不可行",
        f"另以{r(e['參數組數'])}組極端但合法的參數測試", f"{r(e['逐元素相同且滿足全部公理'])}組可行", f"{e['不可行']}組由前置條件判為不可行",
        f"{S['條文']}個條文區塊與{S['參數']}個參數說明", f"{S['引文']}則引文與{S['符號對照']}項符號對照", f"{v['1e']['步驟數']}個步驟與{v['1e']['亂數流數']}條亂數流",
        f"注入{v['11']['被偵測之錯誤'].split('/')[1]}種錯誤", f"{v['10']['結果種類']}種結果的理論機率，{r(v['10']['模擬次數'])}次模擬的卡方$`p={r(v['10']['卡方p值'], 2)}`$",
        r"$`\hat\alpha" + say("alpha（非業務員）"), r"業務員$`\hat\alpha" + say("alpha（業務員）"), r"$`\hat\beta" + say("beta"), r"$`\hat\gamma" + say("gamma"),
        r"$`\hat\mu" + say("mu（一般上班族）"), f"偏差都在{r(z, 1)}個標準誤之內", f"共{o['檢定數']}項，最小$`p`$值為{r(o['最小p值'], 4)}", f"門檻為{r(o['Bonferroni門檻'], 5)}",
        f"檢查{len(ks)}種$`p`$值", f"最小的$`p`$值為{r(min(ks.values()), 2)}")
    add("### 8.3", f"{r(v['3']['結構總數'])}個結構上經過窮舉", f"以{r(g['案例數'])}組案例比對主程式與字面實作，其中{r(g['可行案例'])}組逐元素相同，{g['兩者皆判不可行']}組由兩者同時判為不可行",
        f"另有{r(e['參數組數'])}組極端參數", f"以{v['12']['案例數']}組案例比對，人口為{v['12']['人口規模']}人")
    # ---- 表5與表6：N=10,000的3次實現 ----
    w = [x for x in v["13"]["結果"] if x["N"] == M["人口"]]
    visit = [100 * sum(x["十五歲以上造訪數0至4以上"][j] for x in w) / len(w) for j in range(5)]
    more = sum(visit[2:])
    add("## 9.", f"| 0（未外出） | {r(visit[0], 1)}% |", f"| 1 | {r(visit[1], 1)}% |", f"| 2以上合計 | {r(more, 1)}% |", f"| 　2 | {r(visit[2], 1)}% |", f"| 　3 | {r(visit[3], 1)}% |",
        f"| 　4以上 | {r(visit[4], 1)}% |", f"造訪2個以上的合計為{r(more, 1)}%，比調查的19.9%高{r(more - 19.9, 1)}個百分點")
    row = lambda name, f: add("## 9.", f"| {name} | " + " | ".join(f(x) for x in w) + " |")
    pct = lambda k, d=1: lambda x: r(100 * x[k], d) + "%"
    num = lambda k, d: lambda x: r(x[k], d)
    kinds = lambda x: "／".join(map(str, x["營業家庭數_保母家_工作室_家庭商店"]))
    row("15歲以上外出率（不含機構住民）", pct("十五歲以上外出率"))
    row("平均固定／隨機分身點數", lambda x: f"{r(x['平均固定數'], 3)}／{r(x['平均隨機數'], 3)}")
    row("未實現造訪數", num("未實現", 0))
    row("開放場所供需比", num("開放場所供需比", 2))
    row("額滿之開放場所比率", pct("額滿之開放場所比率"))
    row("保母家／居家工作室／家庭商店（戶）", kinds)
    row("每戶家庭商店之顧客數", num("每家庭商店顧客", 1))
    row("接觸度平均數", num("接觸度平均", 1))
    row("接觸度中位數", num("接觸度中位數", 0))
    row("接觸度中位數，營業家庭之同住者", lambda x: r(x["接觸度中位數_營業家庭_一般家庭"][0]))
    row("接觸度最大值", num("接觸度最大", 0))
    row("緊密接觸度平均數", num("緊密接觸度平均", 1))
    row("緊急狀態之接觸度平均數（D-15）", num("緊急狀態接觸度平均", 2))
    row("業務員占人口之比率", pct("業務員占人口"))
    row("業務員占超級節點之比率", pct("業務員占超級節點"))
    row("業務員成為超級節點之機率", pct("業務員成為超級節點之機率"))
    ratio = [x["接觸度最大"] / x["接觸度中位數"] for x in w]
    add("## 9.", f"最大值約為中位數的{r(min(ratio))}至{r(max(ratio))}倍")
    # ---- 量測 ----
    a, b, c, t, s = M["廣義固定場所"], M["營業家庭"], M["第三套實作"], M["小世界特性"], M["容量供需"]
    x = lambda q, k, who="預設": q[k][who][0]
    pm = lambda q, k, d: r(q[k]["差"][0], d) + "±" + r(q[k]["差"][1], d)
    add("## 9.", f"緊密接觸度的平均數由{r(x(a, '緊密接觸度', '無廣義'), 1)}人增為{r(x(a, '緊密接觸度'), 1)}人",
        f"國小學生由{r(x(a, '國小學生緊密接觸度', '無廣義'), 1)}人增為{r(x(a, '國小學生緊密接觸度'), 1)}人",
        f"平均接觸度由{r(x(a, '平均接觸度', '無廣義'), 1)}人增為{r(x(a, '平均接觸度'), 1)}人（差{pm(a, '平均接觸度', 1)}）", f"中位數同為{r(x(a, '接觸度中位數'))}人",
        f"平均接觸度由約{r(x(a, '平均接觸度'))}人降至{r(x(a, '緊急狀態'), 1)}人",
        f"每次含{r(x(b, '家庭商店戶數'))}戶家庭商店與{r(x(b, '居家工作室戶數'))}戶居家工作室", f"沒有顯著差異（＋{pm(b, '平均接觸度', 1)}人）",
        f"中位數由{r(x(b, '接觸度中位數', '無營業'), 1)}人略增為{r(x(b, '接觸度中位數'), 1)}人", f"家庭商店同住者的接觸度中位數為{r(x(b, '家庭商店同住者中位數'))}人，一般家庭則為{r(x(b, '一般家庭同住者中位數'))}人",
        f"平均接觸度由{r(x(b, '未外出者', '無營業'), 1)}人增為{r(x(b, '未外出者'), 1)}人，其中家庭商店的同住者為{r(x(b, '家庭商店未外出者'), 1)}人",
        f"平均有{r(x(b, '每戶家庭商店顧客'), 1)}名顧客，與條件相同的獨立小店（{r(x(b, '獨立小店顧客'), 1)}名）相近", f"平均每戶只有{r(x(b, '每戶家庭商店員工'), 2)}名員工到班",
        f"約{'零一二三四五六七八九'[int(r(10 * M['小店只有1個職位的比率']))]}成的小店只有1個職位", f"居家工作室同住者的接觸度中位數為{r(x(b, '居家工作室同住者中位數'))}人",
        f"重新比對{c['案例數']}組，結果仍完全一致，其中{c['相同']}組逐元素相同，{c['同為不可行']}組同時判為不可行",
        f"{r(100 * t['最大連通分量占人口比例'])}%的人口同屬最大的連通分量，其餘{r(100 - 100 * t['最大連通分量占人口比例'])}%", f"平均群聚係數為{r(t['接觸圖平均群聚係數（抽樣）'], 2)}（抽樣{r(t['群聚係數的抽樣人數'])}人）",
        f"期望值只有{r(t['接觸圖密度'], 2)}", f"平均路徑長度為{r(t['接觸圖平均路徑長度（抽樣）'], 2)}步（抽樣{r(t['路徑長度的抽樣對數'])}對）",
        rf"\ln\langle d\rangle={r(t['同規模隨機圖之平均路徑長度 lnN/ln⟨d⟩'], 2)}`$")
    add("## 9.", f"單由抽樣造成的標準差約為{r(R['基準']['群聚係數的抽樣誤差']['平均'], 3)}與{r(R['基準']['平均路徑長度的抽樣誤差']['平均'], 2)}步")
    lo, hi = s["額滿比率第5與95百分位"]
    lost = lambda n: "{:,}".format(n).replace(",", "{,}")
    rate = {int(k): y for k, y in s["出現未實現造訪的次數與模擬次數"].items()}
    add("（六）容量的供需", f"平均{r(s['每人隨機分身點數'], 2)}個隨機分身點", f"理論供給為每人{r(s['每人理論供給'], 2)}次", f"中位數為{r(100 * s['額滿比率中位數'])}%，第5至95百分位為{r(100 * lo)}%至{r(100 * hi)}%",
        *(f"$`N={lost(n)}`$時為{r(100 * k / m)}%（{m}次）" for n, (k, m) in rate.items() if k),
        "與".join(f"$`N={lost(n)}`$的{m}次" for n, (k, m) in rate.items() if not k))
    # ---- 穩固性：高低等判斷也由結果決定，因此結論改變時同樣會被發現 ----
    base, one, model, world, team = R["基準"], R["逐一改變"], R["對照模型"], R["全域"], R["部門規模上限"]
    mean, mid, close, fw = "平均接觸人數", "接觸人數中位數", "緊密接觸人數", "業務員占超級節點"
    q, nets, sets = world["分位數"], f"{len(R['基準各網絡'][mean])}個{r(R['人口'])}人的網絡", f"{r(world['抽樣數'])}組設定"
    share, always = R["預設"]["業務員占人口"][0], world["平均高於中位數的比率"]
    ends = lambda k: [f"{x:g}" for x in one[k]["範圍"]]
    low, high = lambda k, i: one[k]["低"][i][0], lambda k, i: one[k]["高"][i][0]
    g, a, w, v = "偏好依附指數γ", "造訪指數α", "大型型別的權重（倍）", "業務員造訪指數α"
    move = max(abs(f(w, mean) / R["預設"][mean][0] - 1) for f in (low, high))
    alone = [x["獨居老人占人口"] for x in V["13 規模與湧現性質"]["結果"] if x["N"] >= 10000]
    add("## 10.", f"整理為{len(one)}個調整量", f"每種設定{R['種子數']}個{r(R['人口'])}人的網絡", f"產生{sets}",
        f"生成{nets}，平均接觸度為{r(base[mean]['平均'], 1)}人，中位數為{r(base[mid]['平均'], 1)}人，網絡之間的標準差分別為{r(base[mean]['標準差'], 1)}與{r(base[mid]['標準差'], 1)}人",
        f"平均數仍有{r(model['無偏好依附'][mean][0], 1)}人，中位數則為{r(model['無偏好依附'][mid][0], 1)}人", f"在同時改變的{sets}中{'全部' if always == 1 else f'有{r(100 * always)}%'}成立",
        f"平均數的範圍為{r(q[mean][1])}至{r(q[mean][5])}人，中位數為{r(q[mid][1])}至{r(q[mid][5])}人",
        f"業務員約占人口的{r(100 * base['業務員占人口']['平均'], 1)}%，在超級節點中平均占{r(100 * base[fw]['平均'])}%（{nets}），因此{'多數' if base[fw]['平均'] < 0.5 else '少數'}超級節點不是業務員",
        f"改為與其他人相同的{ends(v)[1]}，占比降至{r(100 * high(v, fw), 1)}%，{'低於' if high(v, fw) < share else '不低於'}業務員占人口的比率",
        f"只移除偏好依附，占比降至{r(100 * model['無偏好依附'][fw][0], 1)}%",
        f"占比的範圍為{r(100 * q[fw][1])}%至{r(100 * q[fw][5])}%，只有{r(100 * world['業務員占超級節點高於占人口的比率'])}%的設定高於業務員占人口的比率",
        f"由{ends(g)[0]}增為{ends(g)[1]}時，平均接觸度由{r(low(g, mean))}人增為{r(high(g, mean))}人", f"由{ends(a)[1]}降為{ends(a)[0]}時，由{r(high(a, mean))}人增為{r(low(a, mean))}人",
        f"由29人改為99人時，平均緊密接觸度由{r(team['29'][close][0], 1)}人增為{r(team['99'][close][0], 1)}人", f"大型型別的權重改為{ends(w)[0]}至{ends(w)[1]}倍時，平均數的變動約為{r(100 * move)}%",
        f"獨居老人占人口約{r(100 * sum(alone) / len(alone))}%")
    # ---- 供傳播模擬使用：該節重述第10節與人口規模分析的數字，因此同樣核對 ----
    size, here = R["規模"], str(R["人口"])
    rel = lambda n, k: size[n][k][0] / size[here][k][0]
    larger, smaller = [n for n in size if int(n) > int(here)], sorted((n for n in size if int(n) < int(here)), key=int, reverse=True)
    top = max(larger, key=int)
    drift = max(abs(rel(n, k) - 1) for n in larger for k in (mid, close, "最大連通群體"))
    need = (1.96 * base[mean]["標準差"] / (0.02 * base[mean]["平均"])) ** 2      # 95%信賴區間的半寬為平均數的2%時所需的網絡數
    add("## 供傳播模擬使用", f"{nets}，接觸度的平均數為{r(base[mean]['平均'], 1)}人，中位數為{r(base[mid]['平均'], 1)}人",
        f"人口由{r(here)}人增為{r(top)}人時，接觸度的中位數、緊密接觸度與連通程度的變化都在{math.ceil(100 * drift)}%以內，平均接觸度增加{r(100 * (rel(top, mean) - 1))}%",
        "，".join(f"{r(n)}人時{'' if i else '平均接觸度'}低{r(100 * (1 - rel(n, mean)))}%" for i, n in enumerate(smaller)),
        f"在網絡之間的標準差為{r(base[mean]['標準差'], 1)}人", f"約需{r(need)}個網絡",
        f"由{ends(g)[0]}增為{ends(g)[1]}時，平均接觸度由{r(low(g, mean))}人增為{r(high(g, mean))}人")
    return out


def section(text, title):
    """README中以title起首的一節，到下一個同級標題或下一個粗體編號段落為止。"""
    if title.startswith("#"):
        level = title.split(" ")[0]
        a = text.index("\n" + title) + 1
        ends = [text.find("\n" + "#" * n + " ", a) for n in range(2, len(level) + 1)]
    else:
        a = text.index(title)
        ends = [text.find("\n**（", a), text.find("\n#", a)]
    return text[a:min((x for x in ends if x > 0), default=len(text))]


def check(root=ROOT):
    """回傳(核對的語句數, 不符之處)。"""
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    import sync_spec
    text = (root / "README.md").read_text("utf-8")
    source = {"驗證結果": "verify.py", "量測結果": "measure.py", "穩固性結果": "robustness.py"}
    V, M, R = (json.loads((root / "verification" / f"{n}.json").read_text("utf-8")) for n in source)
    now = fingerprint(root)
    bad = [f"{n}.json由不同的程式產生，請重新執行{f}" for (n, f), x in zip(source.items(), (V, M, R)) if x.get("程式指紋") != now]
    bad += [f"{k}沒有通過" for k, x in V.items() if isinstance(x, dict) and not x["pass"]]
    want = phrases(V, M, R, sync_spec.check()[0])
    bad += [f"{s}沒有「{x}」" for s, x in want if x not in section(text, s)]
    return len(want), bad


def main():
    """命令列入口；回傳結束碼。"""
    n, bad = check()
    print(f"核對{n}處數字")
    print("相符" if not bad else "\n".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

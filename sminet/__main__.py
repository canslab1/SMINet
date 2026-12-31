"""命令列：python -m sminet [gui | generate]"""
from __future__ import annotations
import argparse
import sys


def main(argv=None):
    """解析命令列並執行。無子命令時開啟介面；generate則直接輸出檔案。結束碼：0成功、1有公理不成立、2無法生成。"""
    ap = argparse.ArgumentParser(prog="sminet", description="社會分身點二分網絡的生成、視覺化與驗證")
    sub = ap.add_subparsers(dest="command")
    sub.add_parser("gui", help="開啟圖形介面（預設）")
    g = sub.add_parser("generate", help="不開視窗，直接生成網絡並輸出資料表與圖表")
    g.add_argument("-n", "--population", type=int, default=10000)
    g.add_argument("-s", "--seed", type=int, default=1)
    g.add_argument("-o", "--out", required=True, help="輸出資料夾")
    g.add_argument("--csv", action="store_true", help="另外輸出CSV")
    g.add_argument("--charts", action="store_true", help="另外輸出四頁驗證圖表")
    g.add_argument("--graphml", action="store_true", help="另外輸出GraphML")
    a = ap.parse_args(argv)
    if a.command != "generate":
        from .gui.app import main as gui
        return gui(sys.argv[:1])
    from pathlib import Path
    from .analysis.session import run
    from .core.generator import Infeasible
    from .core.params import Params
    from .storage import export_graphml, save_run
    try:
        s = run(Params(), a.population, a.seed)
    except (Infeasible, ValueError) as e:
        print(f"無法生成：{e}", file=sys.stderr)
        return 2
    out = Path(a.out)
    save_run(out, s.world, s.params, s.seed, s.lost, csv=a.csv)
    if a.graphml:
        export_graphml(out / "network.graphml", s.graph)
    if a.charts:
        from .charts import setup_fonts
        from .charts.export import export_charts
        setup_fonts()
        export_charts(s, out)
    ok = sum(v is True for v in s.axioms.values())
    print(f"{s.world.N:,}人、{s.world.M:,}個場所、{len(s.world.mi):,}個分身點；未實現造訪{s.lost:,}次；公理成立{ok}/{len(s.axioms)}；輸出至{out}")
    return 0 if ok == len(s.axioms) else 1


if __name__ == "__main__":
    sys.exit(main())

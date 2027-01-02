"""不開視窗直接輸出各頁圖表；進階分析的兩頁與政策情境只在已經算過時才輸出。"""
from __future__ import annotations
from pathlib import Path
from matplotlib.figure import Figure
from .advanced import ready
from .figures import EXTRA, LAYOUT, PAGES, POLICY, draw_page
from .theme import LIGHT


def export_charts(session, folder, theme=LIGHT, fmt="png"):
    """將各頁圖表存入folder，檔名為sminet_頁名.fmt；回傳檔案路徑。進階分析的兩頁與政策情境只在Session上已有結果時輸出，不在此時計算。"""
    out = []
    for page in [*PAGES, *(k for k in (*EXTRA, POLICY) if ready(session, k))]:
        fig = Figure(figsize=(16 if len(LAYOUT[page]) > 4 else 12, 8.4))
        draw_page(fig, page, session, theme)
        path = Path(folder) / f"sminet_{page}.{fmt}"
        fig.savefig(path, dpi=160, facecolor=theme.surface)
        out.append(path)
    return out

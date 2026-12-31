"""不開視窗直接輸出四頁驗證圖表。"""
from __future__ import annotations
from pathlib import Path
from matplotlib.figure import Figure
from .figures import LAYOUT, PAGES, draw_page
from .theme import LIGHT


def export_charts(session, folder, theme=LIGHT, fmt="png"):
    """將四頁圖表存入folder，檔名為sminet_頁名.fmt；回傳檔案路徑。"""
    out = []
    for page in PAGES:
        fig = Figure(figsize=(16 if len(LAYOUT[page]) > 4 else 12, 8.4))
        draw_page(fig, page, session, theme)
        path = Path(folder) / f"sminet_{page}.{fmt}"
        fig.savefig(path, dpi=160, facecolor=theme.surface)
        out.append(path)
    return out

"""圖表色票與字型。分類色依固定次序使用，並已通過色覺缺陷分離度檢驗；明暗兩套分別選定，不是自動反轉。"""
from __future__ import annotations
import logging
from dataclasses import dataclass
import matplotlib as mpl
from matplotlib import font_manager

CJK = ("PingFang TC", "Heiti TC", "Hiragino Sans GB", "Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC",
       "Source Han Sans TC", "WenQuanYi Zen Hei", "Arial Unicode MS")


@dataclass(frozen=True)
class Theme:
    """一套外觀的全部顏色。"""
    name: str
    surface: str
    plane: str
    ink: str
    ink2: str
    grid: str
    axis: str
    series: tuple          # 1藍（固定、熟識）、2橘（隨機、偶然）
    parts: tuple           # 時間份額四段：根、第一固定、第二固定、隨機
    good: str
    critical: str
    place: str             # 場所節點之中性色


LIGHT = Theme("light", "#ffffff", "#f9f9f9", "#191919", "#666666", "#e7e7e7", "#c2c2c2",
              ("#257de0", "#f47230"), ("#257de0", "#00b894", "#6a4ce2", "#f47230"), "#0aac23", "#dc3c3d", "#8a8a8a")
DARK = Theme("dark", "#191919", "#0b0b0b", "#efefef", "#9c9c9c", "#303030", "#474747",
             ("#338ced", "#e76624"), ("#338ced", "#00a888", "#9887ef", "#e76624"), "#0aac23", "#dc3c3d", "#8a8a8a")


def _weight_notice(record):
    """日誌過濾條件：略過「找不到相同字重」的提示，其餘照常顯示。"""
    return "Failed to find font weight" not in record.getMessage()


def setup_fonts():
    """選用系統內可用的中文字型；回傳實際採用的字型名稱（找不到時為None）。"""
    log = logging.getLogger("matplotlib.font_manager")     # 只略過「以相近字重代替」的提示；缺字型等其他警告照常顯示
    if _weight_notice not in log.filters:
        log.addFilter(_weight_notice)
    have = {f.name for f in font_manager.fontManager.ttflist}
    use = [f for f in CJK if f in have]
    mpl.rcParams["font.family"] = [*use[:1], "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
    mpl.rcParams["svg.fonttype"] = "none"
    mpl.rcParams["pdf.fonttype"] = 42
    return use[0] if use else None

"""圖表層：以matplotlib繪製各頁圖表，並計算單模投影（接觸關係圖與場所關係圖）、混合型態、網絡結構、摘要表、進階分析與政策情境；與介面無關，可在無視窗環境單獨使用。"""
from .figures import PAGES, draw_page
from .theme import DARK, LIGHT, setup_fonts

__all__ = ["DARK", "LIGHT", "PAGES", "draw_page", "setup_fonts"]

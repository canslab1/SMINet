"""圖表層：以matplotlib繪製網絡驗證圖表，與介面無關，可在無視窗環境單獨使用。"""
from .figures import PAGES, draw_page
from .theme import DARK, LIGHT, setup_fonts

__all__ = ["DARK", "LIGHT", "PAGES", "draw_page", "setup_fonts"]

"""應用程式進入點。"""
from __future__ import annotations
import sys
from PySide6.QtWidgets import QApplication
from ..charts import setup_fonts
from .main_window import MainWindow


def main(argv=None):
    """建立應用程式與主視窗，回傳結束碼。"""
    app = QApplication(sys.argv if argv is None else argv)
    app.setApplicationName("SMINet")
    app.setOrganizationName("canslab1")
    setup_fonts()
    win = MainWindow()
    win.show()
    return app.exec()

"""背景執行緒：生成與分析網絡、執行進階分析與政策情境時保持介面可操作，並支援中止。"""
from __future__ import annotations
import traceback
from PySide6.QtCore import QThread, Signal
from ..analysis.session import STAGES, Session, run
from ..core.generator import Infeasible
from ..storage import load_run

WEIGHT = (55, 8, 17, 8, 12)      # 各階段約略耗時百分比，僅用於進度條


class Cancelled(Exception):
    """使用者要求中止。"""
    pass


class SessionThread(QThread):
    """執行一次模擬（job為參數、人口、種子），或讀取既有資料夾（job為路徑）。"""
    progressed = Signal(int, str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job, self._stop, self._last = job, False, -1

    def cancel(self):
        """要求中止；於下一次回報進度時生效。"""
        self._stop = True

    def _progress(self, stage, x):
        """將階段與階段內進度換算為總百分比；已要求中止時拋出Cancelled。"""
        if self._stop:
            raise Cancelled
        v = int(sum(WEIGHT[:stage]) + WEIGHT[stage] * x)
        if v != self._last:
            self._last = v
            self.progressed.emit(v, STAGES[stage])

    def run(self):
        """執行緒主體：成功時發出succeeded，任何失敗都以failed回報原因。"""
        try:
            if isinstance(self.job, tuple):
                s = run(*self.job, progress=self._progress)
            else:
                w, p, seed, lost = load_run(self.job)
                s = Session(p, w, seed, lost, None).analyse(self._progress)
            self.succeeded.emit(s)
        except Cancelled:
            self.failed.emit("")
        except Infeasible as e:
            self.failed.emit(f"此參數與人口的組合無法生成網絡。\n{e}\n\n請提高人口數或更換種子。")
        except (ValueError, OSError, KeyError) as e:
            self.failed.emit(str(e))
        except Exception:                                 # 非預期錯誤：完整呈現，不隱藏
            self.failed.emit(traceback.format_exc())


class TaskThread(QThread):
    """在背景執行一項分析。work是接受進度回報函式的函式；它自行保存結果，本類別只回報完成、中止或失敗。"""
    progressed = Signal(int)
    succeeded = Signal()
    failed = Signal(str)

    def __init__(self, work, parent=None):
        super().__init__(parent)
        self.work, self._stop, self._last = work, False, -1

    def cancel(self):
        """要求中止；於下一次回報進度時生效。"""
        self._stop = True

    def _progress(self, x):
        """將0至1的進度換算為百分比；已要求中止時拋出Cancelled。"""
        if self._stop:
            raise Cancelled
        v = int(100 * x)
        if v != self._last:
            self._last = v
            self.progressed.emit(v)

    def run(self):
        """執行緒主體：成功時發出succeeded；中止時以空字串、其他失敗以完整的錯誤訊息發出failed。"""
        try:
            self.work(self._progress)
            self.succeeded.emit()
        except Cancelled:
            self.failed.emit("")
        except Exception:                                 # 非預期錯誤：完整呈現，不隱藏
            self.failed.emit(traceback.format_exc())

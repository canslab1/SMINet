"""README第2.2節（六）、第8.3節、第9節、第10節與「供傳播模擬使用」一節的數字，須與檢測、量測及穩固性分析的結果檔相同，且結果須由目前的程式產生。"""
import json
import shutil
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_results  # noqa: E402


@pytest.fixture
def copy(tmp_path):
    """只含核對所需檔案的專案副本。"""
    shutil.copytree(ROOT / "sminet", tmp_path / "sminet", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "verification").mkdir()
    for f in ("README.md", "verification/驗證結果.json", "verification/量測結果.json", "verification/穩固性結果.json"):
        shutil.copy(ROOT / f, tmp_path / f)
    return tmp_path


def edit(path, old, new):
    t = path.read_text("utf-8")
    assert old in t, old
    path.write_text(t.replace(old, new, 1), "utf-8")


def test_numbers_match_results():
    n, bad = check_results.check()
    assert n > 100 and not bad, "\n".join(bad)


@pytest.mark.parametrize("old, new", [
    ("有148個滿足全部公理", "有149個滿足全部公理"),                    # 檢測結果
    ("| 接觸度最大值 | 1,740 |", "| 接觸度最大值 | 1,741 |"),            # 表6
    ("（差4.3±1.3）", "（差4.3±1.2）"),                                # 量測結果
    ("第5至95百分位為41%至65%", "第5至95百分位為41%至66%"),            # 第2.2節（六）
    ("人口為30至3,000人", "人口為30至4,000人"),                        # 第8.3節
    ("平均接觸度為87.4人", "平均接觸度為87.5人"),                      # 第10節
    ("占比降至1.2%，低於", "占比降至1.2%，不低於"),                    # 第10節的判斷
    ("接觸度的平均數為87.4人", "接觸度的平均數為87.5人"),              # 「供傳播模擬使用」一節
    ("1,000人時低41%", "1,000人時低40%"),                              # 同上，人口規模
])
def test_wrong_number_is_detected(copy, old, new):
    edit(copy / "README.md", old, new)
    assert len(check_results.check(copy)[1]) == 1


def test_stale_results_are_detected(copy):
    edit(copy / "sminet" / "core" / "generator.py", "# 〈最後一戶截尾", "# （註解改變）〈最後一戶截尾")
    assert not check_results.check(copy)[1]                             # 只改註解，結果仍然有效
    edit(copy / "sminet" / "core" / "generator.py", "size[m] -= c[m] - n", "size[m] -= c[m] - n - 1")
    assert len(check_results.check(copy)[1]) == 3


def test_changed_conclusion_is_detected(copy):
    """結果改變而README未更新時，數字與「低於」「全部成立」等判斷都會被指出。"""
    f = copy / "verification" / "穩固性結果.json"
    R = json.loads(f.read_text("utf-8"))
    R["逐一改變"]["業務員造訪指數α"]["高"]["業務員占超級節點"][0] = 0.05
    R["全域"]["平均高於中位數的比率"] = 0.9
    f.write_text(json.dumps(R, ensure_ascii=False), "utf-8")
    bad = check_results.check(copy)[1]
    assert len(bad) == 2 and "不低於" in "".join(bad) and "有90%成立" in "".join(bad)

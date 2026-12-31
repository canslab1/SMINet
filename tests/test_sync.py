"""README規範、程式註解與程式的互相轉換：可完整還原，且任一方遭竄改都會被發現。"""
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def copy(tmp_path):
    """專案副本；測試只修改副本。"""
    for d in ("sminet", "tools", "verification", "tests"):
        shutil.copytree(ROOT / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "README.md", tmp_path)
    return tmp_path


def run(folder, command):
    return subprocess.run([sys.executable, "-B", str(folder / "tools" / "sync_spec.py"), command], capture_output=True, text=True, encoding="utf-8",
                          env={"PYTHONIOENCODING": "utf-8", "PATH": ""})


def edit(path, old, new):
    t = path.read_text("utf-8")
    assert old in t, old
    path.write_text(t.replace(old, new, 1), "utf-8")


def snapshot(folder):
    return {f.relative_to(folder): f.read_bytes() for d in ("sminet", "verification") for f in (folder / d).rglob("*.py")}


def test_project_is_in_sync():
    r = run(ROOT, "check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_comments_can_be_rebuilt_from_readme(copy):
    """清空全部條文區塊與參數說明，再由README還原，程式檔須逐位元組相同。"""
    before = snapshot(copy)
    for f in before:
        t = re.sub(r"(┌─ 規範 \S+\n).*?(^[ \t]*└─)", r"\1\2", (copy / f).read_text("utf-8"), flags=re.S | re.M)
        (copy / f).write_text(re.sub(r"^    # 〔.*〕.*$", "    # 〔〕", t, flags=re.M), "utf-8")
    assert snapshot(copy) != before and run(copy, "check").returncode == 1
    assert run(copy, "to-code").returncode == 0
    assert snapshot(copy) == before


def test_readme_can_be_rebuilt_from_comments(copy):
    """將README的全部條文改為空白內容，再由註解還原，須逐位元組相同。"""
    readme = copy / "README.md"
    before = readme.read_bytes()
    t = readme.read_text("utf-8")
    t = re.sub(r"^(\*\*\[[DAVGT]-\d\d\] ).*?(?=\n\n(?:\*\*\[|#|<!--))", r"\1（空白）**", t, flags=re.S | re.M)
    t = re.sub(r"(<!--區塊:\S+-->\n).*?(\n<!--/區塊-->)", r"\1（空白）\2", t, flags=re.S)
    assert t.count("（空白）") == 72
    readme.write_text(t, "utf-8")
    assert run(copy, "to-readme").returncode == 0
    assert readme.read_bytes() == before


@pytest.mark.parametrize("file, old, new, message", [
    ("README.md", "最後一戶截尾，使總和恰為", "最後一戶不截尾，使總和恰為", "G-02的條文"),
    ("sminet/core/generator.py", "│ **年齡與機構住民。**", "│ **年紀與機構住民。**", "G-01的條文"),
    ("sminet/core/generator.py", "# 〈並令$n_e$加1，", "# 〈並令$n_e$加2，", "引文不在G-12"),
    ("sminet/core/generator.py", "n_se ↔", "n_xx ↔", "沒有變數n_xx"),
    ("sminet/core/generator.py", "lo ↔ $m_1$", "lo ↔ $m_9$", "符號未見於README"),
    ("sminet/core/params.py", "# 〔$`\\gamma`$〕", "# 〔$`\\Gamma`$〕", "參數gamma"),
    ("sminet/reference/oracle.py", "直接照D-09", "直接照D-" + "19", "引用了不存在的D-" + "19"),
    ("sminet/core/relations.py", '    """二分網絡在「人」一側的投影', '    x = """二分網絡在「人」一側的投影', "_project沒有說明"),
])
def test_tampering_is_detected(copy, file, old, new, message):
    edit(copy / file, old, new)
    r = run(copy, "check")
    assert r.returncode == 1 and message in r.stdout, r.stdout + r.stderr


def test_shared_constants_match_readme():
    """型別集合、代碼次序與年齡界線須與README相同；刻意對調兩個型別的名稱時，比對必須能發現。"""
    spec = importlib.util.spec_from_file_location("verify", ROOT / "verification" / "verify.py")
    verify = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify)
    text = (ROOT / "README.md").read_text("utf-8")
    assert all(a == b for a, b in verify.set_pairs(text, verify.constants).values())
    wrong = SimpleNamespace(**{**vars(verify.constants), **verify.SET_FAULTS["對調兩個型別的名稱"]})
    assert any(a != b for a, b in verify.set_pairs(text, wrong).values())

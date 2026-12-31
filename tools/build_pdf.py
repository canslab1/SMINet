"""由README.md的「數學規範」部分產生docs/specification.pdf。需要pandoc與XeLaTeX。

執行：python tools/build_pdf.py [中文字型名稱]
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = "\\linespread{1.25}\n\\XeTeXlinebreaklocale \"zh\"\n\\XeTeXlinebreakskip = 0pt plus 1pt\n"


def main():
    """將README的規範部分轉為PDF，並印出檔案路徑。"""
    font = sys.argv[1] if len(sys.argv) > 1 else "Heiti TC"
    text = (ROOT / "README.md").read_text("utf-8").split("\n# 數學規範\n", 1)[1]
    text = re.sub(r"```math\n(.*?)\n```", lambda m: f"$${m[1]}$$", text, flags=re.S)
    text = re.sub(r"\$`([^`]+)`\$", lambda m: f"${m[1]}$", text)
    text = re.sub(r"\]\((?!https?:)[^)]*\)", "]", text).replace("[驗證報告]", "驗證報告")
    head = '---\ntitle: "社會分身點二分網絡之數學規範與假設"\nsubtitle: "規範版本2.8"\nauthor: "黃崇源（長庚大學資訊工程學系）"\n---\n'
    out = ROOT / "docs" / "specification.pdf"
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "s.md").write_text(head + text, "utf-8")
        (Path(d) / "h.tex").write_text(HEADER, "utf-8")
        subprocess.run(["pandoc", f"{d}/s.md", "-o", str(out), "--pdf-engine=xelatex", "--shift-heading-level-by=-1", "-H", f"{d}/h.tex",
                        "-V", f"CJKmainfont={font}", "-V", "geometry:a4paper,margin=2.2cm", "-V", "fontsize=11pt", "-V", "colorlinks=true"], check=True)
    print(out)


if __name__ == "__main__":
    main()

import os
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from sminet.charts import setup_fonts  # noqa: E402

setup_fonts()


@pytest.fixture(scope="session")
def session():
    from sminet.analysis.session import run
    from sminet.core.params import Params
    return run(Params(), 1000, 1)

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulator"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import synth_asi  # noqa: E402


@pytest.fixture(scope="session")
def asi_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("asi")
    synth_asi.make(str(d))
    return str(d)

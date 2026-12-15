import subprocess
import sys
from pathlib import Path


def test_synth_script_runs(tmp_path):
    here = Path(__file__).parent
    r = subprocess.run([sys.executable, str(here / "synth_fci.py"), str(tmp_path / "x"), "--n", "40"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert len(list((tmp_path / "x").glob("*.nc"))) == 5

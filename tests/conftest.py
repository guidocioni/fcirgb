import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _find_binary():
    env = os.environ.get("FCIRGB_BIN")
    if env:
        return Path(env)
    for sub in ("release", "debug"):
        p = ROOT / "target" / sub / "fcirgb"
        if p.exists():
            return p
    return None


@pytest.fixture(scope="session")
def fcirgb() -> Path:
    """Path to the fcirgb binary (env FCIRGB_BIN, else target/{release,debug}, else build it)."""
    exe = _find_binary()
    if exe is None:
        if shutil.which("cargo") is None:
            pytest.skip("no fcirgb binary and no cargo available")
        subprocess.run(["cargo", "build", "--release"], cwd=ROOT, check=True)
        exe = _find_binary()
    assert exe and exe.exists()
    return exe


@pytest.fixture()
def run(fcirgb):
    def _run(*args, check=True):
        r = subprocess.run([str(fcirgb), *map(str, args)], capture_output=True, text=True)
        if check and r.returncode != 0:
            raise AssertionError(f"fcirgb {' '.join(map(str, args))} failed:\n{r.stderr}")
        return r

    return _run

"""
fci_export.py  —  fcirgb project
───────────────────────────────
Downloads FCI L1C NR full-disk slots from EUMETSAT one at a time,
renders them as Web-Mercator PNGs. Downloads are KEPT by default; with --remove_folder they are deleted before
moving to the next time step. Memory is explicitly freed between steps.

Reads EUMETSAT_KEY and EUMETSAT_SECRET from .env in the same directory
(only needed when downloading; not needed with --no-download).

Rendering engines
─────────────────
  default        satpy + pyresample (Python)
  --use-fcirgb   the Rust `fcirgb` binary. Composites fcirgb does not implement
                 (true_color, snow) automatically fall back to the Python engine.
  --use-numba    numba port of the Rust engine (fcinumba.py + fcinumba_io.py, same
                 directory). Same algorithm/output grid as fcirgb, runs in-process,
                 reads each slot's channels ONCE for all requested composites.
                 Needs: numba h5py numpy.  Same fallback rule as --use-fcirgb.
                 (--use-fcirgb and --use-numba are mutually exclusive.)

Data source
───────────
  default        download from EUMETSAT, one slot per time step
  --no-download  use already-extracted slot folders (see --data-dir). Never
                 downloads and never deletes anything.

Usage
─────
  python fci_export.py --composite dust --start 2026-06-20T12:00 --end 2026-06-20T15:00 --freq 1h
  python fci_export.py --composite natural_color airmass --start 2026-06-20T00:00 --end 2026-06-21T00:00 --freq 6h
  python fci_export.py --composite dust --hours-back 3 --freq 1h
  python fci_export.py --composite dust --hours-back 3 --use-fcirgb
  python fci_export.py --composite dust --no-download --use-fcirgb --data-dir "W_XX-...zip_extracted"
  python fci_export.py --composite dust airmass ash --no-download --use-numba --data-dir "W_XX-...zip_extracted"

Frequency format
────────────────
  --freq 1h   → every 1 hour
  --freq 30m  → every 30 minutes
  --freq 2d   → every 2 days
  Supported suffixes: m (minutes), h (hours), d (days)
  The k multiplier can be any positive integer.

Output
──────
  ./exported_pngs/   ← Web-Mercator RGBA PNGs named  1_dust_…png, 2_…png …
  Downloads are kept; with --remove_folder they are deleted after each step
  is rendered.
"""

__version__ = "0.4.0"
MIN_FCIRGB = (0, 2, 2)   # oldest engine version this front-end works with

import argparse
import gc
import io
import math
import os
import re
import sys
import time
import hashlib
import json
import zipfile
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple
import subprocess
import importlib

import numpy as np
import PIL.Image
from dotenv import load_dotenv

# ── credentials (checked lazily: only needed when actually downloading) ───────
load_dotenv()
EUMETSAT_KEY    = os.getenv("EUMETSAT_KEY", "")
EUMETSAT_SECRET = os.getenv("EUMETSAT_SECRET", "")


def require_credentials():
    if not EUMETSAT_KEY or not EUMETSAT_SECRET:
        sys.exit(
            "EUMETSAT_KEY and EUMETSAT_SECRET must be set in your .env file.\n"
            "Example:\n"
            "  EUMETSAT_KEY=your_consumer_key\n"
            "  EUMETSAT_SECRET=your_consumer_secret\n"
            "(or use --no-download with already-downloaded data)"
        )


import warnings
warnings.filterwarnings("ignore")

# ── directories ───────────────────────────────────────────────────────────────
DOWNLOAD_DIR = Path("./downloaded_fci")
EXPORT_DIR   = Path("./exported_pngs")

FCI_NR_COLLECTION = "EO:EUM:DAT:0662"
MAX_SRC = 2048

# Python-engine resampling options (set from the command line in main())
PY_OPTS = {"resampler": "kdtree", "bbox": "-81,-81,81,81", "res": 8.0}

# numba engine handle (set by init_numba_engine when --use-numba is given)
_NB = None
_NB_WORKERS = 0
PNG_WRITER = "fast"      # numba engine: "fast" (parallel deflate) or "pil"

# ── neighbour cache (max 2 entries) ───────────────────────────────────────────
_NI_CACHE_MAX = 2
_ni_cache: dict = {}


# ══════════════════════════════════════════════════════════════════════════════
#  RGB RECIPES
# ══════════════════════════════════════════════════════════════════════════════
COMPOSITE_RECIPES = {
    "airmass":            [(-23.8,  1.4, 1.0), (-39.7,  4.1, 1.0), (244.5, 209.4, 1.0)],
    "24h_microphysics":   [( -7.1,  2.4, 1.0), (  0.2,  5.2, 1.2), (247.8, 303.1, 1.0)],
    "night_microphysics": [( -4.0,  2.0, 1.0), ( -4.0,  6.0, 1.0), (243.0, 293.0, 1.0)],
    "cloud_phase":        [(  0.0, 50.0, 1.0), (  0.0, 50.0, 1.0), (  0.0, 100.0, 1.0)],
    "day_microphysics":   [(  0.0,100.0, 1.0), (  0.0, 60.0, 2.5), (203.0, 323.0, 1.0)],
    "cloud_type":         [(  0.0, 10.0, 1.5), (  0.0, 80.0,0.75), (  0.0,  80.0, 1.0)],
    "dust":               [( -7.1,  2.4, 1.0), (  0.2, 12.7, 2.5), (260.9, 289.0, 1.0)],
    "ash":                [( -7.1,  2.4, 1.0), ( -3.2,  4.4, 1.0), (242.8, 303.1, 1.0)],
    "fog":                [( -4.0,  2.0, 1.0), (  0.0,  6.0, 1.0), (243.0, 283.0, 1.0)],
    "natural_color":      [(  0.0,100.0, 1.0), (  0.0,100.0, 1.0), (  0.0, 100.0, 1.0)],
    "overshooting_tops":  [(-23.8,  6.4, 1.0), (-29.9, 23.6, 1.0), (244.5, 191.4, 1.0)],
    "fire_temperature":   [(273.0, 333.0, 0.4),(0.0, 100.0, 1.0),(0.0, 75.0, 1.0)],
    "snow":               [(0.0, 100.0, 1.7), (0.0,  70.0, 1.7), (0.0,  30.0, 1.7)],
    # true_color: gamma=0.0 sentinel — bands_to_rgb_inputs returns pre-built [0,1] output,
    # apply_recipe is skipped entirely in build_rgba.
    "true_color":         [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
}

RGB_CHANNEL_INPUTS = {
    "dust":               ("ir_87", "ir_105", "ir_123"),
    "ash":                ("ir_87", "ir_105", "ir_123"),
    "fog":                ("ir_87", "ir_105", "ir_123"),
    "night_microphysics": ("ir_87", "ir_105", "ir_123"),
    "24h_microphysics":   ("ir_87", "ir_105", "ir_123"),
    "airmass":            ("wv_63", "wv_73", "ir_97", "ir_105"),
    "overshooting_tops":  ("wv_63", "ir_97", "ir_105"),
    "fire_temperature":   ("ir_38", "nir_22", "nir_16"),
    "natural_color":      ("nir_16", "vis_08", "vis_06"),
    "cloud_phase":        ("nir_16", "nir_22", "vis_06"),
    "day_microphysics":   ("vis_08", "nir_16", "ir_105"),
    "cloud_type":         ("nir_13", "vis_06", "nir_16"),
    "true_color":         ("vis_08", "vis_06", "vis_05", "vis_04"),
    "snow":               ("vis_08", "nir_16", "ir_38"),
}


# ══════════════════════════════════════════════════════════════════════════════
#  FREQUENCY PARSING
# ══════════════════════════════════════════════════════════════════════════════

def parse_freq(freq_str: str) -> timedelta:
    """
    Parse a frequency string like '1h', '30m', '2d' into a timedelta.
    Format: <integer><suffix>  where suffix is m / h / d.
    """
    m = re.fullmatch(r"(\d+)([mhd])", freq_str.strip().lower())
    if not m:
        sys.exit(
            f"Invalid --freq value '{freq_str}'.\n"
            "Expected format: <integer><suffix> where suffix is m, h, or d.\n"
            "Examples: 1h  30m  2d  6h"
        )
    k, unit = int(m.group(1)), m.group(2)
    if k <= 0:
        sys.exit("--freq multiplier must be a positive integer.")
    return {"m": timedelta(minutes=k), "h": timedelta(hours=k), "d": timedelta(days=k)}[unit]


def time_steps(start_dt: datetime, end_dt: datetime, step: timedelta) -> List[Tuple[datetime, datetime]]:
    """
    Return a list of (window_start, window_end) pairs stepping by `step`
    from start_dt to end_dt. Each window is [t, t + step).
    """
    steps = []
    t = start_dt
    while t < end_dt:
        steps.append((t, min(t + step, end_dt)))
        t += step
    return steps


# ══════════════════════════════════════════════════════════════════════════════
#  DOWNLOAD — one slot per time window
# ══════════════════════════════════════════════════════════════════════════════

def download_one_slot(window_start: datetime, window_end: datetime,
                      step_label: str, keep_zip: bool = False) -> Optional[Path]:
    """
    Find the first available FCI product in [window_start, window_end],
    download and extract it, return the extracted directory path.
    Returns None on failure.
    The caller is responsible for deleting the directory after rendering.
    With keep_zip=True the downloaded .zip is kept next to the extracted folder.
    """
    import eumdac  # lazy: not needed with --no-download

    print(f"\n{'─'*60}")
    print(f"  {step_label}  {window_start.strftime('%Y-%m-%dT%H:%M')} → "
          f"{window_end.strftime('%Y-%m-%dT%H:%M')} UTC")
    print(f"{'─'*60}")

    try:
        token      = eumdac.AccessToken((EUMETSAT_KEY, EUMETSAT_SECRET))
        datastore  = eumdac.DataStore(token)
        collection = datastore.get_collection(FCI_NR_COLLECTION)
        products   = list(collection.search(dtstart=window_start, dtend=window_end))
    except Exception as e:
        print(f"  ✗ EUMETSAT search error: {e}")
        return None

    if not products:
        print(f"  ✗ No FCI products found in this window — skipping.")
        return None

    product  = products[0]
    dest_dir = DOWNLOAD_DIR / str(product)
    zip_path = DOWNLOAD_DIR / f"{product}.zip"

    # Already extracted from a previous run — use as-is, caller must NOT delete
    if dest_dir.exists() and list(dest_dir.rglob("*.nc")):
        print(f"  ✓ Using cached: {product}")
        return dest_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        print(f"  Downloading {product}…")
        with product.open() as remote, open(zip_path, "wb") as local:
            t0 = time.time()
            total = 0
            while chunk := remote.read(1024 * 1024):
                local.write(chunk)
                total += len(chunk)
                print(f"\r    {total/1e6:.1f} MB  "
                      f"{total/1e6/max(time.time()-t0, 0.1):.1f} MB/s  ",
                      end="", flush=True)
        print()

        print(f"  Extracting…")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
        if not keep_zip:
            zip_path.unlink(missing_ok=True)

        print(f"  ✓ Ready: {dest_dir.name}")
        return dest_dir

    except Exception as e:
        print(f"\n  ✗ Download/extract failed: {e}")
        shutil.rmtree(dest_dir, ignore_errors=True)
        zip_path.unlink(missing_ok=True)
        return None


def cleanup_slot(dest_dir: Path):
    """Delete a downloaded+extracted slot directory."""
    if dest_dir and dest_dir.exists():
        shutil.rmtree(dest_dir, ignore_errors=True)
        print(f"  Cleaned up: {dest_dir.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  LOCAL SLOTS (--no-download)
# ══════════════════════════════════════════════════════════════════════════════

# EUMETSAT file/folder names contain  ..._IDPFI_OPE_<sensing start>_<sensing end>_N__...
_OPE_RE = re.compile(r"_OPE_(\d{14})_")


def slot_start_dt(path: Path) -> Optional[datetime]:
    """Sensing start of a slot folder (from its name, else from a .nc inside)."""
    m = _OPE_RE.search(path.name)
    if not m:
        for f in sorted(path.rglob("*.nc")):
            m = _OPE_RE.search(f.name)
            if m:
                break
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)


def find_local_slots(data_dir: Path) -> List[Path]:
    """
    Extracted slot folders. `data_dir` may be
      • one slot folder (e.g. 'W_XX-…_0000.zip_extracted'), or
      • a parent folder holding several slot folders (e.g. ./downloaded_fci).
    """
    if not data_dir.is_dir():
        sys.exit(f"--data-dir not found: {data_dir}")

    def has_nc(d: Path) -> bool:
        return any(d.rglob("*.nc"))

    if _OPE_RE.search(data_dir.name) and has_nc(data_dir):
        return [data_dir]
    slots = [d for d in sorted(data_dir.iterdir()) if d.is_dir() and has_nc(d)]
    if not slots and has_nc(data_dir):
        return [data_dir]
    far_past = datetime.min.replace(tzinfo=timezone.utc)
    slots.sort(key=lambda d: slot_start_dt(d) or far_past)
    return slots


def pick_local_slot(slots: List[Path], win_start: datetime, win_end: datetime) -> Optional[Path]:
    """First local slot whose sensing start lies in [win_start, win_end)."""
    for d in slots:
        t = slot_start_dt(d)
        if t is not None and win_start <= t < win_end:
            return d
    return None


def slot_timestamp(slot_dir: Path) -> str:
    """Same format as the satpy path (scn.start_time → %Y%m%dT%H%MZ)."""
    t = slot_start_dt(slot_dir)
    return t.strftime("%Y%m%dT%H%MZ") if t else "unknown"


# ══════════════════════════════════════════════════════════════════════════════
#  PNG METADATA + MANIFEST
# ══════════════════════════════════════════════════════════════════════════════

def save_png(rgba: np.ndarray, path: Path, bounds, composite: str, ts: str,
             engine: str = "satpy") -> None:
    """Save RGBA PNG with the same tEXt metadata the Rust engine writes."""
    if engine == "numba" and PNG_WRITER == "fast":      # parallel deflate, same pixels, same tEXt metadata
        import fcinumba_io
        fcinumba_io.write_png_fast(str(path), rgba, {
            "fcirgb:bounds": ",".join(f"{float(b):.6f}" for b in bounds), "fcirgb:crs": "EPSG:3857",
            "fcirgb:composite": composite, "fcirgb:slot": ts, "fcirgb:engine": engine},
            level=1, threads=min(8, os.cpu_count() or 1))
        return
    from PIL import PngImagePlugin
    info = PngImagePlugin.PngInfo()
    info.add_text("fcirgb:bounds", ",".join(f"{float(b):.6f}" for b in bounds))
    info.add_text("fcirgb:crs", "EPSG:3857")
    info.add_text("fcirgb:composite", composite)
    info.add_text("fcirgb:slot", ts)
    info.add_text("fcirgb:engine", engine)
    PIL.Image.fromarray(rgba).save(str(path), format="PNG", compress_level=1, pnginfo=info)


_NAME_RE = re.compile(r"^(\d+)_(.+)_(\d{8}T\d{4}Z|unknown)\.png$")


def _natural_key(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.stem)]


def write_manifest(out_dir: Path) -> Optional[Path]:
    """manifest.json: one entry per PNG (name, seq, composite, timestamp, bounds, size, engine)."""
    frames = []
    for p in sorted(out_dir.glob("*.png"), key=_natural_key):
        m = _NAME_RE.match(p.name)
        try:
            with PIL.Image.open(p) as im:
                width, height = im.size
                text = dict(getattr(im, "text", {}) or {})
        except Exception:
            continue
        b = text.get("fcirgb:bounds")
        engine = text.get("fcirgb:engine") or ("fcirgb" if "fcirgb:version" in text else None)
        frames.append({
            "file": p.name,
            "seq": int(m.group(1)) if m else None,
            "composite": m.group(2) if m else text.get("fcirgb:composite"),
            "timestamp": m.group(3) if m else text.get("fcirgb:slot"),
            "bounds_wsen": [float(v) for v in b.split(",")] if b else None,
            "crs": text.get("fcirgb:crs", "EPSG:3857" if b else None),
            "width": width, "height": height, "engine": engine,
        })
    if not frames:
        return None
    path = out_dir / "manifest.json"
    path.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generator": f"fci_export {__version__}",
        "frames": frames,
    }, indent=2))
    return path


# ══════════════════════════════════════════════════════════════════════════════
#  DOCTOR / LIST
# ══════════════════════════════════════════════════════════════════════════════

def doctor(args) -> int:
    """Check the installation and print what is missing (exit code 1 if something required is)."""
    problems = 0
    print(f"fci_export {__version__}   Python {sys.version.split()[0]}   {sys.platform}\n")

    def probe(mod, why, required=False):
        nonlocal problems
        try:
            m = importlib.import_module(mod)
            print(f"  ✓ {mod:<10} {getattr(m, '__version__', '')}")
        except Exception as e:
            mark = "✗" if required else "·"
            print(f"  {mark} {mod:<10} missing — {why}")
            if required:
                problems += 1

    print("Core (always needed):")
    probe("numpy", "pip install -r requirements.txt", True)
    probe("PIL", "pip install -r requirements.txt", True)
    probe("dotenv", "pip install -r requirements.txt", True)
    print("\nDownloading:")
    probe("eumdac", "pip install eumdac   (not needed with --no-download)")
    print("\nPython engine (satpy; not needed if you only use --use-fcirgb / --use-numba):")
    for m in ("satpy", "pyresample", "pyproj", "dask", "xarray", "netCDF4"):
        probe(m, "pip install -r requirements-satpy.txt")

    print("\nnumba engine (--use-numba):")
    probe("numba", "pip install numba")
    probe("h5py", "pip install h5py")
    here = Path(__file__).resolve().parent
    for f in ("fcinumba.py", "fcinumba_io.py"):
        print(f"  {'✓' if (here / f).is_file() else '·'} {f}")
    print(f"    cores: {os.cpu_count()}   numba cache dir: {os.environ.get('NUMBA_CACHE_DIR', str(here / '.numba_cache'))}")

    print("\nRust engine:")
    exe = _locate_fcirgb(args.fcirgb_bin)
    if exe:
        try:
            v = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.strip()
        except Exception as e:
            v = f"(could not run: {e})"
        print(f"  ✓ {exe}   {v}")
        m = re.search(r"(\d+)\.(\d+)\.(\d+)", v)
        if m and tuple(int(x) for x in m.groups()) < MIN_FCIRGB:
            print(f"  ✗ engine too old: need >= {'.'.join(map(str, MIN_FCIRGB))}")
            problems += 1
        print(f"    composites: {', '.join(sorted(fcirgb_composites(exe)))}")
    else:
        print("  · fcirgb binary not found — install it from https://github.com/mixstam1821/fcirgb (see README → Install)")

    print("\nEUMETSAT credentials (.env):")
    if EUMETSAT_KEY and EUMETSAT_SECRET:
        print("  ✓ EUMETSAT_KEY / EUMETSAT_SECRET are set")
    else:
        print("  · not set — only needed for downloading (cp .env.example .env and fill it in)")
    print()
    print("Result: " + ("all required parts present." if not problems else f"{problems} required part(s) missing."))
    return 1 if problems else 0


def list_composites(args) -> None:
    exe = _locate_fcirgb(args.fcirgb_bin)
    rust = fcirgb_composites(exe) if exe else set()
    # the numba recipe table is plain data: read it without importing numba
    nb_set = set()
    try:
        src = (Path(__file__).resolve().parent / "fcinumba.py").read_text()
        nb_set = {m for m in re.findall(r'^\s+"([a-z0-9_]+)": \(\(', src, re.M)}
    except Exception:
        pass
    print(f"{'composite':<22}{'python (satpy)':<17}{'fcirgb (Rust)':<20}{'numba'}")
    for name in COMPOSITE_RECIPES:
        r = "yes" if name in rust else ("no" if exe else "(binary not found)")
        n = "yes" if name in nb_set else "no"
        print(f"{name:<22}{'yes':<17}{r:<20}{n}")


# ══════════════════════════════════════════════════════════════════════════════
#  FCIRGB (Rust) ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def _locate_fcirgb(explicit: Optional[str]) -> Optional[str]:
    """--fcirgb-bin, $FCIRGB_BIN, PATH, then the usual build locations. None if not found."""
    if explicit:  # an explicit path must be valid: never silently use another binary
        return str(explicit) if Path(explicit).is_file() and os.access(explicit, os.X_OK) else None
    here = Path(__file__).resolve().parent
    cands = [
        os.getenv("FCIRGB_BIN"),
        shutil.which("fcirgb"),
        os.path.expanduser("~/.cargo/bin/fcirgb"),            # cargo install
        os.path.expanduser("~/.local/bin/fcirgb"),
        str(here / "fcirgb"),                                  # binary dropped next to this script
        str(here.parent / "fcirgb" / "target" / "release" / "fcirgb"),  # sibling checkout of the engine repo
    ]
    for c in cands:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def find_fcirgb(explicit: Optional[str]) -> str:
    exe = _locate_fcirgb(explicit)
    if exe:
        return exe
    sys.exit(
        "--use-fcirgb: could not find the fcirgb binary.\n"
        "Install the engine from https://github.com/mixstam1821/fcirgb (release binary or\n"
        "`cargo install --git https://github.com/mixstam1821/fcirgb`), then pass --fcirgb-bin PATH,\n"
        "set FCIRGB_BIN, or put it on your PATH.\n"
        "Run   python fci_export.py --doctor   to check your setup."
    )


def fcirgb_composites(binpath: str) -> set:
    """Composite names the binary supports (first column of `fcirgb recipes`)."""
    out = subprocess.run([binpath, "recipes"], capture_output=True, text=True, check=True).stdout
    return {ln.split()[0] for ln in out.splitlines() if ln.strip()}


def _render_slot_fcirgb(slot_dir: Path, composites: list, seq_start: int,
                        args, binpath: str) -> list:
    """
    Render composites of ONE slot with the Rust binary. Output names are identical
    to the Python path:  <seq>_<composite>_<YYYYmmddTHHMMZ>.png
    """
    manifest = []
    seq = seq_start
    ts = slot_timestamp(slot_dir)
    print(f"  timestamp: {ts}  (engine: fcirgb)", flush=True)

    for composite in composites:
        fname = f"{seq}_{composite}_{ts}.png"
        fpath = EXPORT_DIR / fname
        cmd = [
            binpath, "render", composite, str(slot_dir),
            "-o", str(EXPORT_DIR),
            f"--bbox={args.fcirgb_bbox}",
            "--res", str(args.fcirgb_res),
            "--resample", args.fcirgb_resample,
            "--compress", args.fcirgb_compress,
            "--name-template", fname,      # literal name: no placeholders needed
            "--overwrite",
        ]
        print(f"  composite: {composite}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd)
        if r.returncode != 0 or not fpath.exists():
            print(f"  ✗ fcirgb failed for {composite} (exit {r.returncode})", flush=True)
            seq += 1
            continue

        bounds = None
        with PIL.Image.open(fpath) as im:
            w_px, h_px = im.size
            txt = getattr(im, "text", {}).get("fcirgb:bounds")
        if txt:
            bounds = [float(v) for v in txt.split(",")]
        kb = fpath.stat().st_size / 1024
        print(f"  ✓ {fname}  ({w_px}×{h_px} px, {kb:.0f} KB)  [{time.time()-t0:.2f}s]", flush=True)
        if bounds:
            w, s, e, n = bounds
            print(f"     bounds: W={w:.2f} S={s:.2f} E={e:.2f} N={n:.2f}", flush=True)
        manifest.append({
            "seq": seq, "file": fname, "composite": composite,
            "timestamp": ts, "bounds": [round(b, 4) for b in bounds] if bounds else None,
            "shape": [h_px, w_px], "engine": "fcirgb",
        })
        seq += 1
    return manifest


# ══════════════════════════════════════════════════════════════════════════════
#  NUMBA ENGINE  (port of the Rust engine — see fcinumba.py / fcinumba_io.py)
# ══════════════════════════════════════════════════════════════════════════════

def _numba_workers(arg: str) -> int:
    """'auto' → min(cores, 8) read processes (0 = serial on a single core); otherwise the given integer."""
    if str(arg).lower() == "auto":
        n = min(os.cpu_count() or 1, 8)
        return n if n > 1 else 0
    try:
        return max(0, int(arg))
    except ValueError:
        sys.exit(f"--numba-workers must be 'auto' or an integer, got {arg!r}")


def init_numba_engine(args):
    """
    Import numba + the engine, load/compile the kernels, warm them up. Prints what it did so the
    one-off cost is visible (and is NOT hidden inside the first slot's timing).
    """
    global _NB, _NB_WORKERS
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    workers = _numba_workers(args.numba_workers)
    t0 = time.perf_counter()
    try:
        if workers > 1:                       # start reader processes now; they boot while numba loads
            import fcinumba_io
            fcinumba_io.prestart_pool(workers)
        import fcinumba
    except ImportError as e:
        sys.exit(f"--use-numba: {e}\nInstall with:  pip install numba h5py   "
                 "(and keep fcinumba.py + fcinumba_io.py next to fci_export.py)")
    t_import = time.perf_counter() - t0
    threads = fcinumba.set_threads(args.numba_threads) if args.numba_threads else fcinumba.numba.config.NUMBA_NUM_THREADS
    hits, misses = fcinumba.cache_info()
    t_warm = fcinumba.warmup()
    state = ("COMPILED now (first run / source changed; cached for the next runs)" if misses
             else "cache hit")
    print(f"  numba engine: import+kernels {t_import:.2f}s [{state}], warm-up {t_warm:.2f}s, "
          f"compute threads={threads}, read workers={workers or 'serial'}", flush=True)
    _NB, _NB_WORKERS = fcinumba, workers
    return fcinumba


def _render_slot_numba(slot_dir: Path, items: list, args) -> list:
    """
    Render [(seq, composite), ...] of ONE slot in-process with the numba engine.
    The union of needed channels is read once; PNG encoding overlaps with the next render.
    """
    from concurrent.futures import ThreadPoolExecutor
    ts = slot_timestamp(slot_dir)
    files = sorted(f for f in slot_dir.rglob("*.nc")
                   if "CHK-TRAIL" not in f.name.upper() and "CHK-HEAD" not in f.name.upper())
    print(f"  timestamp: {ts}  (engine: numba, {len(files)} chunk files)", flush=True)
    mode = 1 if args.fcirgb_resample == "bilinear" else 0
    seqs = [s for s, _ in items]
    manifest, jobs = [], []
    t_start = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=min(4, len(items))) as saver:
            for seq, res in zip(seqs, _NB.render_composites(
                    files, [c for _, c in items], bbox=args.fcirgb_bbox, res_km=args.fcirgb_res,
                    mode=mode, workers=_NB_WORKERS)):
                fname = f"{seq}_{res.composite}_{ts}.png"
                fpath = EXPORT_DIR / fname

                def _save(rgba=res.rgba, fpath=fpath, b=res.bounds, c=res.composite):
                    t = time.perf_counter()
                    save_png(rgba, fpath, b, c, ts, engine="numba")
                    return time.perf_counter() - t

                jobs.append((seq, fname, res, saver.submit(_save)))
                if res.t_read:
                    print(f"  read   {res.t_read:.2f}s  (all channels of the slot, once)", flush=True)
                print(f"  render {res.t_render:.2f}s  {res.composite}", flush=True)
            for seq, fname, res, fut in jobs:
                t_save = fut.result()
                h, w = res.rgba.shape[:2]
                kb = (EXPORT_DIR / fname).stat().st_size / 1024
                print(f"  ✓ {fname}  ({w}×{h} px, {kb:.0f} KB)  write {t_save:.2f}s", flush=True)
                manifest.append({"seq": seq, "file": fname, "composite": res.composite, "timestamp": ts,
                                 "bounds": [round(b, 4) for b in res.bounds], "shape": [h, w], "engine": "numba"})
    except Exception as e:
        print(f"  ✗ numba engine failed: {type(e).__name__}: {e}", flush=True)
    print(f"  [numba] slot total {time.perf_counter()-t_start:.2f}s", flush=True)
    return manifest


# ══════════════════════════════════════════════════════════════════════════════
#  PYO3 ENGINE  (Python reads with h5py → Rust renders + writes PNGs, in-process)
# ══════════════════════════════════════════════════════════════════════════════
_RS = None          # fcirgb_rs  (the PyO3 module)
_RS_IO = None       # fcinumba_io (reader; imports no numba)
_RS_WORKERS = 0


def init_pyo3_engine(args):
    """Import the binding + the Python reader. Reuses --numba-workers / --numba-threads."""
    global _RS, _RS_IO, _RS_WORKERS
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import fcirgb_rs
        import fcinumba_io
    except ImportError as e:
        sys.exit(f"--use-pyo3: {e}\nBuild/install the binding:  cd fcirgb-py && maturin develop --release   "
                 "(needs numpy h5py; keep fcinumba_io.py next to fci_export.py)")
    workers = _numba_workers(args.numba_workers)
    if workers > 1:
        fcinumba_io.prestart_pool(workers)
    _RS, _RS_IO, _RS_WORKERS = fcirgb_rs, fcinumba_io, workers
    print(f"  pyo3 engine: fcirgb_rs {fcirgb_rs.__version__}, read workers={workers or 'serial'}, "
          f"render threads={args.numba_threads or 'all'}", flush=True)


def _render_slot_pyo3(slot_dir: Path, items: list, args) -> list:
    """
    Render [(seq, composite), ...] of ONE slot. The union of needed channels is read once in Python
    (zero-copy hand-over to Rust); Rust renders each composite and encodes PNG i while rendering i+1.
    """
    ts = slot_timestamp(slot_dir)
    files = sorted(f for f in slot_dir.rglob("*.nc")
                   if "CHK-TRAIL" not in f.name.upper() and "CHK-HEAD" not in f.name.upper())
    print(f"  timestamp: {ts}  (engine: pyo3, {len(files)} chunk files)", flush=True)
    manifest = []
    t_start = time.perf_counter()
    try:
        chans = list(dict.fromkeys(c for _, comp in items for c in _RS.channels(comp)))
        t0 = time.perf_counter()
        slot = _RS_IO.load_slot(files, chans, flip_x=True, workers=_RS_WORKERS)
        print(f"  read   {time.perf_counter()-t0:.2f}s  (all channels of the slot, once)", flush=True)
        try:
            p = slot.params
            grids = {k: (g.data, g.x0, g.dx, g.y0, g.dy) for k, g in slot.grids.items()}
            jobs = [(comp, str(EXPORT_DIR / f"{seq}_{comp}_{ts}.png")) for seq, comp in items]
            bbox = tuple(float(v) for v in str(args.fcirgb_bbox).split(","))
            res = _RS.render_slot(grids, (p.h, p.a, p.b, p.lon0), jobs, bbox=bbox,
                                  res_km=float(args.fcirgb_res), resample=args.fcirgb_resample,
                                  compress=args.fcirgb_compress, slot=ts, pipeline=True,
                                  threads=int(args.numba_threads or 0))
        finally:
            slot.close()
        for (seq, comp), r in zip(items, res):
            fname = Path(r["path"]).name
            kb = Path(r["path"]).stat().st_size / 1024
            print(f"  ✓ {fname}  ({r['width']}×{r['height']} px, {kb:.0f} KB)  "
                  f"render {r['render_s']:.2f}s  write {r['write_s']:.2f}s (overlapped)", flush=True)
            manifest.append({"seq": seq, "file": fname, "composite": comp, "timestamp": ts,
                             "bounds": [round(b, 4) for b in r["bounds"]],
                             "shape": [r["height"], r["width"]], "engine": "pyo3"})
    except Exception as e:
        print(f"  ✗ pyo3 engine failed: {type(e).__name__}: {e}", flush=True)
    print(f"  [pyo3] slot total {time.perf_counter()-t_start:.2f}s", flush=True)
    return manifest


# ══════════════════════════════════════════════════════════════════════════════
#  RENDER PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def load_fci_scene(slot_dir: Path):
    from satpy import Scene
    filenames = sorted([
        str(f) for f in slot_dir.rglob("*.nc")
        if "CHK-TRAIL" not in f.name.upper()
        and "CHK-HEAD"  not in f.name.upper()
    ])
    if not filenames:
        raise RuntimeError(f"No usable .nc files in {slot_dir}")
    return Scene(reader="fci_l1c_nc", filenames=filenames)


def get_timestamp(scn) -> str:
    try:
        return scn.start_time.strftime("%Y%m%dT%H%MZ")
    except Exception:
        return "unknown"


def bands_to_rgb_inputs(composite, bands):
    c = composite
    if c in ("dust", "ash", "24h_microphysics", "fog", "night_microphysics"):
        return (bands["ir_123"] - bands["ir_105"],
                bands["ir_105"] - bands["ir_87"],
                bands["ir_105"])
    if c == "airmass":
        return (bands["wv_63"] - bands["wv_73"],
                bands["ir_97"] - bands["ir_105"],
                bands["wv_63"])
    if c == "overshooting_tops":
        return (bands["wv_63"] - bands["ir_105"],
                bands["ir_97"] - bands["ir_105"],
                bands["wv_63"])
    if c == "natural_color":
        return bands["nir_16"], bands["vis_08"], bands["vis_06"]
    if c == "cloud_phase":
        return bands["nir_16"], bands["nir_22"], bands["vis_06"]
    if c == "day_microphysics":
        return bands["vis_08"], bands["nir_16"], bands["ir_105"]
    if c == "cloud_type":
        return bands["nir_13"], bands["vis_06"], bands["nir_16"]

    if c == "fire_temperature":
        return bands["ir_38"], bands["nir_22"], bands["nir_16"]

    if c == "snow":
        _ir38_refl = np.clip((bands["ir_38"] - 270.0) * 0.5, 0.0, 30.0)
        return (bands["vis_08"], bands["nir_16"], _ir38_refl)

    if c == "true_color":
        GAMMA = 2.3
        def _tc(ch):
            x = np.clip(ch / 110.0, 0.0, 1.0)
            return np.power(x, 1.0 / GAMMA).astype(np.float32)
        R = _tc(bands["vis_06"])
        B = _tc(bands["vis_04"])
        F = 0.15
        G_hybrid = ((1.0 - F) * np.clip(bands["vis_05"] / 110.0, 0.0, 1.0)
                  + F         * np.clip(bands["vis_08"] / 110.0, 0.0, 1.0))
        G = np.power(G_hybrid, 1.0 / GAMMA).astype(np.float32)
        def _sigmoid(x, k=8.0):
            return (1.0 / (1.0 + np.exp(-k * (x - 0.5)))).astype(np.float32)
        return _sigmoid(R), _sigmoid(G), _sigmoid(B)
    vals = list(bands.values())
    return vals[0], vals[1], vals[2]


def apply_recipe(arr, recipe):
    out = np.empty_like(arr)
    for i, (lo, hi, gamma) in enumerate(recipe):
        ch = arr[:, :, i]
        frac = (np.clip((lo - ch) / (lo - hi), 0, 1) if lo > hi
                else np.clip((ch - lo) / (hi - lo), 0, 1))
        out[:, :, i] = frac if gamma == 1.0 else np.power(frac, 1.0 / gamma)
    return out


def _get_bounds(area):
    import pyproj
    left, bottom, right, top = area.area_extent
    try:
        src_crs = pyproj.CRS(getattr(area, "crs",
                  getattr(area, "proj_dict", getattr(area, "proj_str", None))))
    except Exception:
        src_crs = pyproj.CRS("+proj=geos +lon_0=0 +h=35786023 +ellps=GRS80")
    tf = pyproj.Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
    xs, ys = [], []
    for f in [i / 32 for i in range(33)]:
        x = left + f * (right - left)
        y = bottom + f * (top - bottom)
        xs += [x, x, left, right]
        ys += [bottom, top, y, y]
    lons, lats = tf.transform(xs, ys)
    valid = [(lo, la) for lo, la in zip(lons, lats)
             if math.isfinite(lo) and math.isfinite(la)
             and -180 <= lo <= 180 and -90 <= la <= 90]
    if not valid:
        return -81., -81., 81., 81.
    lv, ltv = zip(*valid)
    return max(-180., min(lv)), max(-90., min(ltv)), min(180., max(lv)), min(90., max(ltv))


def reproject_bands(arr_hwc, area):
    from pyresample import geometry as prgeom
    from pyresample.kd_tree import get_neighbour_info, get_sample_from_neighbour_info

    h, w, nb = arr_hwc.shape
    if max(h, w) > MAX_SRC:
        sc = MAX_SRC / max(h, w)
        nh, nw = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
        ri = np.linspace(0, h - 1, nh, dtype=int)
        ci = np.linspace(0, w - 1, nw, dtype=int)
        arr_hwc = arr_hwc[np.ix_(ri, ci)]
        h, w = nh, nw
        try:
            pid = getattr(area, "proj_id", getattr(area, "area_id", "n"))
            cv  = getattr(area, "crs", getattr(area, "proj_dict",
                  getattr(area, "proj_str", None)))
            area = prgeom.AreaDefinition(
                area.area_id, area.description, pid, cv, nw, nh, area.area_extent)
        except Exception:
            pass

    wb, sb, eb, nb_ = _get_bounds(area)
    asp = (eb - wb) / max(nb_ - sb, 1e-6)
    oh  = h
    ow  = max(1, int(round(oh * asp)))
    ta  = prgeom.AreaDefinition(
        "wgs84", "WGS84", "wgs84",
        {"proj": "longlat", "datum": "WGS84"},
        ow, oh, [wb, sb, eb, nb_])
    left, bottom, right, top = area.area_extent
    px  = abs(right - left) / max(w, 1)
    py  = abs(top - bottom) / max(h, 1)
    roi = math.sqrt(px**2 + py**2) * 3.0

    ni_key = hashlib.sha256(
        f"{getattr(area,'area_id','?')}|{ow}|{oh}|{roi:.2f}".encode()
    ).hexdigest()[:20]

    if ni_key not in _ni_cache:
        if len(_ni_cache) >= _NI_CACHE_MAX:
            oldest = next(iter(_ni_cache))
            del _ni_cache[oldest]
        print(f"      computing neighbour info ({h}×{w} → {oh}×{ow})…")
        _ni_cache[ni_key] = get_neighbour_info(
            area, ta, radius_of_influence=roi, neighbours=1, nprocs=1)
    vi, vo, ia, _ = _ni_cache[ni_key]

    out = [
        get_sample_from_neighbour_info(
            'nn', ta.shape, arr_hwc[:, :, b].ravel(),
            vi, vo, ia, fill_value=np.nan
        ).reshape(ta.shape)
        for b in range(nb)
    ]
    return np.stack(out, -1).astype(np.float32), [wb, sb, eb, nb_]


def warp_mercator(arr_eq, bounds):
    w, s, e, n = bounds
    s_out = max(-85., s)
    n_out = min(85., n)
    def m2y(lat): return np.log(np.tan(math.pi / 4 + np.radians(np.clip(lat, -85.05, 85.05)) / 2))
    def y2m(y):   return np.degrees(2 * np.arctan(np.exp(y)) - math.pi / 2)
    h_eq, w_eq = arr_eq.shape[:2]
    lats_eq = np.linspace(n, s, h_eq)
    yn, ys = m2y(n_out), m2y(s_out)
    out_h = max(2, min(4096, int(round(w_eq * (yn - ys) / max(np.radians(e - w), 1e-6)))))
    out_lats = np.clip(y2m(np.linspace(yn, ys, out_h)), s_out, n_out)
    la_asc = lats_eq[::-1]
    clipped = np.clip(out_lats, lats_eq[-1], lats_eq[0])
    idxs = np.clip(np.searchsorted(la_asc, clipped, "left"), 0, h_eq - 1)
    rows = (h_eq - 1) - idxs
    return arr_eq[rows, :, :].astype(np.float32), [w, s_out, e, n_out]


def build_rgba(arr, composite):
    nan_mask = (np.isnan(arr[:, :, 0]) |
                np.isnan(arr[:, :, 1]) |
                np.isnan(arr[:, :, 2]))
    arr = np.nan_to_num(arr, nan=0.0)
    recipe = COMPOSITE_RECIPES.get(composite)
    _recipe_prebuilt = recipe is not None and all(g == 0.0 for _, _, g in recipe)
    if _recipe_prebuilt:
        arr = np.clip(arr, 0.0, 1.0)
    elif recipe:
        arr = apply_recipe(arr, recipe)
    else:
        for i in range(3):
            ch  = arr[:, :, i]
            pos = ch[ch > 0]
            lo  = np.percentile(pos, 2)  if pos.size else 0.
            hi  = np.percentile(pos, 98) if pos.size else 1.
            arr[:, :, i] = np.clip((ch - lo) / max(hi - lo, 1e-10), 0, 1)
        arr = np.clip(arr ** 0.7, 0, 1)
    h, w = arr.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = (arr[:, :, :3] * 255).clip(0, 255).astype(np.uint8)
    rgba[:, :, 3]  = np.where(nan_mask, 0, 255).astype(np.uint8)
    return rgba


def _render_one_satpy_resample(scn, composite: str, channels) -> Tuple[Optional[np.ndarray], Optional[list]]:
    """
    Python engine using satpy's OWN resampler (scn.resample) onto a Web-Mercator grid
    (same bbox/pixel size as --fcirgb-bbox/--fcirgb-res, so outputs are directly comparable).
    resampler: 'nearest' (pyresample KD-tree) or 'gradient_search'.
    """
    from pyresample.geometry import AreaDefinition

    name = {"satpy-nearest": "nearest", "satpy-gradient": "gradient_search"}[PY_OPTS["resampler"]]
    w, s, e, n = [float(v) for v in PY_OPTS["bbox"].split(",")]
    s, n = max(s, -85.0), min(n, 85.0)
    R = 6378137.0
    xmin, xmax = R * math.radians(w), R * math.radians(e)
    ymin = R * math.log(math.tan(math.pi / 4 + math.radians(s) / 2))
    ymax = R * math.log(math.tan(math.pi / 4 + math.radians(n) / 2))
    res = PY_OPTS["res"] * 1000.0
    width, height = max(1, round((xmax - xmin) / res)), max(1, round((ymax - ymin) / res))
    area = AreaDefinition("merc", "Web Mercator", "merc", "EPSG:3857",
                          width, height, (xmin, ymin, xmax, ymax))
    print(f"    satpy resample ({name}) → {height}×{width} Web-Mercator…")
    import dask
    rs = scn.resample(area, resampler=name)
    # netCDF4/HDF5 is not thread-safe: compute single-threaded (all channels in one graph),
    # exactly like the other Python path does. The threaded default gives "NetCDF: HDF error".
    with dask.config.set(scheduler="synchronous"):
        computed = dask.compute(*[rs[ch].data for ch in channels])
    bands = {}
    for ch, arr in zip(channels, computed):
        if isinstance(arr, np.ma.MaskedArray):
            arr = arr.filled(np.nan)
        bands[ch] = np.squeeze(arr).astype(np.float32)
    r, g, b = bands_to_rgb_inputs(composite, bands)
    rgba = build_rgba(np.stack([r, g, b], axis=-1), composite)
    bounds = [w, math.degrees(2 * math.atan(math.exp(ymin / R)) - math.pi / 2),
              math.degrees(xmax / R),
              math.degrees(2 * math.atan(math.exp(ymax / R)) - math.pi / 2)]
    return rgba, bounds


def render_one(scn, composite: str) -> Tuple[Optional[np.ndarray], Optional[list]]:
    import dask.array as dsa

    channels = RGB_CHANNEL_INPUTS.get(composite)
    if not channels:
        print(f"    ✗ no channel map for '{composite}'")
        return None, None

    print(f"    loading: {channels}")
    try:
        scn.load(list(channels))
    except Exception as e:
        print(f"    ✗ load error: {e}")
        return None, None

    if PY_OPTS["resampler"] != "kdtree":
        return _render_one_satpy_resample(scn, composite, channels)

    def _ch(name):
        if name not in scn:
            raise RuntimeError(f"channel '{name}' missing from scene")
        da = scn[name]
        try:
            arr = (da.data.compute(scheduler='synchronous')
                   if hasattr(da, 'data') and isinstance(da.data, dsa.Array)
                   else (da.compute().values if hasattr(da, 'compute') else da.values))
        except Exception:
            arr = da.values if hasattr(da, "values") else np.asarray(da)
        if isinstance(arr, np.ma.MaskedArray):
            arr = arr.filled(np.nan)
        return np.squeeze(arr).astype(np.float32)

    try:
        bands = {ch: _ch(ch) for ch in channels}
    except RuntimeError as e:
        print(f"    ✗ {e}")
        return None, None


    # ── align all bands to the largest shape ──────────────────────────
    shapes = [b.shape for b in bands.values()]
    target_shape = max(shapes, key=lambda s: s[0] * s[1])
    aligned = {}
    for name, arr in bands.items():
        if arr.shape == target_shape:
            aligned[name] = arr
        else:
            ry = target_shape[0] / arr.shape[0]
            rx = target_shape[1] / arr.shape[1]
            row_idx = np.clip((np.arange(target_shape[0]) / ry).astype(int), 0, arr.shape[0] - 1)
            col_idx = np.clip((np.arange(target_shape[1]) / rx).astype(int), 0, arr.shape[1] - 1)
            aligned[name] = arr[np.ix_(row_idx, col_idx)]
    bands = aligned
    # ────────────────────────────────────────────────────────────────


    r, g, b  = bands_to_rgb_inputs(composite, bands)
    arr_hwc  = np.stack([r, g, b], axis=-1)

    da   = scn[channels[0]]
    area = da.attrs.get("area") if hasattr(da, "attrs") else getattr(da, "area", None)
    if area is None:
        print(f"    ✗ no area definition")
        return None, None

    print(f"    reprojecting {arr_hwc.shape[0]}×{arr_hwc.shape[1]}…")
    arr_eq, bounds = reproject_bands(arr_hwc, area)
    print(f"    warping to Mercator…")
    arr_merc, bounds = warp_mercator(arr_eq, bounds)
    rgba = build_rgba(arr_merc, composite)
    return rgba, bounds


# ══════════════════════════════════════════════════════════════════════════════
#  PER-SLOT SUBPROCESS ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def _render_slot(slot_dir: Path, composites: list, seq_start: int) -> list:
    """
    Render all composites for ONE slot in a fresh subprocess.
    Prints results to stdout; parent reads them back.
    """
    manifest = []
    seq = seq_start

    try:
        scn_probe = load_fci_scene(slot_dir)
        ts = get_timestamp(scn_probe)
        del scn_probe
        gc.collect()
        print(f"  timestamp: {ts}", flush=True)
    except Exception as e:
        print(f"  ✗ could not load scene: {e}", flush=True)
        return manifest

    for composite in composites:
        print(f"  composite: {composite}", flush=True)
        try:
            scn = load_fci_scene(slot_dir)
        except Exception as e:
            print(f"  ✗ scene load failed for {composite}: {e}", flush=True)
            seq += 1
            continue

        rgba, bounds = render_one(scn, composite)
        del scn
        gc.collect()

        if rgba is None:
            seq += 1
            continue

        w, s, e, n = bounds
        fname = f"{seq}_{composite}_{ts}.png"
        fpath = EXPORT_DIR / fname
        save_png(rgba, fpath, bounds, composite, ts, engine="satpy")
        kb = fpath.stat().st_size / 1024
        print(f"  ✓ {fname}  ({rgba.shape[1]}×{rgba.shape[0]} px, {kb:.0f} KB)", flush=True)
        print(f"     bounds: W={w:.2f} S={s:.2f} E={e:.2f} N={n:.2f}", flush=True)
        manifest.append({
            "seq": seq, "file": fname, "composite": composite,
            "timestamp": ts, "bounds": [round(b, 4) for b in bounds],
            "shape": [rgba.shape[0], rgba.shape[1]],
        })
        seq += 1

    return manifest


def _run_python_engine(slot_dir: Path, composites: list, seq_start: int):
    """Render in a fresh subprocess (keeps HDF5/satpy state isolated)."""
    cmd = [
        sys.executable, __file__,
        "--composite", *composites,
        "--out-dir",    str(EXPORT_DIR),
        "--python-resampler", PY_OPTS["resampler"],
        f"--fcirgb-bbox={PY_OPTS['bbox']}",
        "--fcirgb-res", str(PY_OPTS["res"]),
        "--_slot-dir",  str(slot_dir),
        "--_seq-start", str(seq_start),
    ]
    return subprocess.run(cmd, text=True, capture_output=False)


def render_slot(slot_dir: Path, args, seq: int, fcirgb_bin: Optional[str],
                fcirgb_supported: set) -> int:
    """
    Render every requested composite of one slot. Composite i of the request gets
    sequence number seq+i (same numbering as before). Returns worst exit code.
    """
    if args.use_pyo3:
        rs_ok = set(_RS.composites())
        rc = 0
        norm = [c.lower().replace("-", "_") for c in args.composite]
        items = [(seq + i, c) for i, c in enumerate(norm) if c in rs_ok]
        if items and not _render_slot_pyo3(slot_dir, items, args):
            rc = 1
        done = {s for s, _ in items}
        for i, comp in enumerate(args.composite):
            if seq + i not in done:
                print(f"  '{comp}' is not supported by the pyo3 engine → using the Python engine for it", flush=True)
                rc = max(rc, _run_python_engine(slot_dir, [comp], seq + i).returncode)
        return rc

    if args.use_numba:
        nb_ok = _NB.supported_composites()
        rc = 0
        items = [(seq + i, _NB.find_recipe(c)) for i, c in enumerate(args.composite) if c in nb_ok or _NB.find_recipe(c)]
        if items:
            if not _render_slot_numba(slot_dir, items, args):
                rc = 1
        done = {s for s, _ in items}
        for i, comp in enumerate(args.composite):
            if seq + i not in done:
                print(f"  '{comp}' is not supported by the numba engine → using the Python engine for it", flush=True)
                rc = max(rc, _run_python_engine(slot_dir, [comp], seq + i).returncode)
        return rc

    if not args.use_fcirgb:
        return _run_python_engine(slot_dir, args.composite, seq).returncode

    rc = 0
    for i, comp in enumerate(args.composite):
        if comp in fcirgb_supported:
            _render_slot_fcirgb(slot_dir, [comp], seq + i, args, fcirgb_bin)
        else:
            print(f"  '{comp}' is not supported by fcirgb → using the Python engine for it", flush=True)
            rc = max(rc, _run_python_engine(slot_dir, [comp], seq + i).returncode)
    return rc


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    global EXPORT_DIR, DOWNLOAD_DIR, PNG_WRITER
    parser = argparse.ArgumentParser(
        description="Download FCI L1C slots and render RGB composites, one time step at a time.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python fci_export.py --composite dust --start 2026-06-20T12:00 --end 2026-06-20T15:00 --freq 1h
  python fci_export.py --composite natural_color airmass --start 2026-06-20T00:00 --end 2026-06-21T00:00 --freq 6h
  python fci_export.py --composite dust --hours-back 3 --freq 1h
  python fci_export.py --composite dust --hours-back 3 --use-fcirgb --remove_folder
  python fci_export.py --composite dust airmass --no-download --use-fcirgb --data-dir "W_XX-…_0000.zip_extracted"
  python fci_export.py --composite dust airmass ash --no-download --use-numba --data-dir "W_XX-…_0000.zip_extracted"
  python fci_export.py --composite dust --no-download --data-dir ./downloaded_fci --start 2026-06-12T12:00 --end 2026-06-12T18:00 --freq 1h

Frequency format: <integer><suffix>  e.g.  30m  1h  2h  6h  1d  2d
""",
    )
    parser.add_argument("--composite", "-c", nargs="+", default=[],
                        help="One or more composite names. If omitted, NOTHING is rendered: "
                             "the script only downloads and unzips")
    parser.add_argument("--start", type=str, default=None,
                        help="Start datetime UTC, e.g. 2026-06-20T12:00")
    parser.add_argument("--end",   type=str, default=None,
                        help="End datetime UTC, e.g. 2026-06-20T15:00")
    parser.add_argument("--hours-back", type=int, default=3,
                        help="If --start/--end not given, search last N hours (default: 3)")
    parser.add_argument("--freq", type=str, default="1h",
                        help="Time step between slots, e.g. 30m / 1h / 2h / 1d (default: 1h)")

    # ── data source / cleanup ─────────────────────────────────────────────────
    parser.add_argument("--no-download", action="store_true",
                        help="Do not download. Use already-extracted slot folders from --data-dir. "
                             "Needs no credentials and never deletes anything. Without --start/--end "
                             "every slot found is rendered.")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="With --no-download: one extracted slot folder "
                             "(e.g. 'W_XX-…_0000.zip_extracted') or a folder containing several "
                             "(default: --download-dir)")
    parser.add_argument("--out-dir", type=str, default=str(EXPORT_DIR),
                        help=f"Where the PNGs and manifest.json are written (default: {EXPORT_DIR})")
    parser.add_argument("--download-dir", type=str, default=str(DOWNLOAD_DIR),
                        help=f"Where downloaded slots are stored (default: {DOWNLOAD_DIR})")
    parser.add_argument("--remove_folder", "--remove-folder", dest="remove_folder",
                        action="store_true", default=False,
                        help="Delete the downloaded zip and the extracted slot folder after rendering "
                             "each step (default: OFF = everything is kept)")

    # ── fcirgb (Rust) / numba engines (mutually exclusive) ────────────────────
    eng = parser.add_mutually_exclusive_group()
    eng.add_argument("--use-fcirgb", action="store_true",
                     help="Render with the Rust fcirgb binary instead of satpy "
                          "(unsupported composites fall back to Python)")
    eng.add_argument("--use-numba", action="store_true",
                     help="Render with the numba port of the Rust engine (needs numba + h5py; "
                          "unsupported composites fall back to Python). Uses --fcirgb-bbox/-res/-resample.")
    eng.add_argument("--use-pyo3", action="store_true",
                     help="Python reads (h5py), Rust renders + writes PNGs in-process via the fcirgb_rs "
                          "PyO3 module. Reuses --numba-workers/--numba-threads/--fcirgb-*. "
                          "Unsupported composites fall back to Python.")
    parser.add_argument("--numba-workers", type=str, default="auto",
                        help="numba engine: processes that read chunk files in parallel "
                             "(auto = min(cores, 8); 0 = serial). Default: auto")
    parser.add_argument("--numba-png", choices=["fast", "pil"], default="fast",
                        help="numba engine PNG writer: fast = parallel deflate (default), pil = Pillow")
    parser.add_argument("--numba-threads", type=int, default=0,
                        help="numba engine: threads for the render kernel (default: all cores)")
    parser.add_argument("--python-resampler", choices=["kdtree", "satpy-nearest", "satpy-gradient"],
                        default="kdtree",
                        help="Python engine resampling: kdtree = this script's own pyresample KD-tree path "
                             "(default, unchanged); satpy-nearest / satpy-gradient = satpy's scn.resample onto "
                             "a Web-Mercator grid defined by --fcirgb-bbox/--fcirgb-res (same grid as the Rust "
                             "engine, handy for fair benchmarks)")
    parser.add_argument("--fcirgb-bin", type=str, default=None,
                        help="Path to the fcirgb binary (default: $FCIRGB_BIN, PATH, ./fcirgb/target/release)")
    parser.add_argument("--fcirgb-res", type=float, default=8.0,
                        help="fcirgb/numba output pixel size in km at the equator (default: 8 ≈ 2048 px wide "
                             "like the Python path; 2–4 for finer detail)")
    parser.add_argument("--fcirgb-bbox", type=str, default="-81,-81,81,81",
                        help="fcirgb/numba output W,S,E,N in degrees. Write it with '=' when it starts "
                             "with a minus sign: --fcirgb-bbox=-20,15,45,50 (default: -81,-81,81,81)")
    parser.add_argument("--fcirgb-compress", choices=["fast", "default", "best"], default="fast",
                        help="fcirgb PNG compression (lossless): fast = bigger files, default/best = smaller, slower")
    parser.add_argument("--fcirgb-resample", choices=["nearest", "bilinear"], default="nearest",
                        help="fcirgb/numba resampling (default: nearest)")

    parser.add_argument("--doctor", action="store_true",
                        help="Check the installation (Python packages, fcirgb binary, credentials) and exit")
    parser.add_argument("--list-composites", action="store_true",
                        help="List composites and which engine supports them, then exit")
    parser.add_argument("--version", action="version", version=f"fci_export {__version__}")

    # internal flag — used when the script re-launches itself per slot
    parser.add_argument("--_slot-dir",  type=str, default=None)
    parser.add_argument("--_seq-start", type=int, default=1)
    args = parser.parse_args()
    # Accept both --composite dust natural_color and --composite dust,natural_color
    args.composite = [c for token in args.composite for c in token.split(",") if c]

    PNG_WRITER   = args.numba_png
    EXPORT_DIR   = Path(args.out_dir)
    DOWNLOAD_DIR = Path(args.download_dir)
    PY_OPTS.update(resampler=args.python_resampler, bbox=args.fcirgb_bbox, res=args.fcirgb_res)

    if args.doctor:
        sys.exit(doctor(args))
    if args.list_composites:
        list_composites(args)
        return

    download_only = not args.composite and not args._slot_dir
    if download_only and args.no_download:
        sys.exit("Nothing to do: no --composite given and --no-download set.")
    if not download_only:
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    # ── INTERNAL MODE: render one slot, print manifest JSON ───────────────────
    if args._slot_dir:
        results = _render_slot(Path(args._slot_dir), args.composite, args._seq_start)
        print(f"__MANIFEST_JSON__:{json.dumps(results)}", flush=True)
        return

    # ── NORMAL MODE ───────────────────────────────────────────────────────────
    fcirgb_bin, fcirgb_supported = None, set()
    if download_only:
        pass  # no engine needed
    elif args.use_fcirgb:
        fcirgb_bin = find_fcirgb(args.fcirgb_bin)
        fcirgb_supported = fcirgb_composites(fcirgb_bin)
    if args.use_pyo3 and not download_only:
        init_pyo3_engine(args)
    if args.use_numba and not download_only:
        init_numba_engine(args)          # JIT load/compile + warm-up happen HERE, before any slot is timed
    if not args.no_download:
        require_credentials()
        DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    have_range = bool(args.start and args.end)
    if have_range:
        start_dt = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
        end_dt   = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
    else:
        end_dt   = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(hours=args.hours_back)

    local_slots: List[Path] = []
    if args.no_download:
        data_dir = args.data_dir or str(DOWNLOAD_DIR)
        local_slots = find_local_slots(Path(data_dir))
        if not local_slots:
            sys.exit(f"No extracted FCI slots (*.nc) found in {data_dir}")

    step = parse_freq(args.freq)
    if args.no_download and not have_range:
        # no time range given: render every slot found, one step each
        windows = [(None, None)] * len(local_slots)
    else:
        windows = time_steps(start_dt, end_dt, step)
    n_steps = len(windows)

    engine_label = ("fcirgb (" + fcirgb_bin + ")" if args.use_fcirgb
                    else "pyo3 (h5py read + Rust render/PNG, in-process)" if args.use_pyo3
                    else "numba (in-process)" if args.use_numba
                    else "satpy / Python, resampler=" + args.python_resampler)
    print(f"\n{'═'*60}")
    print(f"Xenia — FCI batch export")
    print(f"  Composites : {', '.join(args.composite) if args.composite else '(none: download + unzip only)'}")
    if args.no_download and not have_range:
        print(f"  Source     : local slots in {args.data_dir or DOWNLOAD_DIR}  ({len(local_slots)} found, all rendered)")
    else:
        print(f"  Range      : {start_dt.strftime('%Y-%m-%dT%H:%M')} → {end_dt.strftime('%Y-%m-%dT%H:%M')} UTC")
        print(f"  Frequency  : {args.freq}  ({n_steps} time step{'s' if n_steps != 1 else ''})")
        if args.no_download:
            print(f"  Source     : local slots in {args.data_dir or DOWNLOAD_DIR}  ({len(local_slots)} found)")
    print(f"  Engine     : {engine_label}")
    if args.no_download:
        print(f"  Downloads  : disabled (local files are never deleted)")
    elif args.remove_folder:
        print(f"  Downloads  : will be DELETED after rendering (--remove_folder)")
    else:
        print(f"  Downloads  : kept (use --remove_folder to delete after rendering)")
    if download_only:
        print(f"  Data dir   : {DOWNLOAD_DIR.resolve()}")
    else:
        print(f"  Output     : {EXPORT_DIR.resolve()}")
    print(f"{'═'*60}")

    seq = 1

    for step_i, (win_start, win_end) in enumerate(windows, 1):
        label = f"[{step_i}/{n_steps}]"

        # 1. Get the slot: download (max 1 slot per window) or pick a local one
        if args.no_download:
            slot_dir = (pick_local_slot(local_slots, win_start, win_end)
                        if win_start is not None else local_slots[step_i - 1])
            if slot_dir is None:
                print(f"  {label} No local slot between {win_start.strftime('%Y-%m-%dT%H:%M')} and "
                      f"{win_end.strftime('%Y-%m-%dT%H:%M')} — skipping.")
                continue
            print(f"\n{'─'*60}\n  {label}  local slot: {slot_dir.name}\n{'─'*60}")
        else:
            slot_dir = download_one_slot(win_start, win_end, label, keep_zip=not args.remove_folder)
            if slot_dir is None:
                print(f"  {label} Skipping — no data.")
                continue

        if download_only:
            print(f"  {label} Downloaded + unzipped, not rendering (no --composite): {slot_dir}")
            continue

        was_cached = not (slot_dir.parent == DOWNLOAD_DIR and
                          str(slot_dir).endswith(str(slot_dir.name)))
        # More reliable cache check: if the dir existed before we tried to download
        # it, treat it as cached (don't delete after rendering)
        pre_existed = False
        try:
            pre_existed = slot_dir.stat().st_mtime < time.time() - 5
        except Exception:
            pass

        # 2. Render (fcirgb binary, numba, or a fresh satpy subprocess)
        print(f"\n  {label} Rendering…")
        rc = render_slot(slot_dir, args, seq, fcirgb_bin, fcirgb_supported)
        if rc != 0:
            print(f"  {label} ✗ renderer exited with code {rc}")

        # Advance seq counter by counting PNGs produced so far
        seq = len(list(EXPORT_DIR.glob("*.png"))) + 1

        # 3. Delete the download to free disk space
        #    Only with --remove_folder. Never delete local (--no-download) data,
        #    or a slot that was already on disk before this run
        if args.no_download or not args.remove_folder:
            print(f"  {label} Keeping slot: {slot_dir.name}")
        elif not pre_existed:
            cleanup_slot(slot_dir)
        else:
            print(f"  {label} Keeping cached slot: {slot_dir.name}")

        # 4. Explicit GC between steps
        gc.collect()
        print()

    # ── summary ───────────────────────────────────────────────────────────────
    if download_only:
        print(f"\n{'═'*60}\nDone! Slots are in {DOWNLOAD_DIR.resolve()}\n{'═'*60}")
        return

    pngs = sorted(
        EXPORT_DIR.glob("*.png"),
        key=lambda p: [int(t) if t.isdigit() else t for t in p.stem.split("_")],
    )

    manifest_path = write_manifest(EXPORT_DIR)

    print(f"\n{'═'*60}")
    print(f"Done!  {len(pngs)} PNG(s) in {EXPORT_DIR.resolve()}")
    if manifest_path:
        print(f"Manifest: {manifest_path}")
    print(f"{'═'*60}")
    for i, p in enumerate(pngs, 1):
        print(f"  {i:>3}. {p.name}")




if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
fci_download.py — download + unzip MTG FCI L1C NR slots from EUMETSAT. Nothing else.

Nothing is rendered and nothing is deleted (the .zip is removed after a
successful unzip unless you pass --keep-zip).

Credentials: EUMETSAT_KEY and EUMETSAT_SECRET, from a .env file next to the
script (or from real environment variables).

Examples
  python fci_download.py --start 2026-12-07T07:00 --end 2026-12-08T16:00 --freq 1h
  python fci_download.py --hours-back 6 --freq 30m
  python fci_download.py --product hrfi --start 2026-12-07T11:00 --end 2026-12-07T12:00   # 500 m data
  python fci_download.py --product both --start 2026-12-07T11:00 --end 2026-12-07T12:00    # FDHSI + HRFI
  python fci_download.py --start 2026-12-07T07:00 --end 2026-12-07T12:00 --out-dir /data/fci --keep-zip
"""
import argparse
import os
import re
import sys
import time
import zipfile
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
EUMETSAT_KEY = os.getenv("EUMETSAT_KEY", "")
EUMETSAT_SECRET = os.getenv("EUMETSAT_SECRET", "")
COLLECTIONS = {
    "fdhsi": "EO:EUM:DAT:0662",   # FCI L1C Normal Resolution (1 km / 2 km)
    "hrfi":  "EO:EUM:DAT:0665",   # FCI L1C High Resolution (500 m / 1 km): vis_06, nir_22, ir_38, ir_105
}


def parse_freq(s: str) -> timedelta:
    m = re.fullmatch(r"(\d+)([mhd])", s.strip().lower())
    if not m or int(m.group(1)) <= 0:
        sys.exit(f"Invalid --freq '{s}'. Use <int><m|h|d>, e.g. 30m, 1h, 2d.")
    k, u = int(m.group(1)), m.group(2)
    return {"m": timedelta(minutes=k), "h": timedelta(hours=k), "d": timedelta(days=k)}[u]


def time_steps(start, end, step):
    out, t = [], start
    while t < end:
        out.append((t, min(t + step, end)))
        t += step
    return out


def download_one_slot(window_start, window_end, label, out_dir: Path, collection_id, keep_zip=False):
    import eumdac

    print(f"\n{'─'*60}\n  {label}  {window_start:%Y-%m-%dT%H:%M} → {window_end:%Y-%m-%dT%H:%M} UTC\n{'─'*60}")
    try:
        token = eumdac.AccessToken((EUMETSAT_KEY, EUMETSAT_SECRET))
        collection = eumdac.DataStore(token).get_collection(collection_id)
        products = list(collection.search(dtstart=window_start, dtend=window_end))
    except Exception as e:
        print(f"  ✗ EUMETSAT search error: {e}")
        return None
    if not products:
        print("  ✗ No FCI products found in this window — skipping.")
        return None

    product = products[0]
    dest_dir = out_dir / str(product)
    zip_path = out_dir / f"{product}.zip"

    if dest_dir.exists() and list(dest_dir.rglob("*.nc")):
        print(f"  ✓ Already on disk, skipping download: {dest_dir.name}")
        return dest_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        print(f"  Downloading {product}…")
        with product.open() as remote, open(zip_path, "wb") as local:
            t0, total = time.time(), 0
            while chunk := remote.read(1024 * 1024):
                local.write(chunk)
                total += len(chunk)
                print(f"\r    {total/1e6:.1f} MB  {total/1e6/max(time.time()-t0, 0.1):.1f} MB/s  ",
                      end="", flush=True)
        print("\n  Extracting…")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
        if not keep_zip:
            zip_path.unlink(missing_ok=True)
        print(f"  ✓ Ready: {dest_dir}")
        return dest_dir
    except Exception as e:
        print(f"\n  ✗ Download/extract failed: {e}")
        shutil.rmtree(dest_dir, ignore_errors=True)
        zip_path.unlink(missing_ok=True)
        return None


def main():
    ap = argparse.ArgumentParser(description="Download + unzip FCI L1C NR slots from EUMETSAT.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--start", help="UTC start, e.g. 2026-12-07T07:00")
    ap.add_argument("--end", help="UTC end, e.g. 2026-12-08T16:00")
    ap.add_argument("--hours-back", type=int, default=3,
                    help="If --start/--end are not given: last N hours up to now (default 3)")
    ap.add_argument("--freq", default="1h", help="Step between slots: 30m, 1h, 6h, 1d … (default 1h)")
    ap.add_argument("--out-dir", default="./downloaded_fci",
                    help="Where slot folders are stored (default ./downloaded_fci)")
    ap.add_argument("--product", choices=["fdhsi", "hrfi", "both"], default="fdhsi",
                    help="fdhsi = normal resolution (default); hrfi = high resolution 500 m; both = download both")
    ap.add_argument("--keep-zip", action="store_true", help="Keep the .zip after unzipping")
    args = ap.parse_args()

    if not EUMETSAT_KEY or not EUMETSAT_SECRET:
        sys.exit("Set EUMETSAT_KEY and EUMETSAT_SECRET in a .env file next to this script:\n"
                 "  EUMETSAT_KEY=your_consumer_key\n  EUMETSAT_SECRET=your_consumer_secret")

    if bool(args.start) != bool(args.end):
        sys.exit("Give both --start and --end, or neither (then --hours-back is used).")
    if args.start:
        start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
        end = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
    else:
        end = datetime.now(timezone.utc)
        start = end - timedelta(hours=args.hours_back)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    windows = time_steps(start, end, parse_freq(args.freq))
    print(f"FCI download: {len(windows)} step(s), {start:%Y-%m-%dT%H:%M} → {end:%Y-%m-%dT%H:%M} UTC → {out_dir.resolve()}")

    products = ["fdhsi", "hrfi"] if args.product == "both" else [args.product]
    ok = 0
    for prod in products:
        for i, (ws, we) in enumerate(windows, 1):
            if download_one_slot(ws, we, f"{prod} [{i}/{len(windows)}]", out_dir, COLLECTIONS[prod], args.keep_zip):
                ok += 1
    print(f"\nDone: {ok}/{len(windows) * len(products)} slot(s) available in {out_dir.resolve()}")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# benchmark.sh — ONE benchmark for all fcirgb engines on one real FCI slot.
#
# Engines   satpy (kdtree / nearest / gradient resampler)
#           numba (nearest / bilinear)
#           fcirgb Rust CLI (nearest / bilinear)
#           C++ port (optional, see CPP_CMD)
# Scenarios A = 1 composite, B = several composites (shares the channel reads)
# Measures  wall time of the WHOLE process (python start-up + read + render + PNG),
#           peak memory, PNG size. Median of N repeats after one untimed warm-up.
# Output    results/<timestamp>/results.md  (table to paste into the README)
#                               results.csv  (every single run)
#                               run.log, accuracy.txt
#
# Usage (from the fci-export folder, venv active):
#   SLOT="/path/to/W_XX-...zip_extracted" bash benchmarks/benchmark.sh      # one slot
#   SLOTS_DIR=downloaded_fci MAX_SLOTS=6 N=1 bash benchmarks/benchmark.sh   # many slots
#     SLOTS_DIR = a folder whose sub-folders are unzipped slots (.zip files are ignored).
#     Every slot is benchmarked on its own; the table uses the median over all runs.
#
# Options (environment variables):
#   COMPS="dust airmass ash"   composites; scenario A uses the first one, B uses all
#   RES=8.8                    output pixel size in km        (default 8.8 = the fixed 2048-px grid of
#                              satpy-kdtree, so ALL engines produce the same size; use RES=2 for a
#                              heavy run and ENGINES=... without satpy-kdtree)
#   BBOX="-81,-81,81,81"       output area W,S,E,N            (default full disk)
#   N=3                        timed repeats per engine and slot (default 3)
#   SLOTS_DIR=...  MAX_SLOTS=6  benchmark several slots (first MAX_SLOTS, sorted by name; default all)
#   WARMUP=1                   untimed warm-up run before each engine/slot (0 = off)
#   ENGINES="satpy-kdtree numba-nearest fcirgb-nearest"   run only these
#   FCIRGB_BIN=/path/to/fcirgb   Rust binary (auto-detected if on PATH or ../fcirgb/target/release)
#   CPP_BIN=/path/to/fcirgb_cpp   C++ binary (auto-detected: PATH, ~/.local/bin, ./fcirgb_cpp);
#                              called like the Rust CLI:  fcirgb_cpp render a,b,c SLOT -o OUT --bbox= --res --overwrite
#   CPP_CMD='...{slot} {out} {res} {bbox} {comp}...'   optional: custom C++ command, once per composite
#   EXPORT=/path/to/fci_export.py   (default: ../fci_export.py next to this folder, or ./fci_export.py)
set -uo pipefail

# Greek/German/... locales print decimals as "11,62" and make printf/awk choke on "11.62".
unset LC_ALL; export LC_NUMERIC=C

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLOT="${SLOT:-${1:-}}"
SLOTS_DIR="${SLOTS_DIR:-}"
MAX_SLOTS="${MAX_SLOTS:-0}"
WARMUP="${WARMUP:-1}"
COMPS="${COMPS:-dust airmass ash}"
RES="${RES:-8.8}"
BBOX="${BBOX:--81,-81,81,81}"
N="${N:-3}"
ALL_ENGINES="satpy-kdtree satpy-nearest satpy-gradient numba-nearest numba-bilinear fcirgb-nearest fcirgb-bilinear cpp"
ENGINES="${ENGINES:-$ALL_ENGINES}"

say(){ printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
die(){ printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------- locate things ----------------------------------------------------
SLOT_LIST=()
if [ -n "$SLOTS_DIR" ]; then
  [ -d "$SLOTS_DIR" ] || die "SLOTS_DIR not found: $SLOTS_DIR"
  while IFS= read -r d; do
    [ -n "$(find "$d" -name '*.nc' -print -quit 2>/dev/null)" ] && SLOT_LIST+=("$(cd "$d" && pwd)")
  done < <(find "$SLOTS_DIR" -mindepth 1 -maxdepth 1 -type d | sort)
  [ "$MAX_SLOTS" -gt 0 ] && SLOT_LIST=("${SLOT_LIST[@]:0:$MAX_SLOTS}")
  [ ${#SLOT_LIST[@]} -gt 0 ] || die "no unzipped slots (folders with .nc files) in $SLOTS_DIR"
elif [ -n "$SLOT" ] && [ -d "$SLOT" ]; then
  SLOT_LIST=("$SLOT")
else
  die 'set SLOT to one extracted slot folder, or SLOTS_DIR to a folder of slots'
fi
command -v python >/dev/null || die "python not on PATH (activate your venv)"
[ -x /usr/bin/time ] || die "GNU time missing:  sudo apt install time"

for c in "${EXPORT:-}" "$HERE/../fci_export.py" "$HERE/fci_export.py" "./fci_export.py"; do
  [ -n "$c" ] && [ -f "$c" ] && { EXPORT="$(cd "$(dirname "$c")" && pwd)/$(basename "$c")"; break; }
done
[ -n "${EXPORT:-}" ] || die "fci_export.py not found (set EXPORT=/path/to/fci_export.py)"
EXPDIR="$(dirname "$EXPORT")"

if [ -z "${FCIRGB_BIN:-}" ]; then
  for c in "$(command -v fcirgb 2>/dev/null)" "$EXPDIR/../fcirgb/target/release/fcirgb" "$HOME/.cargo/bin/fcirgb"; do
    [ -n "$c" ] && [ -x "$c" ] && { FCIRGB_BIN="$c"; break; }
  done
fi
export FCIRGB_BIN="${FCIRGB_BIN:-}"

if [ -z "${CPP_BIN:-}" ] && [ -z "${CPP_CMD:-}" ]; then
  for c in "$(command -v fcirgb_cpp 2>/dev/null)" "$HOME/.local/bin/fcirgb_cpp" "$EXPDIR/fcirgb_cpp"; do
    [ -n "$c" ] && [ -x "$c" ] && { CPP_BIN="$c"; break; }
  done
fi
CPP_BIN="${CPP_BIN:-}"

TS="$(date +%Y%m%d_%H%M%S)"
OUTROOT="$HERE/results/$TS"; mkdir -p "$OUTROOT"
CSV="$OUTROOT/results.csv"; LOG="$OUTROOT/run.log"
echo "engine,scenario,slot,rep,wall_s,rss_mb,n_png,png_kb" > "$CSV"
exec > >(tee -a "$LOG") 2>&1

read -ra COMP_ARR <<< "$COMPS"
FIRST="${COMP_ARR[0]}"
COMMA="$(IFS=,; echo "${COMP_ARR[*]}")"

# ---------- which engines can run? --------------------------------------------
say "checking engines"
RUNNABLE=()
have(){ case " $ENGINES " in *" $1 "*) return 0;; *) return 1;; esac; }
for e in $ENGINES; do
  case "$e" in
    satpy-*)  python -c "import satpy, pyresample" 2>/dev/null && RUNNABLE+=("$e") || echo "  skip $e: satpy/pyresample not installed (pip install -r requirements-satpy.txt)";;
    numba-*)  (cd "$EXPDIR" && python -c "import numba, h5py, fcinumba, fcinumba_io" 2>/dev/null) && RUNNABLE+=("$e") || echo "  skip $e: numba/h5py or fcinumba.py/fcinumba_io.py missing";;
    fcirgb-*) [ -n "$FCIRGB_BIN" ] && RUNNABLE+=("$e") || echo "  skip $e: fcirgb binary not found (set FCIRGB_BIN)";;
    cpp)      { [ -n "$CPP_BIN" ] || [ -n "${CPP_CMD:-}" ]; } && RUNNABLE+=("$e") || echo "  skip cpp: fcirgb_cpp not found (set CPP_BIN=/path/to/fcirgb_cpp)";;
    *) echo "  unknown engine '$e'";;
  esac
done
[ ${#RUNNABLE[@]} -gt 0 ] || die "no engine can run"
echo "  will run: ${RUNNABLE[*]}"
[ -n "$FCIRGB_BIN" ] && echo "  fcirgb: $FCIRGB_BIN ($("$FCIRGB_BIN" --version 2>&1 | head -1))"
[ -n "$CPP_BIN" ] && echo "  c++   : $CPP_BIN"
if have satpy-kdtree && [ "$RES" != "8.8" ]; then
  echo "  !! satpy-kdtree ignores RES (always a 2048-px-wide grid ~8.8 km): at RES=$RES it is NOT comparable (far fewer pixels). Drop it:"
  echo "     ENGINES=\"satpy-nearest satpy-gradient numba-nearest numba-bilinear fcirgb-nearest fcirgb-bilinear cpp\""
fi
echo "  slots: ${#SLOT_LIST[@]}"; for d in "${SLOT_LIST[@]}"; do echo "         $(basename "$d" | cut -c1-120)"; done
echo "  comps: A=[$FIRST]  B=[$COMPS]   res=${RES} km   bbox=$BBOX   N=$N"
echo "  cpu  : $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs) ($(nproc) threads)   ram: $(free -g | awk '/Mem:/{print $2}') GB"

# ---------- one engine, one run ------------------------------------------------
# build_cmd <engine> <outdir> <comp-list...>  -> prints the command line (as a bash string)
build_cmd(){
  local e=$1 out=$2; shift 2
  local comps=("$@") cj; cj="$(IFS=,; echo "${comps[*]}")"
  case "$e" in
    satpy-kdtree)   echo "python '$EXPORT' -c ${comps[*]} --no-download --data-dir '$SLOT' --fcirgb-res $RES --fcirgb-bbox='$BBOX' --python-resampler kdtree --out-dir '$out'";;
    satpy-nearest)  echo "python '$EXPORT' -c ${comps[*]} --no-download --data-dir '$SLOT' --fcirgb-res $RES --fcirgb-bbox='$BBOX' --python-resampler satpy-nearest --out-dir '$out'";;
    satpy-gradient) echo "python '$EXPORT' -c ${comps[*]} --no-download --data-dir '$SLOT' --fcirgb-res $RES --fcirgb-bbox='$BBOX' --python-resampler satpy-gradient --out-dir '$out'";;
    numba-nearest)  echo "python '$EXPORT' -c ${comps[*]} --no-download --data-dir '$SLOT' --fcirgb-res $RES --fcirgb-bbox='$BBOX' --use-numba --fcirgb-resample nearest --out-dir '$out'";;
    numba-bilinear) echo "python '$EXPORT' -c ${comps[*]} --no-download --data-dir '$SLOT' --fcirgb-res $RES --fcirgb-bbox='$BBOX' --use-numba --fcirgb-resample bilinear --out-dir '$out'";;
    fcirgb-nearest) echo "'$FCIRGB_BIN' render $cj '$SLOT' -o '$out' --bbox='$BBOX' --res $RES --resample nearest --compress fast --overwrite";;
    fcirgb-bilinear)echo "'$FCIRGB_BIN' render $cj '$SLOT' -o '$out' --bbox='$BBOX' --res $RES --resample bilinear --compress fast --overwrite";;
    cpp)            if [ -z "${CPP_CMD:-}" ]; then
                      echo "'$CPP_BIN' render $cj '$SLOT' -o '$out' --bbox='$BBOX' --res $RES --overwrite"; return
                    fi
                    local s="" c x
                    for c in "${comps[@]}"; do
                      x="$CPP_CMD"; x="${x//\{slot\}/\'$SLOT\'}"; x="${x//\{out\}/\'$out\'}"
                      x="${x//\{res\}/$RES}"; x="${x//\{bbox\}/$BBOX}"; x="${x//\{comp\}/$c}"
                      s+="$x && "
                    done; echo "${s% && }";;
  esac
}

# run_one <engine> <scenario> <rep|warmup> <comps...>
run_one(){
  local e=$1 sc=$2 rep=$3; shift 3
  local out="$OUTROOT/png/$e/$sc"; rm -rf "$out"; mkdir -p "$out"
  local cmd; cmd="$(build_cmd "$e" "$out" "$@")"
  local tf; tf="$(mktemp)"
  ( cd "$EXPDIR" && /usr/bin/time -f "%e %M" -o "$tf" bash -c "$cmd" > "$OUTROOT/engine_${e}_${sc}.log" 2>&1 )
  local rc=$?
  local wall rss npng kb
  read -r wall rss < <(tail -1 "$tf"); rm -f "$tf"
  npng=$(find "$out" -name '*.png' | wc -l)
  kb=$(find "$out" -name '*.png' -printf '%s\n' | awk '{s+=$1} END{printf "%d", s/1024}')
  if [ $rc -ne 0 ] || [ "$npng" -lt "$#" ]; then
    echo "    !! $e/$sc/slot$SLOT_IDX/$rep FAILED (exit $rc, $npng PNG) — see engine_${e}_${sc}.log"; return 1
  fi
  if [ "$rep" = warmup ]; then printf '    %-15s %s warm-up  %6.2f s\n' "$e" "$sc" "$wall"
  else
    printf '    %-15s %s rep %s    %6.2f s  %6.0f MB  %s PNG\n' "$e" "$sc" "$rep" "$wall" "$(awk "BEGIN{print $rss/1024}")" "$npng"
    echo "$e,$sc,$SLOT_IDX,$rep,$wall,$(awk "BEGIN{printf \"%.0f\", $rss/1024}"),$npng,$kb" >> "$CSV"
  fi
  return 0
}

# ---------- prime numba's compile cache (kept out of the timings) -------------
if have numba-nearest || have numba-bilinear; then
  say "priming numba cache (compile happens here, not in the timings)"
  (cd "$EXPDIR" && python -c "import fcinumba; print('  warm-up', round(fcinumba.warmup(),2), 's')") || echo "  (warm-up failed; first numba run will include compilation)"
fi

# ---------- main loop ---------------------------------------------------------
SLOT_IDX=0
for SLOT in "${SLOT_LIST[@]}"; do
  SLOT_IDX=$((SLOT_IDX+1))
  say "slot $SLOT_IDX/${#SLOT_LIST[@]}: $(basename "$SLOT" | cut -c1-100)"
  for sc in A B; do
    if [ $sc = A ]; then CL=("$FIRST"); else CL=("${COMP_ARR[@]}"); fi
    [ $sc = B ] && [ ${#COMP_ARR[@]} -lt 2 ] && continue
    echo "  scenario $sc: ${CL[*]}"
    for e in "${RUNNABLE[@]}"; do
      [ "$WARMUP" = 1 ] && { run_one "$e" "$sc" warmup "${CL[@]}" || continue; }
      for i in $(seq "$N"); do run_one "$e" "$sc" "$i" "${CL[@]}"; done
    done
  done
done

# ---------- accuracy vs fcirgb-nearest (optional) ------------------------------
if [ -f "$EXPDIR/compare_png.py" ] && [ -d "$OUTROOT/png/fcirgb-nearest/A" ]; then
  say "accuracy vs fcirgb-nearest (compare_png.py, scenario A)"
  REF=$(find "$OUTROOT/png/fcirgb-nearest/A" -name '*.png' | head -1)
  for e in "${RUNNABLE[@]}"; do
    [ "$e" = fcirgb-nearest ] && continue
    P=$(find "$OUTROOT/png/$e/A" -name '*.png' 2>/dev/null | head -1); [ -n "$P" ] || continue
    echo "--- $e vs fcirgb-nearest" | tee -a "$OUTROOT/accuracy.txt"
    (cd "$EXPDIR" && python compare_png.py "$REF" "$P" 2>&1 | tail -6) | tee -a "$OUTROOT/accuracy.txt"
  done
fi

# ---------- results table -------------------------------------------------------
say "results"
python - "$CSV" "$OUTROOT/results.md" "${#SLOT_LIST[@]} slot(s)" "$RES" "$BBOX" "$N" "$FIRST" "$COMPS" <<'PY'
import csv, sys, statistics as st
from collections import defaultdict
csv_path, md_path, slot, res, bbox, n, first, comps = sys.argv[1:9]
rows = defaultdict(list)
for r in csv.DictReader(open(csv_path)):
    rows[(r["scenario"], r["engine"])].append(r)
order = ["satpy-kdtree","satpy-nearest","satpy-gradient","numba-nearest","numba-bilinear",
         "fcirgb-nearest","fcirgb-bilinear","cpp"]
label = {"satpy-kdtree":"satpy + pyresample (kdtree)","satpy-nearest":"satpy (nearest)",
         "satpy-gradient":"satpy (gradient search)","numba-nearest":"numba (nearest)",
         "numba-bilinear":"numba (bilinear)","fcirgb-nearest":"fcirgb Rust (nearest)",
         "fcirgb-bilinear":"fcirgb Rust (bilinear)","cpp":"C++ port"}
out = [f"# Benchmark\n",
       f"- data: {slot} (MTG FCI L1C FDHSI full-disk, 10-min slots)",
       f"- output: {res} km pixels, bbox `{bbox}`; {n} timed run(s) per engine and slot, median reported",
       f"- wall time = whole process incl. Python start-up, reading, rendering and PNG writing; "
       f"memory = peak RSS reported by GNU time\n"]
for sc, comp, title in (("A", first, f"A. one composite ({first})"),
                        ("B", comps,  f"B. several composites ({comps.replace(' ', ', ')})")):
    present = [e for e in order if rows.get((sc, e))]
    if not present: continue
    base = st.median(float(r["wall_s"]) for r in rows[(sc, "satpy-kdtree")]) if rows.get((sc, "satpy-kdtree")) else None
    out += [f"## {title}\n", "| engine | runs | median time | min | max | peak memory | PNG size | speed-up vs satpy kdtree |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for e in present:
        rs = rows[(sc, e)]
        w = [float(r["wall_s"]) for r in rs]; m = st.median(w)
        mem = st.median(float(r["rss_mb"]) for r in rs)
        kb = st.median(float(r["png_kb"]) for r in rs)
        sp = f"{base/m:.1f}×" if base else "–"
        out.append(f"| {label[e]} | {len(w)} | {m:.2f} s | {min(w):.2f} s | {max(w):.2f} s | {mem/1024:.2f} GB | {kb/1024:.1f} MB | {sp} |")
    out.append("")
if rows and any(k[1] == "satpy-kdtree" for k in rows) and abs(float(res) - 8.8) > 0.05:
    out.append("> Note: satpy (kdtree) always renders a fixed 2048-px-wide grid (~8.8 km), so at "
               f"{res} km it computes far fewer pixels than the other engines and is not comparable.\n")
open(md_path, "w").write("\n".join(out))
print("\n".join(out))
PY
echo; echo "Saved: $OUTROOT/results.md  (+ results.csv, run.log, accuracy.txt)"

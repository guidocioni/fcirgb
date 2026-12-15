#!/usr/bin/env bash
# benchmark.sh — ONE benchmark for all fcirgb engines on one (or many) real FCI slot(s).
#
# Engines   satpy (kdtree / nearest / gradient resampler)
#           numba (nearest / bilinear)
#           fcirgb Rust CLI (nearest / bilinear)
#           optimized C++ CLI (nearest / bilinear)  — same CLI as Rust  [cppopt-*]
#           old C++ port (optional, see CPP_BIN / CPP_CMD)              [cpp]
# Scenarios A = 1 composite, B = several composites (shares the channel reads)
# Measures  wall time of the WHOLE process (python start-up + read + render + PNG),
#           read / render / write split for EVERY run (parsed from each engine's own log),
#           peak memory, PNG size. Median of N repeats after one untimed warm-up.
# Output    results/<timestamp>/results.md  (summary tables + every single run)
#                               results.csv  (every single run, incl. read_s/render_s/write_s)
#                               run.log, accuracy.txt, engine_<engine>_<scenario>.log
#
# Usage (from the fci-export folder, venv active):
#   SLOT="/path/to/W_XX-...zip_extracted" bash benchmarks/benchmark.sh      # one slot
#   SLOTS_DIR=downloaded_fci MAX_SLOTS=6 N=1 bash benchmarks/benchmark.sh   # many slots
#
# Options (environment variables):
#   COMPS="dust airmass ash"   composites; scenario A uses the first one, B uses all
#   RES=8.8                    output pixel size in km (8.8 = satpy-kdtree's fixed 2048-px grid)
#   BBOX="-81,-81,81,81"       output area W,S,E,N (default full disk)
#   N=3                        timed repeats per engine and slot
#   SLOTS_DIR=...  MAX_SLOTS=6  several slots
#   WARMUP=1                   untimed warm-up run before each engine/slot (0 = off)
#   ENGINES="fcirgb-nearest cppopt-nearest"   run only these
#   FCIRGB_BIN=/path/to/fcirgb       Rust binary (auto: PATH, ../fcirgb/target/release, ~/.cargo/bin)
#   CPPOPT_BIN=/path/to/fcirgb       optimized C++ binary
#                                    (auto: ~/Desktop/fcirgb_v3/New folder/fcirgb-cpp/build/fcirgb)
#   CPP_BIN / CPP_CMD                old C++ port (as before)
#   COMPRESS_FLAG="--compress fast"  PNG flag passed to BOTH Rust and optimized C++ (set "" to drop)
#   PY_ARGS / RUST_ARGS / CPPOPT_ARGS  extra flags appended to the python / Rust / C++ commands,
#                                    e.g. a flag that makes the tool print its stage timings
#   EXPORT=/path/to/fci_export.py
#
# Stage timings: the read/render/write columns come from the lines each engine prints itself
# (stdout+stderr): a stage word directly followed by its time, e.g. "read 0.18s ... render 0.13s
# write 0.06s", "read: 0.31 s", "render=120ms". Sub-timings like "meta 0.08s" are ignored. "other" = total − read − render − write
# (process start-up, imports, overhead). If an engine prints nothing, its columns show "-".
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
COMPRESS_FLAG="${COMPRESS_FLAG---compress fast}"
PY_ARGS="${PY_ARGS:-}"; RUST_ARGS="${RUST_ARGS:-}"; CPPOPT_ARGS="${CPPOPT_ARGS:-}"
ALL_ENGINES="satpy-kdtree satpy-nearest satpy-gradient numba-nearest numba-bilinear fcirgb-nearest fcirgb-bilinear cppopt-nearest cppopt-bilinear cpp"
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
  SLOT_LIST=("$(cd "$SLOT" && pwd)")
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

# optimized C++ (same CLI as the Rust binary). Path has a space -> always quoted below.
if [ -z "${CPPOPT_BIN:-}" ]; then
  for c in "$HOME/Desktop/fcirgb_v3/New folder/fcirgb-cpp/build/fcirgb" \
           "$EXPDIR/../fcirgb-cpp/build/fcirgb"; do
    [ -x "$c" ] && { CPPOPT_BIN="$c"; break; }
  done
fi
CPPOPT_BIN="${CPPOPT_BIN:-}"

if [ -z "${CPP_BIN:-}" ] && [ -z "${CPP_CMD:-}" ]; then
  for c in "$(command -v fcirgb_cpp 2>/dev/null)" "$HOME/.local/bin/fcirgb_cpp" "$EXPDIR/fcirgb_cpp"; do
    [ -n "$c" ] && [ -x "$c" ] && { CPP_BIN="$c"; break; }
  done
fi
CPP_BIN="${CPP_BIN:-}"

TS="$(date +%Y%m%d_%H%M%S)"
OUTROOT="$HERE/results/$TS"; mkdir -p "$OUTROOT"
CSV="$OUTROOT/results.csv"; LOG="$OUTROOT/run.log"
echo "engine,scenario,slot,rep,wall_s,read_s,render_s,write_s,rss_mb,n_png,png_kb" > "$CSV"
exec > >(tee -a "$LOG") 2>&1

read -ra COMP_ARR <<< "$COMPS"
FIRST="${COMP_ARR[0]}"

# ---------- stage-time parser (read / render / write from an engine log) -------
STAGE_PY="$OUTROOT/stage_times.py"
cat > "$STAGE_PY" <<'PY'
import re, sys
# Strict: a stage keyword IMMEDIATELY followed by its time, e.g.
#   "read 0.18s (meta 0.08s, data 0.10s, ...)  render 0.13s  write 0.06s"   (fcirgb / C++)
#   "read: 0.31 s", "render=120ms", "write took 0.05 s"
# Sub-timings (meta/data) and file names (".png") are ignored, so nothing is counted twice.
UNIT = r'(ms|us|µs|seconds|secs|sec|s)(?![A-Za-z])'
STAGE = {"read": r'read(?:ing)?|load(?:ing)?',
         "render": r'render(?:ing)?|resampl(?:e|ing)',
         "write": r'writ(?:e|ing)|wrote|encod(?:e|ing)|sav(?:e|ing)'}
PAT = re.compile(r'\b(?:' + "|".join(f"(?P<{k}>{v})" for k, v in STAGE.items()) +
                 r')\b\s*(?:[:=]|took|in)?\s*(?P<v>\d+(?:\.\d+)?)\s*' + UNIT, re.I)
SCALE = {"ms": 1e-3, "us": 1e-6, "µs": 1e-6}
tot = {k: None for k in STAGE}
try:
    text = open(sys.argv[1], errors="replace").read()
except OSError:
    text = ""
for m in PAT.finditer(text):
    k = next(g for g in STAGE if m.group(g))
    v = float(m.group("v")) * SCALE.get(m.group(m.lastindex).lower(), 1.0)
    tot[k] = (tot[k] or 0.0) + v
print(" ".join("nan" if tot[k] is None else f"{tot[k]:.4f}" for k in ("read", "render", "write")))
PY

# ---------- which engines can run? --------------------------------------------
say "checking engines"
RUNNABLE=()
have(){ case " $ENGINES " in *" $1 "*) return 0;; *) return 1;; esac; }
for e in $ENGINES; do
  case "$e" in
    satpy-*)  python -c "import satpy, pyresample" 2>/dev/null && RUNNABLE+=("$e") || echo "  skip $e: satpy/pyresample not installed (pip install -r requirements-satpy.txt)";;
    numba-*)  (cd "$EXPDIR" && python -c "import numba, h5py, fcinumba, fcinumba_io" 2>/dev/null) && RUNNABLE+=("$e") || echo "  skip $e: numba/h5py or fcinumba.py/fcinumba_io.py missing";;
    fcirgb-*) [ -n "$FCIRGB_BIN" ] && RUNNABLE+=("$e") || echo "  skip $e: fcirgb binary not found (set FCIRGB_BIN)";;
    cppopt-*) { [ -n "$CPPOPT_BIN" ] && [ -x "$CPPOPT_BIN" ]; } && RUNNABLE+=("$e") || echo "  skip $e: optimized C++ binary not found (set CPPOPT_BIN=/path/to/fcirgb-cpp/build/fcirgb)";;
    cpp)      { [ -n "$CPP_BIN" ] || [ -n "${CPP_CMD:-}" ]; } && RUNNABLE+=("$e") || echo "  skip cpp: old fcirgb_cpp not found (set CPP_BIN=/path/to/fcirgb_cpp)";;
    *) echo "  unknown engine '$e'";;
  esac
done
[ ${#RUNNABLE[@]} -gt 0 ] || die "no engine can run"
echo "  will run: ${RUNNABLE[*]}"
[ -n "$FCIRGB_BIN" ] && echo "  rust  : $FCIRGB_BIN ($("$FCIRGB_BIN" --version 2>&1 | head -1))"
[ -n "$CPPOPT_BIN" ] && echo "  c++opt: $CPPOPT_BIN ($("$CPPOPT_BIN" --version 2>&1 | head -1))"
[ -n "$CPP_BIN" ] && echo "  c++old: $CPP_BIN"
if have satpy-kdtree && [ "$RES" != "8.8" ]; then
  echo "  !! satpy-kdtree ignores RES (always a 2048-px-wide grid ~8.8 km): at RES=$RES it is NOT comparable. Drop it:"
  echo "     ENGINES=\"satpy-nearest satpy-gradient numba-nearest numba-bilinear fcirgb-nearest fcirgb-bilinear cppopt-nearest cppopt-bilinear\""
fi
echo "  slots: ${#SLOT_LIST[@]}"; for d in "${SLOT_LIST[@]}"; do echo "         $(basename "$d" | cut -c1-120)"; done
echo "  comps: A=[$FIRST]  B=[$COMPS]   res=${RES} km   bbox=$BBOX   N=$N"
echo "  cpu  : $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs) ($(nproc) threads)   ram: $(free -g | awk '/Mem:/{print $2}') GB"

# ---------- one engine, one run ------------------------------------------------
build_cmd(){
  local e=$1 out=$2; shift 2
  local comps=("$@") cj; cj="$(IFS=,; echo "${comps[*]}")"
  local PY="python '$EXPORT' -c ${comps[*]} --no-download --data-dir '$SLOT' --fcirgb-res $RES --fcirgb-bbox='$BBOX'"
  case "$e" in
    satpy-kdtree)    echo "$PY --python-resampler kdtree --out-dir '$out' $PY_ARGS";;
    satpy-nearest)   echo "$PY --python-resampler satpy-nearest --out-dir '$out' $PY_ARGS";;
    satpy-gradient)  echo "$PY --python-resampler satpy-gradient --out-dir '$out' $PY_ARGS";;
    numba-nearest)   echo "$PY --use-numba --fcirgb-resample nearest --out-dir '$out' $PY_ARGS";;
    numba-bilinear)  echo "$PY --use-numba --fcirgb-resample bilinear --out-dir '$out' $PY_ARGS";;
    fcirgb-nearest)  echo "'$FCIRGB_BIN' render $cj '$SLOT' -o '$out' --bbox='$BBOX' --res $RES --resample nearest $COMPRESS_FLAG --overwrite $RUST_ARGS";;
    fcirgb-bilinear) echo "'$FCIRGB_BIN' render $cj '$SLOT' -o '$out' --bbox='$BBOX' --res $RES --resample bilinear $COMPRESS_FLAG --overwrite $RUST_ARGS";;
    cppopt-nearest)  echo "'$CPPOPT_BIN' render $cj '$SLOT' -o '$out' --bbox='$BBOX' --res $RES --resample nearest $COMPRESS_FLAG --overwrite $CPPOPT_ARGS";;
    cppopt-bilinear) echo "'$CPPOPT_BIN' render $cj '$SLOT' -o '$out' --bbox='$BBOX' --res $RES --resample bilinear $COMPRESS_FLAG --overwrite $CPPOPT_ARGS";;
    cpp)             if [ -z "${CPP_CMD:-}" ]; then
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

fmt(){ if [ "$1" = nan ]; then printf '%6s' '-'; else printf '%6.2f' "$1"; fi; }
declare -A HINTED=()

# run_one <engine> <scenario> <rep|warmup> <comps...>
run_one(){
  local e=$1 sc=$2 rep=$3; shift 3
  local out="$OUTROOT/png/$e/$sc"; rm -rf "$out"; mkdir -p "$out"
  local elog="$OUTROOT/engine_${e}_${sc}.log"
  local cmd; cmd="$(build_cmd "$e" "$out" "$@")"
  local tf; tf="$(mktemp)"
  ( cd "$EXPDIR" && /usr/bin/time -f "%e %M" -o "$tf" bash -c "$cmd" > "$elog" 2>&1 )
  local rc=$?
  local wall rss npng kb tr tn tw oth
  read -r wall rss < <(tail -1 "$tf"); rm -f "$tf"
  npng=$(find "$out" -name '*.png' | wc -l)
  kb=$(find "$out" -name '*.png' -printf '%s\n' | awk '{s+=$1} END{printf "%d", s/1024}')
  if [ $rc -ne 0 ] || [ "$npng" -lt "$#" ]; then
    echo "    !! $e/$sc/slot$SLOT_IDX/$rep FAILED (exit $rc, $npng PNG) — see $(basename "$elog")"
    tail -3 "$elog" | sed 's/^/       | /'
    return 1
  fi
  read -r tr tn tw < <(python "$STAGE_PY" "$elog")
  oth=$(awk -v w="$wall" -v a="$tr" -v b="$tn" -v c="$tw" \
        'BEGIN{ if (a=="nan"||b=="nan"||c=="nan") print "nan"; else printf "%.4f", w-a-b-c }')
  local tag="rep $rep"; [ "$rep" = warmup ] && tag="warm-up"
  printf '    %-16s %s %-7s total %6.2f s | read %s  render %s  write %s  other %s | %6.0f MB  %s PNG\n' \
    "$e" "$sc" "$tag" "$wall" "$(fmt "$tr")" "$(fmt "$tn")" "$(fmt "$tw")" "$(fmt "$oth")" \
    "$(awk "BEGIN{print $rss/1024}")" "$npng"
  if [ "$tr$tn$tw" = nannannan ] && [ -z "${HINTED[$e]:-}" ]; then
    HINTED[$e]=1
    echo "      (no read/render/write times in $(basename "$elog"); the tool must print lines like 'read 0.12 s' — pass a timing flag via RUST_ARGS / CPPOPT_ARGS / PY_ARGS)"
  fi
  [ "$rep" = warmup ] && return 0
  echo "$e,$sc,$SLOT_IDX,$rep,$wall,$tr,$tn,$tw,$(awk "BEGIN{printf \"%.0f\", $rss/1024}"),$npng,$kb" >> "$CSV"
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
import csv, sys, math, statistics as st
from collections import defaultdict
csv_path, md_path, slot, res, bbox, n, first, comps = sys.argv[1:9]
allrows = list(csv.DictReader(open(csv_path)))
rows = defaultdict(list)
for r in allrows:
    rows[(r["scenario"], r["engine"])].append(r)
order = ["satpy-kdtree","satpy-nearest","satpy-gradient","numba-nearest","numba-bilinear",
         "fcirgb-nearest","fcirgb-bilinear","cppopt-nearest","cppopt-bilinear","cpp"]
label = {"satpy-kdtree":"satpy + pyresample (kdtree)","satpy-nearest":"satpy (nearest)",
         "satpy-gradient":"satpy (gradient search)","numba-nearest":"numba (nearest)",
         "numba-bilinear":"numba (bilinear)","fcirgb-nearest":"fcirgb Rust (nearest)",
         "fcirgb-bilinear":"fcirgb Rust (bilinear)","cppopt-nearest":"C++ optimized (nearest)",
         "cppopt-bilinear":"C++ optimized (bilinear)","cpp":"C++ port (old)"}

def num(x):
    try:
        v = float(x); return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None
def other(r):
    w, a, b, c = num(r["wall_s"]), num(r["read_s"]), num(r["render_s"]), num(r["write_s"])
    return None if None in (a, b, c) else w - a - b - c
def med(vals):
    v = [x for x in vals if x is not None]
    return st.median(v) if v else None
def s(x): return "–" if x is None else f"{x:.2f} s"

out = [f"# Benchmark\n",
       f"- data: {slot} (MTG FCI L1C FDHSI full-disk, 10-min slots)",
       f"- output: {res} km pixels, bbox `{bbox}`; {n} timed run(s) per engine and slot, median reported",
       "- total = whole process (start-up + read + render + PNG write), measured by GNU time; "
       "read / render / write = what each engine reports in its own log; "
       "other = total − read − render − write (start-up, imports, overhead); memory = peak RSS\n"]
for sc, title in (("A", f"A. one composite ({first})"),
                  ("B", f"B. several composites ({comps.replace(' ', ', ')})")):
    present = [e for e in order if rows.get((sc, e))]
    if not present: continue
    base = med(num(r["wall_s"]) for r in rows[(sc, "satpy-kdtree")]) if rows.get((sc, "satpy-kdtree")) else None
    out += [f"## {title}\n",
            "| engine | runs | median total | read | render | write | other | min | max | peak memory | PNG size | speed-up vs satpy kdtree |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in present:
        rs = rows[(sc, e)]
        w = [num(r["wall_s"]) for r in rs]; m = st.median(w)
        sp = f"{base/m:.1f}×" if base else "–"
        out.append(f"| {label[e]} | {len(w)} | {m:.2f} s | {s(med(num(r['read_s']) for r in rs))} | "
                   f"{s(med(num(r['render_s']) for r in rs))} | {s(med(num(r['write_s']) for r in rs))} | "
                   f"{s(med(other(r) for r in rs))} | {min(w):.2f} s | {max(w):.2f} s | "
                   f"{med(num(r['rss_mb']) for r in rs)/1024:.2f} GB | {med(num(r['png_kb']) for r in rs)/1024:.1f} MB | {sp} |")
    out.append("")
if rows and any(k[1] == "satpy-kdtree" for k in rows) and abs(float(res) - 8.8) > 0.05:
    out.append("> Note: satpy (kdtree) always renders a fixed 2048-px-wide grid (~8.8 km), so at "
               f"{res} km it computes far fewer pixels than the other engines and is not comparable.\n")

out += ["## every run\n",
        "| scenario | slot | engine | rep | total | read | render | write | other | peak memory | PNGs |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
key = lambda r: (r["scenario"], int(r["slot"]), order.index(r["engine"]) if r["engine"] in order else 99, int(r["rep"]))
for r in sorted(allrows, key=key):
    out.append(f"| {r['scenario']} | {r['slot']} | {label.get(r['engine'], r['engine'])} | {r['rep']} | "
               f"{s(num(r['wall_s']))} | {s(num(r['read_s']))} | {s(num(r['render_s']))} | {s(num(r['write_s']))} | "
               f"{s(other(r))} | {float(r['rss_mb'])/1024:.2f} GB | {r['n_png']} |")
out.append("")
open(md_path, "w").write("\n".join(out))
print("\n".join(out))
PY
echo; echo "Saved: $OUTROOT/results.md  (+ results.csv, run.log, accuracy.txt, engine_*.log)"

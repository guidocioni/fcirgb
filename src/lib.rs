// fcirgb — MTG FCI L1C -> georeferenced Web-Mercator RGB PNGs.
//
// Layout:  src/lib.rs     everything (this file); the only public item is `cli_main`
//          src/main.rs    the `fcirgb` binary: calls `cli_main`
//          src/python.rs  PyO3 bindings, compiled only with `--features python` (see docs/PYTHON.md)
// Build:   cargo build --release            (needs libhdf5 installed; found via pkg-config / HDF5_DIR)
//          cargo build --release --features static   (builds HDF5 from source, no system lib needed)
//          maturin develop                  (the Python module; see docs/PYTHON.md)
// Run:     ./target/release/fcirgb render dust,natural_color /path/to/slot -o out
// Test:    cargo test --release && pytest
//
// Reader design:
//   * libhdf5 is effectively single-threaded, so every HDF5 call goes through one mutex
//     and is kept tiny: a serial metadata pass, then each HDF5 chunk is fetched still
//     compressed (H5Dread_chunk). Inflate (libdeflate), unshuffle and calibration run in
//     parallel on all cores (rayon), straight into the final grid.
//   * uint8/uint16 counts are calibrated through a lookup table (no per-pixel log/pow).
//   * chunks whose scan-angle footprint can't touch the output bbox are skipped.
//   * unsupported filters / layouts fall back to a chunk-aligned H5Dread in the stored type.
//   * each needed chunk's file offset/size is looked up once (H5Dget_chunk_info_by_coord, HDF5
//     >= 1.10.5), then the workers read the stored bytes with pread() — no libhdf5, no lock — so
//     reading, inflating and calibrating all run in parallel.
//   * PNG (--compress fast) is deflated in parallel strips that concatenate into one zlib stream.

use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, CString};
use std::fs;
use std::io::BufWriter;
use std::mem::MaybeUninit;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use hdf5_metno_sys as _; // link libhdf5

// Global allocator: blocks >= 8 MiB (the native grids and output images) are mapped directly,
// aligned to 2 MiB and marked MADV_HUGEPAGE, which turns ~250k page faults per slot into a few
// hundred. Everything smaller goes to the system allocator. Fresh anonymous mappings are
// zero-filled, so `vec![0u8; n]` (alloc_zeroed) stays lazy. Linux x86_64 / aarch64 only;
// elsewhere the system allocator is used unchanged. Needs THP = "madvise" or "always" in
// /sys/kernel/mm/transparent_hugepage/enabled to have any effect.
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod thp {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::os::raw::{c_int, c_void};

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: isize) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
    const PROT_RW: c_int = 0x1 | 0x2;
    const MAP_PRIVATE_ANON: c_int = 0x02 | 0x20;
    const MADV_HUGEPAGE: c_int = 14;
    const HUGE: usize = 2 << 20;
    const BIG: usize = 8 << 20;

    pub struct Thp;

    #[inline]
    fn is_big(l: &Layout) -> bool {
        l.size() >= BIG && l.align() <= 4096
    }
    /// Mapped length of a big block: the size rounded up to whole huge pages.
    #[inline]
    fn span(size: usize) -> usize {
        (size + HUGE - 1) & !(HUGE - 1)
    }

    unsafe fn map_big(size: usize) -> *mut u8 {
        let len = span(size);
        // Over-map by one huge page, then trim to a 2 MiB-aligned window of exactly `len` bytes
        // (older kernels don't align large anonymous mappings, which would lose the head/tail).
        let raw = mmap(std::ptr::null_mut(), len + HUGE, PROT_RW, MAP_PRIVATE_ANON, -1, 0);
        if raw as isize == -1 {
            return std::ptr::null_mut();
        }
        let start = raw as usize;
        let al = (start + HUGE - 1) & !(HUGE - 1);
        if al > start {
            munmap(raw, al - start);
        }
        munmap((al + len) as *mut c_void, (start + len + HUGE) - (al + len));
        madvise(al as *mut c_void, len, MADV_HUGEPAGE);
        al as *mut u8
    }

    unsafe impl GlobalAlloc for Thp {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            if is_big(&l) {
                map_big(l.size())
            } else {
                System.alloc(l)
            }
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            if is_big(&l) {
                map_big(l.size()) // fresh anonymous pages are already zero
            } else {
                System.alloc_zeroed(l)
            }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            if is_big(&l) {
                munmap(p as *mut c_void, span(l.size()));
            } else {
                System.dealloc(p, l)
            }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
            let nl = Layout::from_size_align_unchecked(new_size, l.align());
            if !is_big(&l) && !is_big(&nl) {
                return System.realloc(p, l, new_size);
            }
            if is_big(&l) && is_big(&nl) && span(l.size()) == span(new_size) {
                return p;
            }
            let np = self.alloc(nl);
            if !np.is_null() {
                std::ptr::copy_nonoverlapping(p, np, l.size().min(new_size));
                self.dealloc(p, l);
            }
            np
        }
    }
}
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[global_allocator]
static GLOBAL: thp::Thp = thp::Thp;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const PI: f64 = std::f64::consts::PI;
const AU_KM: f64 = 149597870.7;
const MERC_R: f64 = 6378137.0;
const MAX_MERC_LAT: f64 = 85.05112878;
const ALL_CHANNELS: [&str; 16] = [
    "vis_04", "vis_05", "vis_06", "vis_08", "vis_09", "nir_13", "nir_16", "nir_22", "ir_38", "wv_63",
    "wv_73", "ir_87", "ir_97", "ir_105", "ir_123", "ir_133",
];

type Res<T> = Result<T, String>;

/// Progress lines and notes on stderr; the Python module turns them off unless asked for.
static QUIET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg_attr(not(feature = "python"), allow(dead_code))]
fn set_quiet(q: bool) {
    QUIET.store(q, Ordering::Relaxed);
}
macro_rules! note {
    ($($t:tt)*) => {
        if !QUIET.load(Ordering::Relaxed) {
            eprintln!($($t)*);
        }
    };
}

// Python bindings (PyO3), built only with `--features python` (maturin turns it on).
#[cfg(feature = "python")]
mod python;

#[inline]
fn deg2rad(d: f64) -> f64 {
    d * (PI / 180.0)
}
#[inline]
fn rad2deg(r: f64) -> f64 {
    r * (180.0 / PI)
}
fn norm_name(s: &str) -> String {
    s.chars().map(|c| if c == '-' { '_' } else { c.to_ascii_lowercase() }).collect()
}
fn is_reflective(ch: &str) -> bool {
    ch.starts_with("vis") || ch.starts_with("nir")
}

// ---------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------
#[inline]
fn rad_to_bt(rad: f64, vc: f64, a: f64, b: f64, c1: f64, c2: f64) -> f64 {
    if !(rad > 0.0) || !rad.is_finite() {
        return f64::NAN;
    }
    let nom = c2 * vc;
    let denom = a * (1.0 + c1 * vc.powi(3) / rad).ln();
    if !denom.is_finite() || denom == 0.0 || a == 0.0 {
        return f64::NAN;
    }
    nom / denom - b / a
}
#[inline]
fn rad_to_refl(rad: f64, cesi: f64, sed: f64) -> f64 {
    if !rad.is_finite() || !cesi.is_finite() || cesi == 0.0 {
        return f64::NAN;
    }
    100.0 * rad * PI * sed * sed / cesi
}

// ---------------------------------------------------------------------------
// Geostationary projection (CGMS, sweep y)
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, Debug)]
struct Geos {
    h: f64,
    a: f64,
    b: f64,
    lon0: f64,
}
#[derive(Clone, Copy)]
struct RowTrig {
    a_cos: f64,
    b_sin: f64,
    cphi: f64,
    sphi: f64,
}
#[derive(Clone, Copy)]
struct ColTrig {
    s: f64,
    c: f64,
}
impl Geos {
    const MTG_A: f64 = 6378137.0;
    const MTG_RF: f64 = 298.257223563;
    const MTG_H: f64 = 35786400.0;
    fn from_rf(h: f64, a: f64, rf: f64, lon0: f64) -> Self {
        let b = if rf != 0.0 { a * (1.0 - 1.0 / rf) } else { a };
        Geos { h, a, b, lon0 }
    }
    fn mtg() -> Self {
        Self::from_rf(Self::MTG_H, Self::MTG_A, Self::MTG_RF, 0.0)
    }
    fn e2(&self) -> f64 {
        1.0 - (self.b * self.b) / (self.a * self.a)
    }
    fn row_trig(&self, lat_deg: f64) -> RowTrig {
        let phi = deg2rad(lat_deg);
        let phic = (((self.b * self.b) / (self.a * self.a)) * phi.tan()).atan();
        let (sphi, cphi) = (phic.sin(), phic.cos());
        let rl = self.b / (1e-18f64).max(1.0 - self.e2() * cphi * cphi).sqrt();
        RowTrig { a_cos: rl * cphi, b_sin: rl * sphi, cphi, sphi }
    }
    fn col_trig(&self, lon_deg: f64) -> ColTrig {
        let d = deg2rad(lon_deg - self.lon0);
        ColTrig { s: d.sin(), c: d.cos() }
    }
    #[inline]
    fn scan_from(&self, r: &RowTrig, c: &ColTrig) -> Option<(f64, f64)> {
        let hs = self.h + self.a;
        let r1 = hs - r.a_cos * c.c;
        let r2 = -r.a_cos * c.s;
        let r3 = -r.b_sin;
        let dot = r1 * r.cphi * c.c + r2 * r.cphi * c.s + r3 * r.sphi;
        if dot <= 0.0 {
            return None;
        }
        let rn = (r1 * r1 + r2 * r2 + r3 * r3).sqrt();
        Some(((-r2).atan2(r1), (-r3 / rn).clamp(-1.0, 1.0).asin()))
    }
    fn lonlat_to_scan(&self, lon: f64, lat: f64) -> Option<(f64, f64)> {
        self.scan_from(&self.row_trig(lat), &self.col_trig(lon))
    }
    fn scan_to_lonlat(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let hs = self.h + self.a;
        let (sx, cx, sy, cy) = (x.sin(), x.cos(), y.sin(), y.cos());
        let ab = (self.a * self.a) / (self.b * self.b);
        let k = cy * cy + ab * sy * sy;
        let t = hs * cx * cy;
        let disc = t * t - k * (hs * hs - self.a * self.a);
        if disc < 0.0 {
            return None;
        }
        let sn = (t - disc.sqrt()) / k;
        let s1 = hs - sn * cx * cy;
        let s2 = sn * sx * cy;
        let s3 = sn * sy;
        let lat = (ab * s3 / (s1 * s1 + s2 * s2).sqrt()).atan();
        Some((self.lon0 + rad2deg(s2.atan2(s1)), rad2deg(lat)))
    }
}

// ---------------------------------------------------------------------------
// Web-Mercator output grid
// ---------------------------------------------------------------------------
fn lon_to_x(lon: f64) -> f64 {
    MERC_R * deg2rad(lon)
}
fn lat_to_y(lat: f64) -> f64 {
    MERC_R * (PI / 4.0 + deg2rad(lat) / 2.0).tan().ln()
}
fn x_to_lon(x: f64) -> f64 {
    rad2deg(x / MERC_R)
}
fn y_to_lat(y: f64) -> f64 {
    rad2deg(2.0 * (y / MERC_R).exp().atan() - PI / 2.0)
}

/// Output projection.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Proj {
    /// Web-Mercator, EPSG:3857 (metres).
    Merc,
    /// Plate carrée / WGS84 lat-lon, EPSG:4326 (degrees).
    LatLon,
    /// Native geostationary view of the satellite (scan angles; CRS in metres = angle * h).
    Geos,
}

/// Kilometres per degree of longitude at the equator (WGS84 / Web-Mercator sphere).
const KM_PER_DEG: f64 = MERC_R * PI / 180.0 / 1000.0;

/// Regular output grid. Units of x_min / y_max / res_*: metres (Merc), degrees (LatLon),
/// scan-angle radians, east and north positive (Geos).
#[derive(Clone, Copy)]
struct OutGrid {
    proj: Proj,
    x_min: f64,
    y_max: f64,
    res_x: f64,
    res_y: f64,
    width: usize,
    height: usize,
    geos: Geos,
}
impl OutGrid {
    fn check_bbox(b: &[f64; 4], max_lat: f64) -> Res<()> {
        let (w, s, e, n) = (b[0], b[1], b[2], b[3]);
        if !(w < e && s < n) {
            return Err("bbox must satisfy west < east and south < north".into());
        }
        if s < -max_lat || n > max_lat {
            return Err(format!("bbox latitudes must be within ±{max_lat}"));
        }
        Ok(())
    }
    fn check_res(res: f64) -> Res<()> {
        if res.is_finite() && res > 0.0 { Ok(()) } else { Err("resolution must be > 0".into()) }
    }
    /// Web-Mercator grid, `res` in metres.
    fn create(b: [f64; 4], res: f64) -> Res<Self> {
        Self::check_bbox(&b, MAX_MERC_LAT)?;
        Self::check_res(res)?;
        let x_min = lon_to_x(b[0]);
        let y_max = lat_to_y(b[3]);
        let width = (((lon_to_x(b[2]) - x_min) / res).round() as i64).max(1) as usize;
        let height = (((y_max - lat_to_y(b[1])) / res).round() as i64).max(1) as usize;
        Ok(OutGrid { proj: Proj::Merc, x_min, y_max, res_x: res, res_y: res, width, height, geos: Geos::mtg() })
    }
    /// Lat-lon grid, `res` in degrees.
    fn latlon(b: [f64; 4], res: f64) -> Res<Self> {
        Self::check_bbox(&b, 90.0)?;
        Self::check_res(res)?;
        let width = (((b[2] - b[0]) / res).round() as i64).max(1) as usize;
        let height = (((b[3] - b[1]) / res).round() as i64).max(1) as usize;
        Ok(OutGrid { proj: Proj::LatLon, x_min: b[0], y_max: b[3], res_x: res, res_y: res, width, height, geos: Geos::mtg() })
    }
    /// Geostationary grid. `win` = scan-angle rectangle (xmin, xmax, ymin, ymax) to cover, or None
    /// for everything the satellite delivered. `res` in radians, or None for the native pixel grid
    /// of the finest loaded channel (output pixels are then exactly the source pixels).
    fn geostationary(p: &Geos, win: Option<[f64; 4]>, res: Option<f64>, grids: &HashMap<&'static str, Grid>) -> Res<Self> {
        let g = grids
            .values()
            .min_by(|a, b| a.dx.abs().total_cmp(&b.dx.abs()))
            .ok_or("no channel loaded")?;
        let [lo_x, hi_x, lo_y, hi_y] = win.unwrap_or([f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY]);
        // Centres of the source pixels that overlap the window, per axis.
        let centres = |c0: f64, d: f64, n: usize, lo: f64, hi: f64| -> Option<(f64, f64, usize)> {
            let half = d.abs() / 2.0;
            let v: Vec<f64> = (0..n).map(|k| c0 + k as f64 * d).filter(|&c| c + half > lo && c - half < hi).collect();
            let (mn, mx) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &c| (a.min(c), b.max(c)));
            (!v.is_empty()).then_some((mn, mx, v.len()))
        };
        let off_disk = || "the requested area is not seen by the satellite".to_string();
        let (cx0, cx1, nx) = centres(g.x0, g.dx, g.ncols, lo_x, hi_x).ok_or_else(off_disk)?;
        let (cy0, cy1, ny) = centres(g.y0, g.dy, g.nrows, lo_y, hi_y).ok_or_else(off_disk)?;
        let (rx, ry) = (g.dx.abs(), g.dy.abs());
        let mut og = OutGrid { proj: Proj::Geos, x_min: cx0 - rx / 2.0, y_max: cy1 + ry / 2.0, res_x: rx, res_y: ry, width: nx, height: ny, geos: *p };
        if let Some(r) = res {
            Self::check_res(r)?;
            let (x1, y0) = (cx1 + rx / 2.0, cy0 - ry / 2.0);
            og.res_x = r;
            og.res_y = r;
            // Round up so the whole requested area is covered.
            og.width = (((x1 - og.x_min) / r - 1e-9).ceil() as usize).max(1);
            og.height = (((og.y_max - y0) / r - 1e-9).ceil() as usize).max(1);
        }
        Ok(og)
    }
    #[inline]
    fn x_of_col(&self, i: usize) -> f64 {
        self.x_min + (i as f64 + 0.5) * self.res_x
    }
    #[inline]
    fn y_of_row(&self, j: usize) -> f64 {
        self.y_max - (j as f64 + 0.5) * self.res_y
    }
    /// Longitude of a column centre (Merc / LatLon only).
    fn lon_of_col(&self, i: usize) -> f64 {
        match self.proj {
            Proj::Merc => x_to_lon(self.x_of_col(i)),
            _ => self.x_of_col(i),
        }
    }
    /// Latitude of a row centre (Merc / LatLon only).
    fn lat_of_row(&self, j: usize) -> f64 {
        match self.proj {
            Proj::Merc => y_to_lat(self.y_of_row(j)),
            _ => self.y_of_row(j),
        }
    }
    /// Outer edges in lon/lat degrees (W, S, E, N); Merc / LatLon only.
    fn bounds(&self) -> [f64; 4] {
        let [x0, y0, x1, y1] = self.extent_native();
        match self.proj {
            Proj::Merc => [x_to_lon(x0), y_to_lat(y0), x_to_lon(x1), y_to_lat(y1)],
            _ => [x0, y0, x1, y1],
        }
    }
    fn extent_native(&self) -> [f64; 4] {
        [
            self.x_min,
            self.y_max - self.height as f64 * self.res_y,
            self.x_min + self.width as f64 * self.res_x,
            self.y_max,
        ]
    }
    /// Factor from grid units to CRS units (geos: radians -> metres).
    fn crs_scale(&self) -> f64 {
        if self.proj == Proj::Geos { self.geos.h } else { 1.0 }
    }
    /// Outer edges in CRS units: xmin, ymin, xmax, ymax.
    fn extent(&self) -> [f64; 4] {
        self.extent_native().map(|v| v * self.crs_scale())
    }
    /// GDAL-style geotransform in CRS units.
    fn geotransform(&self) -> [f64; 6] {
        let k = self.crs_scale();
        [self.x_min * k, self.res_x * k, 0.0, self.y_max * k, 0.0, -self.res_y * k]
    }
    /// "EPSG:3857", "EPSG:4326", or a PROJ string for the geostationary view.
    fn crs(&self) -> String {
        match self.proj {
            Proj::Merc => "EPSG:3857".into(),
            Proj::LatLon => "EPSG:4326".into(),
            Proj::Geos => {
                let g = &self.geos;
                format!("+proj=geos +h={} +a={} +b={} +lon_0={} +sweep=y +units=m +no_defs", g.h, g.a, g.b, g.lon0)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Native scan-angle grid & samplers
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, PartialEq)]
enum Resample {
    Nearest,
    Bilinear,
}

struct Grid {
    ncols: usize,
    nrows: usize,
    x0: f64,
    dx: f64,
    y0: f64,
    dy: f64,
    data: Vec<f32>,
}
/// round() (half away from zero), exactly, but inlined.
#[inline(always)]
fn round_ha(x: f64) -> f64 {
    let t = x.trunc();
    if (x - t).abs() >= 0.5 { t + 1f64.copysign(x) } else { t }
}

impl Grid {
    /// Index of the nearest source pixel, -1 outside the grid.
    #[inline(always)]
    fn nearest_index(&self, x: f64, y: f64) -> i64 {
        let c = round_ha((x - self.x0) / self.dx);
        let r = round_ha((y - self.y0) / self.dy);
        if c < 0.0 || r < 0.0 || c >= self.ncols as f64 || r >= self.nrows as f64 {
            return -1;
        }
        (r as usize * self.ncols + c as usize) as i64
    }
    /// The 4 bilinear neighbours (-1 = outside) and weights; all -1 when more than half a pixel out.
    #[inline(always)]
    fn bilinear_taps(&self, x: f64, y: f64, ix: &mut [i64], wt: &mut [f64]) {
        let fc = (x - self.x0) / self.dx;
        let fr = (y - self.y0) / self.dy;
        if fc < -0.5 || fr < -0.5 || fc > self.ncols as f64 - 0.5 || fr > self.nrows as f64 - 0.5 {
            ix[..4].fill(-1);
            return;
        }
        let (c0, r0) = (fc.floor(), fr.floor());
        let (tx, ty) = (fc - c0, fr - r0);
        let wr = [1.0 - ty, ty];
        let wc = [1.0 - tx, tx];
        for ir in 0..2 {
            for ic in 0..2 {
                let c = c0 + ic as f64;
                let r = r0 + ir as f64;
                let k = 2 * ir + ic;
                ix[k] = if c < 0.0 || r < 0.0 || c >= self.ncols as f64 || r >= self.nrows as f64 { -1 } else { (r as usize * self.ncols + c as usize) as i64 };
                wt[k] = wr[ir] * wc[ic];
            }
        }
    }
    #[inline(always)]
    fn bilinear_from_taps(data: &[f32], ix: &[i64], wt: &[f64]) -> f32 {
        let (mut acc, mut wsum) = (0.0f64, 0.0f64);
        for k in 0..4 {
            if ix[k] < 0 {
                continue;
            }
            let v = data[ix[k] as usize];
            let w = wt[k];
            if v.is_finite() && w > 0.0 {
                acc += v as f64 * w;
                wsum += w;
            }
        }
        if wsum > 0.0 { (acc / wsum) as f32 } else { f32::NAN }
    }
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    fn nearest(&self, x: f64, y: f64) -> f32 {
        let c = ((x - self.x0) / self.dx).round();
        let r = ((y - self.y0) / self.dy).round();
        if c < 0.0 || r < 0.0 || c >= self.ncols as f64 || r >= self.nrows as f64 {
            return f32::NAN;
        }
        self.data[r as usize * self.ncols + c as usize]
    }
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    fn bilinear(&self, x: f64, y: f64) -> f32 {
        let fc = (x - self.x0) / self.dx;
        let fr = (y - self.y0) / self.dy;
        if fc < -0.5 || fr < -0.5 || fc > self.ncols as f64 - 0.5 || fr > self.nrows as f64 - 0.5 {
            return f32::NAN;
        }
        let (c0, r0) = (fc.floor(), fr.floor());
        let (tx, ty) = (fc - c0, fr - r0);
        let wr = [1.0 - ty, ty];
        let wc = [1.0 - tx, tx];
        let (mut acc, mut wsum) = (0.0f64, 0.0f64);
        for ir in 0..2 {
            for ic in 0..2 {
                let c = c0 + ic as f64;
                let r = r0 + ir as f64;
                if c < 0.0 || r < 0.0 || c >= self.ncols as f64 || r >= self.nrows as f64 {
                    continue;
                }
                let v = self.data[r as usize * self.ncols + c as usize];
                let w = wr[ir] * wc[ic];
                if v.is_finite() && w > 0.0 {
                    acc += v as f64 * w;
                    wsum += w;
                }
            }
        }
        if wsum > 0.0 {
            (acc / wsum) as f32
        } else {
            f32::NAN
        }
    }
    #[allow(dead_code)]
    #[inline]
    fn sample(&self, m: Resample, x: f64, y: f64) -> f32 {
        if m == Resample::Nearest {
            self.nearest(x, y)
        } else {
            self.bilinear(x, y)
        }
    }
}

// ---------------------------------------------------------------------------
// Recipes
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, PartialEq)]
enum Func {
    SnowBlue,
    TcRed,
    TcGreen,
    TcBlue,
}
#[derive(Clone, Copy)]
enum Expr {
    Ch(&'static str),
    Diff(&'static str, &'static str),
    Func(Func, &'static str),
}
#[derive(Clone, Copy)]
struct Comp {
    e: Expr,
    min: f32,
    max: f32,
    gamma: f32,
}
struct Recipe {
    name: &'static str,
    desc: &'static str,
    comps: [Comp; 3],
    daytime: bool,
}
impl Recipe {
    fn channels(&self) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        let mut add = |c: &'static str| {
            if !out.contains(&c) {
                out.push(c)
            }
        };
        for c in &self.comps {
            match c.e {
                Expr::Ch(a) => add(a),
                Expr::Diff(a, b) => {
                    add(a);
                    add(b)
                }
                Expr::Func(f, a) => {
                    add(a);
                    if f == Func::TcGreen {
                        add("vis_05");
                        add("vis_08");
                    }
                }
            }
        }
        out
    }
}

const fn c(e: Expr, min: f32, max: f32, gamma: f32) -> Comp {
    Comp { e, min, max, gamma }
}
use Expr::{Ch, Diff};
const RECIPES: &[Recipe] = &[
    Recipe { name: "dust", desc: "Dust RGB: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5", daytime: false,
        comps: [c(Diff("ir_123", "ir_105"), -7.1, 2.4, 1.0), c(Diff("ir_105", "ir_87"), 0.2, 12.7, 2.5), c(Ch("ir_105"), 260.9, 289.0, 1.0)] },
    Recipe { name: "ash", desc: "Ash RGB: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5", daytime: false,
        comps: [c(Diff("ir_123", "ir_105"), -7.1, 2.4, 1.0), c(Diff("ir_105", "ir_87"), -3.2, 4.4, 1.0), c(Ch("ir_105"), 242.8, 303.1, 1.0)] },
    Recipe { name: "fog", desc: "Fog RGB: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5", daytime: false,
        comps: [c(Diff("ir_123", "ir_105"), -4.0, 2.0, 1.0), c(Diff("ir_105", "ir_87"), 0.0, 6.0, 1.0), c(Ch("ir_105"), 243.0, 283.0, 1.0)] },
    Recipe { name: "night_microphysics", desc: "Night microphysics (Xenia definition): R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5", daytime: false,
        comps: [c(Diff("ir_123", "ir_105"), -4.0, 2.0, 1.0), c(Diff("ir_105", "ir_87"), -4.0, 6.0, 1.0), c(Ch("ir_105"), 243.0, 293.0, 1.0)] },
    Recipe { name: "24h_microphysics", desc: "24h microphysics: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5", daytime: false,
        comps: [c(Diff("ir_123", "ir_105"), -7.1, 2.4, 1.0), c(Diff("ir_105", "ir_87"), 0.2, 5.2, 1.2), c(Ch("ir_105"), 247.8, 303.1, 1.0)] },
    Recipe { name: "airmass", desc: "Airmass RGB: R=WV6.3-WV7.3, G=IR9.7-IR10.5, B=WV6.3 (inverted)", daytime: false,
        comps: [c(Diff("wv_63", "wv_73"), -23.8, 1.4, 1.0), c(Diff("ir_97", "ir_105"), -39.7, 4.1, 1.0), c(Ch("wv_63"), 244.5, 209.4, 1.0)] },
    Recipe { name: "overshooting_tops", desc: "Overshooting tops: R=WV6.3-IR10.5, G=IR9.7-IR10.5, B=WV6.3 (inverted)", daytime: false,
        comps: [c(Diff("wv_63", "ir_105"), -23.8, 6.4, 1.0), c(Diff("ir_97", "ir_105"), -29.9, 23.6, 1.0), c(Ch("wv_63"), 244.5, 191.4, 1.0)] },
    Recipe { name: "natural_color", desc: "Natural colour: R=NIR1.6, G=VIS0.8, B=VIS0.6 (daytime only)", daytime: true,
        comps: [c(Ch("nir_16"), 0.0, 100.0, 1.0), c(Ch("vis_08"), 0.0, 100.0, 1.0), c(Ch("vis_06"), 0.0, 100.0, 1.0)] },
    Recipe { name: "cloud_phase", desc: "Cloud phase: R=NIR1.6, G=NIR2.2, B=VIS0.6 (daytime only)", daytime: true,
        comps: [c(Ch("nir_16"), 0.0, 50.0, 1.0), c(Ch("nir_22"), 0.0, 50.0, 1.0), c(Ch("vis_06"), 0.0, 100.0, 1.0)] },
    Recipe { name: "day_microphysics", desc: "Day microphysics: R=VIS0.8, G=NIR1.6, B=IR10.5 (daytime only)", daytime: true,
        comps: [c(Ch("vis_08"), 0.0, 100.0, 1.0), c(Ch("nir_16"), 0.0, 60.0, 2.5), c(Ch("ir_105"), 203.0, 323.0, 1.0)] },
    Recipe { name: "cloud_type", desc: "Cloud type: R=NIR1.3, G=VIS0.6, B=NIR1.6 (daytime only)", daytime: true,
        comps: [c(Ch("nir_13"), 0.0, 10.0, 1.5), c(Ch("vis_06"), 0.0, 80.0, 0.75), c(Ch("nir_16"), 0.0, 80.0, 1.0)] },
    Recipe { name: "fire_temperature", desc: "Fire temperature: R=IR3.8, G=NIR2.2, B=NIR1.6 (daytime only)", daytime: true,
        comps: [c(Ch("ir_38"), 273.0, 333.0, 0.4), c(Ch("nir_22"), 0.0, 100.0, 1.0), c(Ch("nir_16"), 0.0, 75.0, 1.0)] },
    Recipe { name: "snow", desc: "Snow RGB: R=VIS0.8, G=NIR1.6, B=IR3.8 proxy (daytime only)", daytime: true,
        comps: [c(Ch("vis_08"), 0.0, 100.0, 1.7), c(Ch("nir_16"), 0.0, 70.0, 1.7), c(Expr::Func(Func::SnowBlue, "ir_38"), 0.0, 30.0, 1.7)] },
    Recipe { name: "hrv_clouds", desc: "HRV clouds (satpy): R=G=VIS0.6, B=IR10.5 inverted (daytime only; use --sunz --sun-ref nominal --sun-offset 0 for satpy's sunz_corrected)", daytime: true,
        comps: [c(Ch("vis_06"), 0.0, 100.0, 1.0), c(Ch("vis_06"), 0.0, 100.0, 1.0), c(Ch("ir_105"), 323.0, 203.0, 1.0)] },
    Recipe { name: "true_color", desc: "True colour: R=VIS0.6, G=VIS0.5+15% VIS0.8, B=VIS0.4 (daytime only)", daytime: true,
        comps: [c(Expr::Func(Func::TcRed, "vis_06"), 0.0, 1.0, 1.0), c(Expr::Func(Func::TcGreen, "vis_05"), 0.0, 1.0, 1.0), c(Expr::Func(Func::TcBlue, "vis_04"), 0.0, 1.0, 1.0)] },
];

fn find_recipe(name: &str) -> Option<&'static Recipe> {
    let n = norm_name(name);
    RECIPES.iter().find(|r| r.name == n)
}

// ---------------------------------------------------------------------------
// Special composites: not stretched channels, but a per-pixel formula of several channels and the sun
// (the layers of the better_forecast app that satpy's composites and our own formulas made)
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, PartialEq)]
enum Special {
    DayNight,
    IrSandwich,
    GeoColor,
}
struct SpecialDef {
    name: &'static str,
    desc: &'static str,
    special: Special,
    /// The channels in the order eval reads them.
    channels: &'static [&'static str],
}
const SPECIALS: &[SpecialDef] = &[
    SpecialDef {
        name: "day_night",
        desc: "Day/night: VIS0.6 sun-corrected with cold cloud in blue by day, IR10.5 navy-to-white with low cloud (IR10.5-IR3.8) by night; blended by solar zenith 80-95 (needs the sun)",
        special: Special::DayNight,
        channels: &["vis_06", "ir_105", "ir_38"],
    },
    SpecialDef {
        name: "ir_sandwich",
        desc: "IR sandwich as satpy's ir_sandwich_with_night_colorized_ir_clouds: coloured IR10.5 times sun-corrected VIS0.6 by day, the coloured IR alone by night; blended by solar zenith 78-88 (needs the sun)",
        special: Special::IrSandwich,
        channels: &["vis_06", "ir_105"],
    },
    SpecialDef {
        name: "geo_color",
        desc: "GeoColor: true colour with NDVI hybrid green by day, high and low clouds over black by night; blended by solar zenith 78-88 (needs --sunz-reduce, --rayleigh and a land mask: Python only)",
        special: Special::GeoColor,
        channels: &["vis_04", "vis_05", "vis_06", "vis_08", "ir_105", "ir_38"],
    },
];
fn find_special(name: &str) -> Option<&'static SpecialDef> {
    let n = norm_name(name);
    SPECIALS.iter().find(|s| s.name == n)
}

/// satpy's `colorized_ir_clouds` (spectral 193-253 K, greys 253-303 K): linear table of 3201 RGB triples (f32, little endian,
/// 0..1) for 170.00 .. 330.00 K in 0.05 K steps, sampled from satpy's own enhancement (research/experiments/make_ir_palette.py).
const IR_PALETTE: &[u8] = include_bytes!("ir_palette.bin");
const IR_PALETTE_BT0: f32 = 170.0;
const IR_PALETTE_STEP: f32 = 0.05;
fn ir_palette(bt: f32) -> [f32; 3] {
    static TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| IR_PALETTE.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect());
    let n = t.len() / 3;
    let x = ((bt - IR_PALETTE_BT0) / IR_PALETTE_STEP).clamp(0.0, (n - 1) as f32);
    let (i0, f) = (x as usize, x - (x as usize) as f32);
    let i1 = (i0 + 1).min(n - 1);
    [0, 1, 2].map(|c| t[3 * i0 + c] * (1.0 - f) + t[3 * i1 + c] * f)
}

#[inline(always)]
fn unit_to_u8(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// day_night of the app (ingest/satellite.py day_night): by day the visible (sun-corrected, capped, gamma 0.75) with the cold cloud
/// in the blue band, by night the 10.5 um from navy to white with low cloud (10.5 - 3.8 um) in light blue; day weight linear in the
/// zenith angle from 95 (night) to 80 degrees (day). None where a channel is missing.
#[inline]
fn eval_day_night(vis: f32, bt105: f32, bt38: f32, cos_z: f64) -> Option<[u8; 3]> {
    const LOW_CLOUD: [f32; 3] = [0.66, 0.80, 1.0];
    const NIGHT_LO: [f32; 3] = [0.10, 0.14, 0.30];
    const NIGHT_HI: [f32; 3] = [0.92, 0.94, 1.0];
    if !(vis.is_finite() && bt105.is_finite() && bt38.is_finite() && cos_z.is_finite()) {
        return None;
    }
    let sza = cos_z.clamp(-1.0, 1.0).acos().to_degrees() as f32;
    let cos = (cos_z as f32).max(0.12); // cos(min(sza, 84 degrees)), floored at 0.12 (cos 84 = 0.1045 is below it)
    let v = (vis / 100.0 / cos).clamp(0.0, 1.0).powf(0.75);
    let cold = ((323.0 - bt105) / (323.0 - 203.0)).clamp(0.0, 1.0);
    let t = ((290.0 - bt105) / (290.0 - 215.0)).clamp(0.0, 1.0);
    // water cloud: emissivity at 3.8 um < 1 makes 10.5 - 3.8 > 0 at night; only warm tops
    let w = ((bt105 - bt38 - 0.8) / 2.5).clamp(0.0, 1.0) * ((bt105 - 250.0) / 8.0).clamp(0.0, 1.0);
    let wd = ((95.0 - sza) / 15.0).clamp(0.0, 1.0);
    let day = [v, 0.93 * v, (0.25 * v + 0.85 * cold).clamp(0.0, 1.0)];
    let mut out = [0u8; 3];
    for c in 0..3 {
        let night = (NIGHT_LO[c] * (1.0 - t) + NIGHT_HI[c] * t) * (1.0 - w) + LOW_CLOUD[c] * w;
        out[c] = unit_to_u8(day[c] * wd + night * (1.0 - wd));
    }
    Some(out)
}

/// satpy's ir_sandwich_with_night_colorized_ir_clouds: the colorized 10.5 um times the sun-corrected (not reduced) VIS0.6 / 100
/// (capped at 1) by day, the colorized 10.5 um alone by night, day weight linear in cos(zenith) from 88 to 78 degrees. A missing
/// visible leaves the night part only (as satpy's DayNightCompositor does); a missing 10.5 um leaves nothing.
#[inline]
fn eval_ir_sandwich(vis: f32, bt105: f32, cos_z: f64) -> Option<[u8; 3]> {
    if !(bt105.is_finite() && cos_z.is_finite()) {
        return None;
    }
    let rgb = ir_palette(bt105);
    let lum = if vis.is_finite() { Some((vis * sunz_factor(cos_z) / 100.0).min(1.0)) } else { None };
    let (lo, hi) = (deg2rad(78.0).cos(), deg2rad(88.0).cos());
    let w = (((cos_z - hi) / (lo - hi)).clamp(0.0, 1.0)) as f32;
    let mut out = [0u8; 3];
    for c in 0..3 {
        let day = lum.map_or(0.0, |l| (rgb[c] * l).clamp(0.0, 1.0));
        out[c] = unit_to_u8(day * w + rgb[c] * (1.0 - w));
    }
    Some(out)
}

/// The low clouds of GeoColor's night (light blue).
const GC_LOW_CLOUD: [f32; 3] = [140.25 / 255.0, 191.25 / 255.0, 249.9 / 255.0];

/// satpy's cira_stretch of a reflectance in percent: logarithmic, 0.0223 -> 0, clipped to 0..1; NaN stays NaN.
#[inline]
fn cira_stretch(v: f32) -> f32 {
    if v.is_nan() {
        return v;
    }
    let log_root = 0.0223f64.log10();
    let x = (v * 0.01).max(f64::EPSILON as f32).log10();
    let x = (x as f64 - log_root) as f32;
    (x / ((1.0 - log_root) * 0.75) as f32).clamp(0.0, 1.0)
}

/// One GeoColor pixel of the app (ingest/satellite_fcirgb.py). `v04`..`v08` are reflectances in percent with the sun, Rayleigh and
/// reduction corrections applied; `mean06` is the mean of vis_06 over the pixel's 2 x 2 block (sharpening of the 1 km bands).
/// By day satpy's `true_color`, by night the high clouds (grey, from 10.5 um and the latitude) over the low ones (10.5 - 3.8 um) over
/// black; blended linearly in cos(zenith) from 88 to 78 degrees. A pixel without data is black.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_geo_color(v04: f32, v05: f32, v06: f32, v08: f32, mean06: f32, bt: f32, bt38: f32, lat: f64, cos_z: f64, land: bool) -> [u8; 3] {
    // day
    let n = ((v08 - v06) / (v08 + v06)).clamp(0.0, 1.0);
    let cube = n * n * n;
    let rest = 1.0 - n;
    let ndvi = cube / (cube + rest * rest * rest);
    let nir = 0.15 + ndvi * (0.05 - 0.15);
    let green = (1.0 - nir) * v05 + nir * v08;
    let ratio = v06 / mean06;
    let ratio = if ratio.is_finite() && ratio >= 0.0 { ratio.min(1.5) } else { 1.0 };
    let day = [cira_stretch(v06), cira_stretch(green * ratio), cira_stretch(v04 * ratio)];
    // night
    let lowest = (210.0 + (lat.abs() as f32 - 30.0) * (20.0 / 30.0)).clamp(210.0, 230.0);
    let zero = |x: f32| if x.is_nan() { 0.0 } else { x };
    let high = zero(((300.0 - bt) / (300.0 - lowest)).clamp(0.0, 1.0));
    let grey = zero(((bt - 310.0) / (190.0 - 310.0)).clamp(0.0, 1.0));
    let start: f32 = if land { 1.5 } else { 0.0 };
    let low = if bt >= 230.0 { zero(((bt - bt38 - start) / (4.0 - start)).clamp(0.0, 1.0)) } else { 0.0 };
    // blend
    let (lo, hi) = (deg2rad(78.0).cos(), deg2rad(88.0).cos());
    let w = ((cos_z - hi) / (lo - hi)).clamp(0.0, 1.0);
    let mut out = [0u8; 3];
    for c in 0..3 {
        let night = grey * high + (GC_LOW_CLOUD[c] * low) * (1.0 - high);
        let night = (night as f64 * (1.0 - w)) as f32;
        let d = (zero(day[c]) as f64 * w) as f32;
        out[c] = unit_to_u8(d + night);
    }
    out
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-8.0f32 * (x - 0.5)).exp())
}
#[inline]
fn tc_gamma(refl: f32) -> f32 {
    (refl / 110.0f32).clamp(0.0, 1.0).powf(1.0f32 / 2.3f32)
}
#[inline]
fn eval_func(f: Func, v0: f32, v1: f32) -> f32 {
    match f {
        Func::SnowBlue => ((v0 - 270.0) * 0.5).clamp(0.0, 30.0),
        Func::TcRed | Func::TcBlue => sigmoid(tc_gamma(v0)),
        Func::TcGreen => {
            let g = 0.85f32 * (v0 / 110.0f32).clamp(0.0, 1.0) + 0.15f32 * (v1 / 110.0f32).clamp(0.0, 1.0);
            sigmoid(g.powf(1.0f32 / 2.3f32))
        }
    }
}
#[inline]
fn stretch_u8(v: f32, min: f32, max: f32, inv_gamma: f32) -> u8 {
    let mut t = ((v - min) / (max - min)).clamp(0.0, 1.0);
    if inv_gamma != 1.0 {
        t = t.powf(inv_gamma);
    }
    (t * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

// ---------------------------------------------------------------------------
// Input discovery & slot grouping
// ---------------------------------------------------------------------------
struct Slot {
    key: String,
    /// Earliest sensing start of the files that are there ("YYYYMMDDhhmmss"): for a partial slot (some chunks only) later than the cycle's start.
    start: Option<String>,
    /// Start of the 10-minute repeat cycle, from its number in the file names (cycle n of the day starts at (n - 1) x 10 min): what
    /// satpy calls the data's start time.
    nominal: Option<String>,
    files: Vec<PathBuf>,
}

/// "YYYYMMDDhhmmss" of the start of repeat cycle `cycle` (1-144) of day `day` ("YYYYMMDD").
fn cycle_start(day: &str, cycle: &str) -> Option<String> {
    if !is_digits(day, 8) || !is_digits(cycle, 4) {
        return None;
    }
    let n: u32 = cycle.parse().ok()?;
    if !(1..=144).contains(&n) {
        return None;
    }
    let m = (n - 1) * 10;
    Some(format!("{day}{:02}{:02}00", m / 60, m % 60))
}

fn is_digits(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|b| b.is_ascii_digit())
}

fn parse_fci_name(p: &Path) -> (Option<String>, Option<String>) {
    let fname = p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = fname.strip_suffix(".nc").unwrap_or(&fname);
    let toks: Vec<&str> = stem.split('_').collect();
    let stamps: Vec<&str> = toks.iter().copied().filter(|t| is_digits(t, 14)).collect();
    let start = match stamps.len() {
        0 => None,
        1 => Some(stamps[0].to_string()),
        _ => Some(stamps[1].to_string()),
    };
    let n = toks.len();
    let cycle = if n >= 2 && is_digits(toks[n - 1], 4) && is_digits(toks[n - 2], 4) {
        Some(toks[n - 2].to_string())
    } else {
        None
    };
    (start, cycle)
}

fn collect_inputs(p: &Path, explicit: bool, out: &mut Vec<PathBuf>) -> Res<()> {
    if p.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(p)
            .map_err(|e| format!("{}: {e}", p.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        entries.sort();
        for e in entries {
            collect_inputs(&e, false, out)?;
        }
    } else if p.is_file() {
        let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        if explicit || ext == "nc" {
            out.push(p.to_path_buf());
        }
    } else if explicit {
        return Err(format!("input not found: {}", p.display()));
    }
    Ok(())
}

fn discover_slots(inputs: &[PathBuf]) -> Res<Vec<Slot>> {
    let mut files = Vec::new();
    for p in inputs {
        collect_inputs(p, true, &mut files)?;
    }
    files.sort();
    files.dedup();
    if files.is_empty() {
        return Err("no .nc files found in the given inputs".into());
    }
    let mut groups: BTreeMap<String, Slot> = BTreeMap::new();
    for f in files {
        let (start, cycle) = parse_fci_name(&f);
        let key = match (&start, &cycle) {
            (Some(s), Some(c)) if s.len() >= 8 => format!("{}_{}", &s[..8], c),
            (Some(s), _) => s.clone(),
            _ => "unknown".to_string(),
        };
        let slot = groups.entry(key.clone()).or_insert_with(|| Slot { key, start: None, nominal: None, files: vec![] });
        if let Some(s) = &start {
            if slot.start.as_ref().map_or(true, |cur| s < cur) {
                slot.start = Some(s.clone());
            }
        }
        slot.files.push(f);
    }
    let mut slots: Vec<Slot> = groups.into_values().collect();
    for sl in slots.iter_mut() {
        sl.nominal = sl.key.split_once('_').and_then(|(d, c)| cycle_start(d, c));
    }
    slots.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| a.key.cmp(&b.key)));
    Ok(slots)
}

// ---------------------------------------------------------------------------
// Minimal libhdf5 FFI (only what the reader needs)
// ---------------------------------------------------------------------------
#[allow(non_camel_case_types, non_upper_case_globals, dead_code)]
mod ffi {
    use std::os::raw::{c_char, c_int, c_uint, c_void};
    pub type hid_t = i64;
    pub type herr_t = c_int;
    pub type htri_t = c_int;
    pub type hsize_t = u64;
    pub type hssize_t = i64;
    pub const H5P_DEFAULT: hid_t = 0;
    pub const H5S_ALL: hid_t = 0;
    pub const H5E_DEFAULT: hid_t = 0;
    pub const H5F_ACC_RDONLY: c_uint = 0;
    pub const H5S_SELECT_SET: c_int = 0;
    pub const H5D_CHUNKED: c_int = 2;
    pub const H5T_INTEGER: c_int = 0;
    pub const H5T_FLOAT: c_int = 1;
    pub const H5T_ORDER_LE: c_int = 0;
    pub const H5T_ORDER_BE: c_int = 1;
    pub const H5T_SGN_2: c_int = 1;
    pub const H5Z_FILTER_DEFLATE: c_int = 1;
    pub const H5Z_FILTER_SHUFFLE: c_int = 2;
    pub const H5Z_FILTER_FLETCHER32: c_int = 3;
    extern "C" {
        pub fn H5open() -> herr_t;
        pub fn H5Eset_auto2(estack: hid_t, func: *const c_void, data: *mut c_void) -> herr_t;
        pub fn H5Fopen(name: *const c_char, flags: c_uint, fapl: hid_t) -> hid_t;
        pub fn H5Fclose(id: hid_t) -> herr_t;
        pub fn H5Dopen2(loc: hid_t, name: *const c_char, dapl: hid_t) -> hid_t;
        pub fn H5Dclose(id: hid_t) -> herr_t;
        pub fn H5Sclose(id: hid_t) -> herr_t;
        pub fn H5Aclose(id: hid_t) -> herr_t;
        pub fn H5Tclose(id: hid_t) -> herr_t;
        pub fn H5Pclose(id: hid_t) -> herr_t;
        pub fn H5Lexists(loc: hid_t, name: *const c_char, lapl: hid_t) -> htri_t;
        pub fn H5Aexists(obj: hid_t, name: *const c_char) -> htri_t;
        pub fn H5Aopen(obj: hid_t, name: *const c_char, aapl: hid_t) -> hid_t;
        pub fn H5Aget_space(attr: hid_t) -> hid_t;
        pub fn H5Aread(attr: hid_t, mem_type: hid_t, buf: *mut c_void) -> herr_t;
        pub fn H5Dget_space(ds: hid_t) -> hid_t;
        pub fn H5Dget_type(ds: hid_t) -> hid_t;
        pub fn H5Dget_create_plist(ds: hid_t) -> hid_t;
        pub fn H5Dread(ds: hid_t, mem_type: hid_t, mspace: hid_t, fspace: hid_t, xfer: hid_t, buf: *mut c_void) -> herr_t;
        pub fn H5Dget_chunk_storage_size(ds: hid_t, offset: *const hsize_t, nbytes: *mut hsize_t) -> herr_t;
        pub fn H5Sget_simple_extent_ndims(s: hid_t) -> c_int;
        pub fn H5Sget_simple_extent_dims(s: hid_t, dims: *mut hsize_t, maxdims: *mut hsize_t) -> c_int;
        pub fn H5Sget_simple_extent_npoints(s: hid_t) -> hssize_t;
        pub fn H5Screate_simple(rank: c_int, dims: *const hsize_t, maxdims: *const hsize_t) -> hid_t;
        pub fn H5Sselect_hyperslab(s: hid_t, op: c_int, start: *const hsize_t, stride: *const hsize_t,
                                   count: *const hsize_t, block: *const hsize_t) -> herr_t;
        pub fn H5Tget_class(t: hid_t) -> c_int;
        pub fn H5Tget_size(t: hid_t) -> usize;
        pub fn H5Tget_order(t: hid_t) -> c_int;
        pub fn H5Tget_sign(t: hid_t) -> c_int;
        pub fn H5Tget_precision(t: hid_t) -> usize;
        pub fn H5Tget_offset(t: hid_t) -> c_int;
        pub fn H5Tequal(a: hid_t, b: hid_t) -> htri_t;
        pub fn H5Pcreate(cls: hid_t) -> hid_t;
        pub fn H5Pset_cache(fapl: hid_t, mdc: c_int, nslots: usize, nbytes: usize, w0: f64) -> herr_t;
        pub fn H5Pget_layout(p: hid_t) -> c_int;
        pub fn H5Pget_chunk(p: hid_t, max_ndims: c_int, dims: *mut hsize_t) -> c_int;
        pub fn H5Pget_nfilters(p: hid_t) -> c_int;
        pub fn H5Pget_filter2(p: hid_t, idx: c_uint, flags: *mut c_uint, cd_nelmts: *mut usize, cd_values: *mut c_uint,
                              namelen: usize, name: *mut c_char, filter_config: *mut c_uint) -> c_int;
        pub static H5T_NATIVE_INT8_g: hid_t;
        pub static H5T_NATIVE_UINT8_g: hid_t;
        pub static H5T_NATIVE_INT16_g: hid_t;
        pub static H5T_NATIVE_UINT16_g: hid_t;
        pub static H5T_NATIVE_INT32_g: hid_t;
        pub static H5T_NATIVE_UINT32_g: hid_t;
        pub static H5T_NATIVE_INT_g: hid_t;
        pub static H5T_NATIVE_FLOAT_g: hid_t;
        pub static H5T_NATIVE_DOUBLE_g: hid_t;
        pub static H5T_IEEE_F32LE_g: hid_t;
        pub static H5T_IEEE_F32BE_g: hid_t;
        pub static H5T_IEEE_F64LE_g: hid_t;
        pub static H5T_IEEE_F64BE_g: hid_t;
        pub static H5P_CLS_FILE_ACCESS_ID_g: hid_t;
        pub static H5P_CLS_DATASET_XFER_ID_g: hid_t;
        pub fn H5Pset_buffer(plist: hid_t, size: usize, tconv: *mut c_void, bkg: *mut c_void) -> herr_t;
        pub fn H5Gopen2(loc: hid_t, name: *const c_char, gapl: hid_t) -> hid_t;
        pub fn H5Gclose(id: hid_t) -> herr_t;
        pub fn H5Fget_create_plist(file: hid_t) -> hid_t;
        pub fn H5Pget_userblock(fcpl: hid_t, size: *mut hsize_t) -> herr_t;
    }
    // File offset / stored size / filter mask of one chunk (HDF5 >= 1.10.5).
    #[cfg(hdf5_direct)]
    extern "C" {
        pub fn H5Dget_chunk_info_by_coord(ds: hid_t, offset: *const hsize_t, filter_mask: *mut c_uint, addr: *mut u64,
                                          size: *mut hsize_t) -> herr_t;
    }
    // Raw (still compressed) chunk read. The signature changed in HDF5 2.0; build.rs sets
    // `hdf5_direct` (>= 1.10.3) and `hdf5_2` (>= 2.0) from the HDF5 version being linked.
    #[cfg(all(hdf5_direct, not(hdf5_2)))]
    extern "C" {
        pub fn H5Dread_chunk(ds: hid_t, dxpl: hid_t, offset: *const hsize_t, filters: *mut u32, buf: *mut c_void) -> herr_t;
    }
    #[cfg(hdf5_2)]
    extern "C" {
        pub fn H5Dread_chunk2(ds: hid_t, dxpl: hid_t, offset: *const hsize_t, filters: *mut u32, buf: *mut c_void,
                              buf_size: *mut usize) -> herr_t;
    }
}
use ffi::{hid_t, hsize_t};

extern "C" {
    fn libdeflate_adler32(adler: u32, buf: *const c_void, len: usize) -> u32;
    fn libdeflate_crc32(crc: u32, buf: *const c_void, len: usize) -> u32;
}
fn adler32(a: u32, d: &[u8]) -> u32 {
    unsafe { libdeflate_adler32(a, d.as_ptr() as *const c_void, d.len()) }
}
fn crc32(c: u32, d: &[u8]) -> u32 {
    unsafe { libdeflate_crc32(c, d.as_ptr() as *const c_void, d.len()) }
}
/// zlib's adler32_combine: checksum of A||B from adler(A), adler(B) and len(B).
fn adler32_combine(a1: u32, a2: u32, len2: u64) -> u32 {
    const BASE: u64 = 65521;
    let rem = len2 % BASE;
    let mut sum1 = (a1 & 0xffff) as u64;
    let mut sum2 = (rem * sum1) % BASE;
    sum1 += (a2 & 0xffff) as u64 + BASE - 1;
    sum2 += ((a1 >> 16) & 0xffff) as u64 + ((a2 >> 16) & 0xffff) as u64 + BASE - rem;
    if sum1 >= BASE {
        sum1 -= BASE;
    }
    if sum1 >= BASE {
        sum1 -= BASE;
    }
    if sum2 >= BASE << 1 {
        sum2 -= BASE << 1;
    }
    if sum2 >= BASE {
        sum2 -= BASE;
    }
    (sum1 | (sum2 << 16)) as u32
}

/// True when this build can fetch raw chunks (HDF5 >= 1.10.3).
const HAVE_DIRECT_CHUNK: bool = cfg!(hdf5_direct);

/// Reads one raw chunk into `buf` (which must hold the chunk's stored size). Call under H5_LOCK.
#[allow(unused_variables)]
unsafe fn read_raw_chunk(ds: hid_t, off: &[hsize_t; 2], mask: &mut u32, buf: &mut [u8]) -> ffi::herr_t {
    #[cfg(hdf5_2)]
    {
        let mut sz = buf.len();
        return ffi::H5Dread_chunk2(ds, ffi::H5P_DEFAULT, off.as_ptr(), mask, buf.as_mut_ptr() as *mut c_void, &mut sz);
    }
    #[cfg(all(hdf5_direct, not(hdf5_2)))]
    {
        return ffi::H5Dread_chunk(ds, ffi::H5P_DEFAULT, off.as_ptr(), mask, buf.as_mut_ptr() as *mut c_void);
    }
    #[allow(unreachable_code)]
    -1
}

/// Every libhdf5 call made while worker threads run goes through this lock.
static H5_LOCK: Mutex<()> = Mutex::new(());

fn h5_init() {
    thread_local!(static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    DONE.with(|d| {
        if !d.get() {
            // Error stacks are per-thread in thread-safe builds.
            unsafe {
                ffi::H5open();
                ffi::H5Eset_auto2(ffi::H5E_DEFAULT, std::ptr::null(), std::ptr::null_mut());
            }
            d.set(true);
        }
    });
}

/// Owned HDF5 identifier closed with the matching H5*close on drop.
struct Hid {
    id: hid_t,
    close: unsafe extern "C" fn(hid_t) -> ffi::herr_t,
}
impl Hid {
    fn new(id: hid_t, close: unsafe extern "C" fn(hid_t) -> ffi::herr_t, what: &str) -> Res<Self> {
        if id < 0 {
            Err(format!("HDF5: cannot open {what}"))
        } else {
            Ok(Hid { id, close })
        }
    }
}
impl Drop for Hid {
    fn drop(&mut self) {
        if self.id >= 0 {
            unsafe { (self.close)(self.id) };
        }
    }
}

fn cstr(s: &str) -> CString {
    CString::new(s).expect("NUL in path")
}

fn h5_exists(loc: hid_t, path: &str) -> bool {
    let mut end = 0;
    loop {
        let next = path[end..].find('/').map(|i| end + i);
        let prefix = &path[..next.unwrap_or(path.len())];
        if unsafe { ffi::H5Lexists(loc, cstr(prefix).as_ptr(), ffi::H5P_DEFAULT) } <= 0 {
            return false;
        }
        match next {
            None => return true,
            Some(i) => end = i + 1,
        }
    }
}

fn open_ds(file: hid_t, path: &str) -> Res<Hid> {
    Hid::new(unsafe { ffi::H5Dopen2(file, cstr(path).as_ptr(), ffi::H5P_DEFAULT) }, ffi::H5Dclose, path)
}

fn attr_f64_vec(obj: hid_t, name: &str) -> Vec<f64> {
    let n = cstr(name);
    unsafe {
        if ffi::H5Aexists(obj, n.as_ptr()) <= 0 {
            return vec![];
        }
        let Ok(a) = Hid::new(ffi::H5Aopen(obj, n.as_ptr(), ffi::H5P_DEFAULT), ffi::H5Aclose, name) else { return vec![] };
        let Ok(sp) = Hid::new(ffi::H5Aget_space(a.id), ffi::H5Sclose, name) else { return vec![] };
        let npts = ffi::H5Sget_simple_extent_npoints(sp.id);
        if npts <= 0 {
            return vec![];
        }
        let mut buf = vec![0f64; npts as usize];
        if ffi::H5Aread(a.id, ffi::H5T_NATIVE_DOUBLE_g, buf.as_mut_ptr() as *mut c_void) < 0 {
            return vec![];
        }
        buf
    }
}
fn attr_f64(obj: hid_t, name: &str) -> Option<f64> {
    attr_f64_vec(obj, name).first().copied()
}

/// Transfer list for the small metadata reads: HDF5's default 1 MiB type-conversion buffer is
/// allocated and zeroed for every converting read (~2000 per slot); 64 KiB gives the same values.
fn small_read_dxpl() -> hid_t {
    static DXPL: std::sync::OnceLock<hid_t> = std::sync::OnceLock::new();
    *DXPL.get_or_init(|| unsafe {
        let p = ffi::H5Pcreate(ffi::H5P_CLS_DATASET_XFER_ID_g);
        if p >= 0 && ffi::H5Pset_buffer(p, 64 << 10, std::ptr::null_mut(), std::ptr::null_mut()) >= 0 {
            p
        } else {
            ffi::H5P_DEFAULT
        }
    })
}

fn read_ds_f64(file: hid_t, path: &str) -> Option<Vec<f64>> {
    if !h5_exists(file, path) {
        return None;
    }
    let ds = open_ds(file, path).ok()?;
    unsafe {
        let sp = Hid::new(ffi::H5Dget_space(ds.id), ffi::H5Sclose, path).ok()?;
        let n = ffi::H5Sget_simple_extent_npoints(sp.id);
        if n <= 0 {
            return None;
        }
        let mut v = vec![0f64; n as usize];
        if ffi::H5Dread(ds.id, ffi::H5T_NATIVE_DOUBLE_g, ffi::H5S_ALL, ffi::H5S_ALL, small_read_dxpl(), v.as_mut_ptr() as *mut c_void) < 0 {
            return None;
        }
        Some(v)
    }
}
fn scalar_f64(file: hid_t, path: &str) -> Option<f64> {
    read_ds_f64(file, path).and_then(|v| v.first().copied())
}

/// `name` is relative to `loc`; `shown` is the full path used in messages.
fn read_1d_scaled(loc: hid_t, name: &str, shown: &str) -> Res<Vec<f64>> {
    if !h5_exists(loc, name) {
        return Err(format!("missing dataset: {shown}"));
    }
    let fail = || format!("failed reading dataset: {shown}");
    let ds = Hid::new(unsafe { ffi::H5Dopen2(loc, cstr(name).as_ptr(), ffi::H5P_DEFAULT) }, ffi::H5Dclose, shown).map_err(|_| fail())?;
    let mut raw = unsafe {
        let sp = Hid::new(ffi::H5Dget_space(ds.id), ffi::H5Sclose, shown).map_err(|_| fail())?;
        let n = ffi::H5Sget_simple_extent_npoints(sp.id);
        if n <= 0 {
            return Err(fail());
        }
        let mut v = vec![0f64; n as usize];
        if ffi::H5Dread(ds.id, ffi::H5T_NATIVE_DOUBLE_g, ffi::H5S_ALL, ffi::H5S_ALL, small_read_dxpl(), v.as_mut_ptr() as *mut c_void) < 0 {
            return Err(fail());
        }
        v
    };
    let scale = attr_f64(ds.id, "scale_factor").unwrap_or(1.0);
    let off = attr_f64(ds.id, "add_offset").unwrap_or(0.0);
    let fill = attr_f64(ds.id, "_FillValue");
    let vr = attr_f64_vec(ds.id, "valid_range");
    for v in raw.iter_mut() {
        let bad = !v.is_finite() || fill == Some(*v) || (vr.len() == 2 && (*v < vr[0] || *v > vr[1]));
        *v = if bad { f64::NAN } else { *v * scale + off };
    }
    Ok(raw)
}

fn read_projection(file: hid_t) -> Geos {
    let d = Geos::mtg();
    let p = "data/mtg_geos_projection";
    if !h5_exists(file, p) {
        return d;
    }
    let Ok(ds) = open_ds(file, p) else { return d };
    let h = attr_f64(ds.id, "perspective_point_height").unwrap_or(d.h);
    let a = attr_f64(ds.id, "semi_major_axis").unwrap_or(d.a);
    let lon0 = attr_f64(ds.id, "longitude_of_projection_origin").unwrap_or(d.lon0);
    if let Some(b) = attr_f64(ds.id, "semi_minor_axis") {
        return Geos { h, a, b, lon0 };
    }
    let rf = attr_f64(ds.id, "inverse_flattening").unwrap_or(Geos::MTG_RF);
    Geos::from_rf(h, a, rf, lon0)
}

fn earth_sun_au(file: hid_t) -> f64 {
    match read_ds_f64(file, "state/celestial/earth_sun_distance") {
        Some(v) if !v.is_empty() => {
            let au = v.iter().sum::<f64>() / v.len() as f64 / AU_KM;
            if au.is_finite() && au > 0.5 { au } else { 1.0 }
        }
        _ => 1.0,
    }
}

// ---- stored data type -------------------------------------------------------
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    F64,
}
impl Kind {
    fn size(self) -> usize {
        match self {
            Kind::U8 | Kind::I8 => 1,
            Kind::U16 | Kind::I16 => 2,
            Kind::U32 | Kind::I32 | Kind::F32 => 4,
            Kind::F64 => 8,
        }
    }
    fn native(self) -> hid_t {
        unsafe {
            match self {
                Kind::U8 => ffi::H5T_NATIVE_UINT8_g,
                Kind::I8 => ffi::H5T_NATIVE_INT8_g,
                Kind::U16 => ffi::H5T_NATIVE_UINT16_g,
                Kind::I16 => ffi::H5T_NATIVE_INT16_g,
                Kind::U32 => ffi::H5T_NATIVE_UINT32_g,
                Kind::I32 => ffi::H5T_NATIVE_INT32_g,
                Kind::F32 => ffi::H5T_NATIVE_FLOAT_g,
                Kind::F64 => ffi::H5T_NATIVE_DOUBLE_g,
            }
        }
    }
    fn name(self) -> &'static str {
        match self {
            Kind::U8 => "uint8",
            Kind::I8 => "int8",
            Kind::U16 => "uint16",
            Kind::I16 => "int16",
            Kind::U32 => "uint32",
            Kind::I32 => "int32",
            Kind::F32 => "float32",
            Kind::F64 => "float64",
        }
    }
    fn has_lut(self) -> bool {
        matches!(self, Kind::U8 | Kind::I8 | Kind::U16 | Kind::I16)
    }
}

/// Returns (kind, byte-swap needed) for plain ints/IEEE floats, None otherwise.
fn classify_type(t: hid_t) -> Option<(Kind, bool)> {
    unsafe {
        let cls = ffi::H5Tget_class(t);
        let sz = ffi::H5Tget_size(t);
        let ord = ffi::H5Tget_order(t);
        let native_ord = ffi::H5Tget_order(ffi::H5T_NATIVE_INT_g);
        if sz != 1 && ord != ffi::H5T_ORDER_LE && ord != ffi::H5T_ORDER_BE {
            return None;
        }
        let swap = sz > 1 && ord != native_ord;
        if cls == ffi::H5T_INTEGER {
            if ffi::H5Tget_precision(t) != 8 * sz || ffi::H5Tget_offset(t) != 0 {
                return None;
            }
            let sgn = ffi::H5Tget_sign(t) == ffi::H5T_SGN_2;
            let k = match (sz, sgn) {
                (1, false) => Kind::U8,
                (1, true) => Kind::I8,
                (2, false) => Kind::U16,
                (2, true) => Kind::I16,
                (4, false) => Kind::U32,
                (4, true) => Kind::I32,
                _ => return None,
            };
            return Some((k, swap));
        }
        if cls == ffi::H5T_FLOAT {
            let eq = |g: hid_t| ffi::H5Tequal(t, g) > 0;
            if sz == 4 && (eq(ffi::H5T_IEEE_F32LE_g) || eq(ffi::H5T_IEEE_F32BE_g)) {
                return Some((Kind::F32, swap));
            }
            if sz == 8 && (eq(ffi::H5T_IEEE_F64LE_g) || eq(ffi::H5T_IEEE_F64BE_g)) {
                return Some((Kind::F64, swap));
            }
        }
        None
    }
}

// ---- calibration ------------------------------------------------------------
#[derive(Clone, Copy, Default, PartialEq)]
struct Calib {
    scale: f64,
    off: f64,
    fill: Option<f64>,
    vr: Option<(f64, f64)>,
    refl: bool,
    cesi: f64,
    sed: f64,
    vc: f64,
    a: f64,
    b: f64,
    c1: f64,
    c2: f64,
}
impl Calib {
    #[inline]
    fn apply(&self, v: f64) -> f32 {
        let bad = !v.is_finite() || self.fill == Some(v) || self.vr.is_some_and(|(lo, hi)| v < lo || v > hi);
        if bad {
            return f32::NAN;
        }
        let r = v * self.scale + self.off;
        if self.refl {
            rad_to_refl(r, self.cesi, self.sed) as f32
        } else {
            rad_to_bt(r, self.vc, self.a, self.b, self.c1, self.c2) as f32
        }
    }
}

fn build_lut(k: Kind, cal: &Calib) -> Vec<f32> {
    let (lo, n): (i32, i32) = match k {
        Kind::U8 => (0, 256),
        Kind::I8 => (-128, 256),
        Kind::U16 => (0, 65536),
        Kind::I16 => (-32768, 65536),
        _ => return vec![],
    };
    (0..n).map(|i| cal.apply((lo + i) as f64)).collect()
}

// ---- per (file, channel) dataset metadata -----------------------------------
struct DsMeta {
    ch_idx: usize,
    ds: Hid,
    fspace: Hid,
    start_row: i64,
    nrows: usize,
    ncols: usize,
    y: Vec<f64>,
    cal: Calib,
    kind: Kind,
    swap: bool,
    chunked: bool,
    cdims: [hsize_t; 2],
    filters: Vec<c_int>,
    direct: bool,
    lut: Option<usize>,
    grid_row0: usize,
    /// Read from an HRFI group (`data/<ch>_hr/...`).
    hr: bool,
    /// Index of the file in load_slot's list.
    file_idx: usize,
    /// "data/<ch>/measured"; `x` is read only from the chunk file that defines the grid.
    base: String,
}

struct Layout {
    kind: Kind,
    swap: bool,
    chunked: bool,
    cdims: [hsize_t; 2],
    filters: Vec<(c_int, String)>,
    direct: bool,
    why_not: String,
}

fn inspect_layout(ds: hid_t) -> Res<Layout> {
    unsafe {
        let t = Hid::new(ffi::H5Dget_type(ds), ffi::H5Tclose, "dtype")?;
        let typed = classify_type(t.id);
        let (kind, swap) = typed.unwrap_or((Kind::F64, false)); // let HDF5 convert to double
        let dcpl = Hid::new(ffi::H5Dget_create_plist(ds), ffi::H5Pclose, "dcpl")?;
        let mut cdims = [0 as hsize_t; 2];
        let chunked = ffi::H5Pget_layout(dcpl.id) == ffi::H5D_CHUNKED && ffi::H5Pget_chunk(dcpl.id, 2, cdims.as_mut_ptr()) == 2;
        let nf = ffi::H5Pget_nfilters(dcpl.id).max(0);
        let mut filters = Vec::new();
        let mut why_not = String::new();
        for i in 0..nf {
            let (mut flags, mut ncd, mut cfg) = (0u32, 0usize, 0u32);
            let mut name = [0 as c_char; 64];
            let f = ffi::H5Pget_filter2(dcpl.id, i as c_uint, &mut flags, &mut ncd, std::ptr::null_mut(), name.len(), name.as_mut_ptr(), &mut cfg);
            let nm = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            if ![ffi::H5Z_FILTER_DEFLATE, ffi::H5Z_FILTER_SHUFFLE, ffi::H5Z_FILTER_FLETCHER32].contains(&f) {
                why_not = format!("filter {f} ({nm})");
            }
            filters.push((f, nm));
        }
        let mut direct = chunked && typed.is_some() && why_not.is_empty();
        if !chunked {
            why_not = "not chunked".into();
        } else if typed.is_none() {
            why_not = "unsupported dtype".into();
        }
        if direct && !HAVE_DIRECT_CHUNK {
            direct = false;
            why_not = "HDF5 < 1.10.3 (no H5Dread_chunk)".into();
        }
        Ok(Layout { kind, swap, chunked, cdims, filters, direct, why_not })
    }
}

fn read_meta(file: hid_t, ch: &str, ch_idx: usize, sed: f64) -> Res<Option<DsMeta>> {
    let base = format!("data/{ch}/measured");
    let rad_path = format!("{base}/effective_radiance");
    if !h5_exists(file, &rad_path) {
        return Ok(None);
    }
    // Everything else is looked up relative to the channel group (one path walk, not one per name).
    let grp = Hid::new(unsafe { ffi::H5Gopen2(file, cstr(&base).as_ptr(), ffi::H5P_DEFAULT) }, ffi::H5Gclose, &base)?;
    let g = grp.id;
    let ds = Hid::new(unsafe { ffi::H5Dopen2(g, cstr("effective_radiance").as_ptr(), ffi::H5P_DEFAULT) }, ffi::H5Dclose, &rad_path)?;
    let fspace = Hid::new(unsafe { ffi::H5Dget_space(ds.id) }, ffi::H5Sclose, &rad_path)?;
    let mut dims = [0 as hsize_t; 2];
    unsafe {
        if ffi::H5Sget_simple_extent_ndims(fspace.id) != 2 {
            return Err(format!("{rad_path}: expected 2-D dataset"));
        }
        ffi::H5Sget_simple_extent_dims(fspace.id, dims.as_mut_ptr(), std::ptr::null_mut());
    }
    let (nrows, ncols) = (dims[0] as usize, dims[1] as usize);

    let vr = attr_f64_vec(ds.id, "valid_range");
    let mut cal = Calib {
        scale: attr_f64(ds.id, "scale_factor").unwrap_or(1.0),
        off: attr_f64(ds.id, "add_offset").unwrap_or(0.0),
        fill: attr_f64(ds.id, "_FillValue"),
        vr: if vr.len() == 2 { Some((vr[0], vr[1])) } else { None },
        refl: is_reflective(ch),
        sed: 1.0,
        ..Default::default()
    };
    // x: only its length here (load_slot reads the values from the one file that defines the grid).
    let nx = {
        let xs = format!("{base}/x");
        if !h5_exists(g, "x") {
            return Err(format!("missing dataset: {xs}"));
        }
        let xd = Hid::new(unsafe { ffi::H5Dopen2(g, cstr("x").as_ptr(), ffi::H5P_DEFAULT) }, ffi::H5Dclose, &xs)
            .map_err(|_| format!("failed reading dataset: {xs}"))?;
        let sp = Hid::new(unsafe { ffi::H5Dget_space(xd.id) }, ffi::H5Sclose, &xs)?;
        let n = unsafe { ffi::H5Sget_simple_extent_npoints(sp.id) };
        if n <= 0 {
            return Err(format!("failed reading dataset: {xs}"));
        }
        n as usize
    };
    let y = read_1d_scaled(g, "y", &format!("{base}/y"))?;
    if nx != ncols || y.len() != nrows {
        return Err(format!("{base}: x/y coordinate lengths mismatch"));
    }
    let sr_path = format!("{base}/start_position_row");
    let start_row = scalar_f64(g, "start_position_row").ok_or_else(|| format!("{sr_path} missing"))? as i64;
    let req = |suffix: &str| -> Res<f64> { scalar_f64(g, suffix).ok_or_else(|| format!("missing {base}/{suffix}")) };
    if cal.refl {
        cal.cesi = req("channel_effective_solar_irradiance")?;
        cal.sed = sed;
    } else {
        cal.vc = req("radiance_to_bt_conversion_coefficient_wavenumber")?;
        cal.a = req("radiance_to_bt_conversion_coefficient_a")?;
        cal.b = req("radiance_to_bt_conversion_coefficient_b")?;
        cal.c1 = req("radiance_to_bt_conversion_constant_c1")?;
        cal.c2 = req("radiance_to_bt_conversion_constant_c2")?;
    }
    let lay = inspect_layout(ds.id)?;
    Ok(Some(DsMeta {
        ch_idx,
        ds,
        fspace,
        start_row,
        nrows,
        ncols,
        y,
        cal,
        kind: lay.kind,
        swap: lay.swap,
        chunked: lay.chunked,
        cdims: lay.cdims,
        filters: lay.filters.iter().map(|f| f.0).collect(),
        direct: lay.direct,
        lut: None,
        grid_row0: 0,
        hr: false,
        file_idx: 0,
        base,
    }))
}

// ---- decoding helpers ---------------------------------------------------------
fn convert_span(k: Kind, src: &[u8], swap: bool, lut: &[f32], cal: &Calib, dst: &mut [f32]) {
    macro_rules! each {
        ($n:expr, $f:expr) => {
            for (s, d) in src.chunks_exact($n).zip(dst.iter_mut()) {
                *d = $f(s);
            }
        };
    }
    match k {
        Kind::U8 => each!(1, |s: &[u8]| lut[s[0] as usize]),
        Kind::I8 => each!(1, |s: &[u8]| lut[(s[0] as i8 as i32 + 128) as usize]),
        Kind::U16 => {
            if swap {
                each!(2, |s: &[u8]| lut[u16::from_ne_bytes([s[0], s[1]]).swap_bytes() as usize])
            } else {
                each!(2, |s: &[u8]| lut[u16::from_ne_bytes([s[0], s[1]]) as usize])
            }
        }
        Kind::I16 => each!(2, |s: &[u8]| {
            let mut u = u16::from_ne_bytes([s[0], s[1]]);
            if swap { u = u.swap_bytes(); }
            lut[(u as i16 as i32 + 32768) as usize]
        }),
        Kind::U32 | Kind::I32 | Kind::F32 => each!(4, |s: &[u8]| {
            let mut u = u32::from_ne_bytes([s[0], s[1], s[2], s[3]]);
            if swap { u = u.swap_bytes(); }
            let v = match k { Kind::U32 => u as f64, Kind::I32 => u as i32 as f64, _ => f32::from_bits(u) as f64 };
            cal.apply(v)
        }),
        Kind::F64 => each!(8, |s: &[u8]| {
            let mut u = u64::from_ne_bytes(s.try_into().unwrap());
            if swap { u = u.swap_bytes(); }
            cal.apply(f64::from_bits(u))
        }),
    }
}

fn unshuffle(src: &[u8], esz: usize, dst: &mut [u8]) {
    let n = src.len();
    if esz <= 1 {
        dst[..n].copy_from_slice(src);
        return;
    }
    let nel = n / esz;
    if esz == 2 {
        let (s0, s1) = src.split_at(nel);
        for (i, d) in dst[..2 * nel].chunks_exact_mut(2).enumerate() {
            d[0] = s0[i];
            d[1] = s1[i];
        }
    } else {
        for b in 0..esz {
            let s = &src[b * nel..(b + 1) * nel];
            for i in 0..nel {
                dst[i * esz + b] = s[i];
            }
        }
    }
    dst[nel * esz..n].copy_from_slice(&src[nel * esz..]); // trailing partial element
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

// ---------------------------------------------------------------------------
// Rigid shift of a channel (the image jitter correction of the better_forecast app): a cubic B-spline at the channel's own pixel
// size, the maths of scipy.ndimage.shift(order=3, mode="nearest"): edge padding of SPLINE_PAD samples, mirrored prefilter
// ---------------------------------------------------------------------------
const SPLINE_POLE: f64 = -0.267_949_192_431_122_7; // sqrt(3) - 2
const SPLINE_PAD: usize = 12; // the prefilter decays by 0.27 per sample

/// Cubic B-spline coefficients of the samples `s`, in place (mirrored ends).
fn spline_prefilter(s: &mut [f64]) {
    let n = s.len();
    let z = SPLINE_POLE;
    let lambda = (1.0 - z) * (1.0 - 1.0 / z);
    for v in s.iter_mut() {
        *v *= lambda;
    }
    let (mut acc, mut zk) = (0.0, 1.0);
    for v in s.iter().take(n.min(40)) {
        acc += zk * v;
        zk *= z;
    }
    s[0] = acc;
    for i in 1..n {
        s[i] += z * s[i - 1];
    }
    s[n - 1] = z / (z * z - 1.0) * (s[n - 1] + z * s[n - 2]);
    for i in (0..n - 1).rev() {
        s[i] = z * (s[i + 1] - s[i]);
    }
}

/// `line` with its content moved by `s` samples (out[j] = spline(j - s)); `buf` is scratch space.
fn spline_shift_line(line: &mut [f32], s: f64, buf: &mut Vec<f64>) {
    let n = line.len();
    let m = n + 2 * SPLINE_PAD;
    buf.clear();
    buf.extend((0..m).map(|i| line[i.saturating_sub(SPLINE_PAD).min(n - 1)] as f64));
    spline_prefilter(buf);
    let p = SPLINE_PAD as f64 - s;
    let base = p.floor();
    let t = p - base;
    let w = [(1.0 - t).powi(3) / 6.0, (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0, (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0, t * t * t / 6.0];
    let base = base as isize;
    for (j, out) in line.iter_mut().enumerate() {
        let b = j as isize + base;
        let mut acc = 0.0;
        for (k, wk) in w.iter().enumerate() {
            acc += wk * buf[(b + k as isize - 1).clamp(0, m as isize - 1) as usize];
        }
        *out = acc as f32;
    }
}

/// Empty pixels take the previous valid value of their row (the first valid one at the start): a NaN would spread over the
/// whole line in the recursive filter.
fn fill_row(row: &mut [f32]) {
    let mut last = f32::NAN;
    for v in row.iter_mut() {
        if v.is_finite() {
            last = *v;
        } else if last.is_finite() {
            *v = last;
        }
    }
    match row.iter().copied().find(|v| v.is_finite()) {
        Some(first) => {
            for v in row.iter_mut() {
                if v.is_finite() {
                    break;
                }
                *v = first;
            }
        }
        None => row.fill(0.0),
    }
}

/// Moves the content of the channel back by (`drow_m`, `dcol_m`) metres, rows down and columns east: the image's offset from
/// where it usually is (out(x, y) = in(x + dcol, y - drow)), at the channel's own pixel size. Pixels without data stay empty:
/// where the (linearly shifted) mask of empty pixels exceeds 1 %. `h` converts the grid's scan angles to metres (the satellite's
/// height; 1 for a grid already in metres).
fn shift_grid(g: &mut Grid, drow_m: f64, dcol_m: f64, h: f64) {
    let (sy, sx) = (drow_m / (g.dy * h), -dcol_m / (g.dx * h)); // in pixels: out[i] = in[i - s]
    let (nr, nc) = (g.nrows, g.ncols);
    if (sy.abs() < 1e-9 && sx.abs() < 1e-9) || nr < 2 || nc < 2 {
        return;
    }
    let bad: Vec<u8> = g.data.iter().map(|v| !v.is_finite() as u8).collect();
    let any_bad = bad.iter().any(|&b| b != 0);
    g.data.par_chunks_mut(nc).for_each_init(Vec::new, |buf, row| {
        if any_bad {
            fill_row(row);
        }
        if sx.abs() >= 1e-9 {
            spline_shift_line(row, sx, buf);
        }
    });
    if sy.abs() >= 1e-9 {
        const COLS: usize = 16; // columns gathered together (cache lines)
        let ptr = SendPtr(g.data.as_mut_ptr());
        (0..nc.div_ceil(COLS)).into_par_iter().for_each_init(|| (Vec::<f32>::new(), Vec::<f64>::new()), |(blk, buf), b| {
            let ptr = ptr; // the whole struct (it is Send), not just its pointer field
            let c0 = b * COLS;
            let w = COLS.min(nc - c0);
            blk.resize(w * nr, 0.0);
            // SAFETY: this task reads and writes only its own columns c0..c0 + w.
            for r in 0..nr {
                for c in 0..w {
                    blk[c * nr + r] = unsafe { *ptr.0.add(r * nc + c0 + c) };
                }
            }
            for c in 0..w {
                spline_shift_line(&mut blk[c * nr..(c + 1) * nr], sy, buf);
            }
            for r in 0..nr {
                for c in 0..w {
                    unsafe { *ptr.0.add(r * nc + c0 + c) = blk[c * nr + r] };
                }
            }
        });
    }
    if any_bad {
        let split = |u: f64| (u.floor() as isize, u - u.floor());
        let ((oy, ty), (ox, tx)) = (split(-sy), split(-sx));
        let (wy, wx) = ([1.0 - ty, ty], [1.0 - tx, tx]);
        g.data.par_chunks_mut(nc).enumerate().for_each(|(i, row)| {
            for (j, v) in row.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (a, wa) in wy.iter().enumerate() {
                    let r = (i as isize + oy + a as isize).clamp(0, nr as isize - 1) as usize;
                    for (b, wb) in wx.iter().enumerate() {
                        let c = (j as isize + ox + b as isize).clamp(0, nc as isize - 1) as usize;
                        if bad[r * nc + c] != 0 {
                            acc += wa * wb;
                        }
                    }
                }
                if acc > 0.01 {
                    *v = f32::NAN;
                }
            }
        });
    }
}

/// One HDF5 chunk (or row block) to read. `rs..re` x `cs..ce` is the part of it (relative to
/// r0/c0) that falls inside the channel's cropped grid and is written there.
struct Task {
    meta: usize,
    r0: usize,
    c0: usize,
    nr: usize,
    nc: usize,
    rs: usize,
    re: usize,
    cs: usize,
    ce: usize,
    /// Where the chunk's stored bytes are in the file (direct path, HDF5 >= 1.10.5):
    /// located = looked up; addr == u64::MAX means never written (fill value).
    located: bool,
    addr: u64,
    size: u64,
    mask: u32,
}

#[derive(Default, Clone)]
struct LoadStats {
    /// Channels taken from HRFI files.
    hrfi: Vec<&'static str>,
    meta_s: f64,
    data_s: f64,
    tasks: usize,
    skipped: usize,
    direct: usize,
    fallback: usize,
    raw_bytes: u64,
}

/// Scan-angle rectangle (CGMS convention: east and north positive) plus a safety margin.
#[derive(Clone, Copy)]
struct ScanWindow {
    any: bool,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
    margin: f64,
}

/// Scan-angle extent sampled by the renderer for a Merc / LatLon grid, estimated on a lattice and
/// padded by the largest jump between neighbouring lattice samples. For a Geos grid it is the
/// grid's own extent.
fn compute_scan_window(p: &Geos, out: &OutGrid) -> ScanWindow {
    if out.proj == Proj::Geos {
        let [x0, y0, x1, y1] = out.extent_native();
        return ScanWindow { any: true, xmin: x0, xmax: x1, ymin: y0, ymax: y1, margin: 0.0 };
    }
    let (w, h) = (out.width, out.height);
    let step = (w.max(h) / 1024).max(1);
    let mut ci: Vec<usize> = (0..w).step_by(step).collect();
    if *ci.last().unwrap() != w - 1 {
        ci.push(w - 1);
    }
    let mut rj: Vec<usize> = (0..h).step_by(step).collect();
    if *rj.last().unwrap() != h - 1 {
        rj.push(h - 1);
    }
    let cols: Vec<ColTrig> = ci.iter().map(|&i| p.col_trig(out.lon_of_col(i))).collect();
    let mut px = vec![f64::NAN; ci.len()];
    let mut py = vec![f64::NAN; ci.len()];
    let mut win = ScanWindow { any: false, xmin: 1e9, xmax: -1e9, ymin: 1e9, ymax: -1e9, margin: 0.0 };
    for &j in &rj {
        let rt = p.row_trig(out.lat_of_row(j));
        let (mut lx, mut ly) = (f64::NAN, f64::NAN);
        for k in 0..ci.len() {
            let (mut x, mut y) = (f64::NAN, f64::NAN);
            if let Some((sx, sy)) = p.scan_from(&rt, &cols[k]) {
                x = sx;
                y = sy;
                win.any = true;
                win.xmin = win.xmin.min(x);
                win.xmax = win.xmax.max(x);
                win.ymin = win.ymin.min(y);
                win.ymax = win.ymax.max(y);
                if lx.is_finite() {
                    win.margin = win.margin.max((x - lx).abs()).max((y - ly).abs());
                }
                if px[k].is_finite() {
                    win.margin = win.margin.max((x - px[k]).abs()).max((y - py[k]).abs());
                }
            }
            px[k] = x;
            py[k] = y;
            lx = x;
            ly = y;
        }
    }
    win
}

fn load_slot(
    files: &[PathBuf],
    channels: &[&'static str],
    flip_x: bool,
    cull: Option<&dyn Fn(&Geos) -> ScanWindow>,
    hrfi: bool,
) -> Res<(Geos, HashMap<&'static str, Grid>, LoadStats)> {
    let t0 = Instant::now();
    h5_init();
    let mut st = LoadStats::default();

    let fapl = Hid::new(unsafe { ffi::H5Pcreate(ffi::H5P_CLS_FILE_ACCESS_ID_g) }, ffi::H5Pclose, "fapl")?;
    unsafe { ffi::H5Pset_cache(fapl.id, 0, 12421, 64 << 20, 1.0) };

    // ---------- phase 1: serial metadata pass ----------
    let mut open_files: Vec<Hid> = Vec::with_capacity(files.len());
    let mut metas: Vec<DsMeta> = Vec::new();
    let mut params = Geos::mtg();
    let mut have_proj = false;
    for f in files {
        let fid = unsafe { ffi::H5Fopen(cstr(&f.to_string_lossy()).as_ptr(), ffi::H5F_ACC_RDONLY, fapl.id) };
        let file = Hid::new(fid, ffi::H5Fclose, "file").map_err(|_| format!("failed opening HDF5/NetCDF file: {}", f.display()))?;
        let res: Res<()> = (|| {
            if !have_proj && h5_exists(file.id, "data/mtg_geos_projection") {
                params = read_projection(file.id);
                have_proj = true;
            }
            let sed = earth_sun_au(file.id);
            for (k, ch) in channels.iter().enumerate() {
                if hrfi {
                    if let Some(mut m) = read_meta(file.id, &format!("{ch}_hr"), k, sed)? {
                        m.hr = true;
                        m.file_idx = open_files.len();
                        metas.push(m);
                    }
                }
                if let Some(mut m) = read_meta(file.id, ch, k, sed)? {
                    m.file_idx = open_files.len();
                    metas.push(m);
                }
            }
            Ok(())
        })();
        res.map_err(|e| format!("{}: {e}", f.display()))?;
        open_files.push(file);
    }

    // A channel present in HRFI files is taken from HRFI only (never mixed with FDHSI chunks).
    let use_hr: Vec<bool> = (0..channels.len()).map(|k| metas.iter().any(|m| m.ch_idx == k && m.hr)).collect();
    metas.retain(|m| m.hr == use_hr[m.ch_idx]);
    st.hrfi = channels.iter().zip(&use_hr).filter(|(_, h)| **h).map(|(c, _)| *c).collect();

    // Needed scan-angle window, converted to the file's x convention.
    let win = cull.map(|f| {
        let mut w = f(&params);
        if flip_x {
            (w.xmin, w.xmax) = (-w.xmax, -w.xmin);
        }
        w
    });

    // Lookup tables, de-duplicated (IR coefficients are usually identical across chunk files).
    let mut lut_keys: Vec<(Kind, Calib)> = Vec::new();
    for m in metas.iter_mut() {
        if !m.kind.has_lut() {
            continue;
        }
        let key = (m.kind, m.cal);
        let idx = lut_keys.iter().position(|k| *k == key).unwrap_or_else(|| {
            lut_keys.push(key);
            lut_keys.len() - 1
        });
        m.lut = Some(idx);
    }
    let luts: Vec<Vec<f32>> = lut_keys.par_iter().map(|(k, c)| build_lut(*k, c)).collect();

    // Channel grids (geometry from the first chunk file by start row).
    let mut grids: Vec<Grid> = Vec::with_capacity(channels.len());
    let mut crops: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(channels.len());
    let mut ptrs: Vec<SendPtr> = Vec::with_capacity(channels.len());
    for (k, ch) in channels.iter().enumerate() {
        let mut idx: Vec<usize> = (0..metas.len()).filter(|&i| metas[i].ch_idx == k).collect();
        if idx.is_empty() {
            return Err(format!("channel {ch} not found in any of the {} input files", files.len()));
        }
        idx.sort_by_key(|&i| metas[i].start_row);
        let m0 = &metas[idx[0]];
        let x_cols = read_1d_scaled(open_files[m0.file_idx].id, &format!("{}/x", m0.base), &format!("{}/x", m0.base))
            .map_err(|e| format!("{}: {e}", files[m0.file_idx].display()))?; // column coordinates (file convention)
        let ncols = m0.ncols;
        if ncols < 2 || m0.nrows < 2 {
            return Err(format!("{ch}: chunk too small"));
        }
        let mut dx = (x_cols[ncols - 1] - x_cols[0]) / (ncols - 1) as f64;
        let dy = (m0.y[m0.nrows - 1] - m0.y[0]) / (m0.nrows - 1) as f64;
        let mut x0 = x_cols[0];
        let y0 = m0.y[0];
        if flip_x {
            x0 = -x0;
            dx = -dx;
        }
        let min_start = m0.start_row;
        let mut total = 0usize;
        for &i in &idx {
            let m = &mut metas[i];
            if m.ncols != ncols {
                return Err(format!("{ch}: mismatched chunk widths"));
            }
            m.grid_row0 = (m.start_row - min_start) as usize;
            total = total.max(m.grid_row0 + m.nrows);
            let expect_y = y0 + m.grid_row0 as f64 * dy;
            if (m.y[0] - expect_y).abs() > 0.05 * dy.abs() {
                note!("warning: {ch}: chunk at row {} offset from expected y", m.start_row);
            }
        }
        // Crop to the rows/columns the output can sample (window + margin); full grid without a window.
        let (mut r_lo, mut r_hi, mut c_lo, mut c_hi) = (0usize, total, 0usize, ncols); // half-open
        if let Some(w) = &win {
            let pad = w.margin + 3.0 * dx.abs().max(dy.abs());
            let inside = |v: f64, lo: f64, hi: f64| !v.is_finite() || (v >= lo - pad && v <= hi + pad);
            let cols: Vec<usize> = (0..ncols).filter(|&c| w.any && inside(x_cols[c], w.xmin, w.xmax)).collect();
            let mut rows = (usize::MAX, 0usize);
            if w.any {
                for &i in &idx {
                    let m = &metas[i];
                    for r in 0..m.nrows {
                        if inside(m.y[r], w.ymin, w.ymax) {
                            rows = (rows.0.min(m.grid_row0 + r), rows.1.max(m.grid_row0 + r + 1));
                        }
                    }
                }
            }
            if cols.is_empty() || rows.0 == usize::MAX {
                (r_lo, r_hi, c_lo, c_hi) = (0, 0, 0, 0);
            } else {
                (r_lo, r_hi, c_lo, c_hi) = (rows.0, rows.1, cols[0], cols[cols.len() - 1] + 1);
            }
        }
        let (nr_c, nc_c) = (r_hi - r_lo, c_hi - c_lo);
        // Uninitialised allocation: every cell is written below (NaN for gaps between chunk files).
        let n = nr_c * nc_c;
        let mut raw: Vec<MaybeUninit<f32>> = Vec::with_capacity(n);
        unsafe { raw.set_len(n) };
        let mut covered = vec![false; total];
        for &i in &idx {
            covered[metas[i].grid_row0..metas[i].grid_row0 + metas[i].nrows].fill(true);
        }
        for r in r_lo..r_hi {
            if !covered[r] {
                raw[(r - r_lo) * nc_c..(r - r_lo + 1) * nc_c].fill(MaybeUninit::new(f32::NAN));
            }
        }
        let mut raw = std::mem::ManuallyDrop::new(raw);
        let data = unsafe { Vec::from_raw_parts(raw.as_mut_ptr() as *mut f32, raw.len(), raw.capacity()) };
        let mut g = Grid {
            ncols: nc_c,
            nrows: nr_c,
            x0: x0 + c_lo as f64 * dx,
            dx,
            y0: y0 + r_lo as f64 * dy,
            dy,
            data,
        };
        ptrs.push(SendPtr(g.data.as_mut_ptr()));
        crops.push((r_lo, r_hi, c_lo, c_hi));
        grids.push(g);
    }

    // Work items: one per HDF5 chunk (or per row block for contiguous datasets) that overlaps the
    // channel's cropped grid; chunks outside it are never read.
    let mut tasks: Vec<Task> = Vec::new();
    let mut n_outside = 0usize;
    for (i, m) in metas.iter().enumerate() {
        let tr = if m.chunked { m.cdims[0] as usize } else { ((4usize << 20) / m.ncols.max(1)).max(1) };
        let tc = if m.chunked { m.cdims[1] as usize } else { m.ncols };
        let (r_lo, r_hi, c_lo, c_hi) = crops[m.ch_idx];
        for r0 in (0..m.nrows).step_by(tr) {
            for c0 in (0..m.ncols).step_by(tc) {
                let (nr, nc) = (tr.min(m.nrows - r0), tc.min(m.ncols - c0));
                let g0 = m.grid_row0 + r0; // first global row of this chunk
                let (rs, re) = (r_lo.max(g0).saturating_sub(g0), r_hi.min(g0 + nr).saturating_sub(g0));
                let (cs, ce) = (c_lo.max(c0) - c0, c_hi.min(c0 + nc).saturating_sub(c0));
                if rs >= re || cs >= ce {
                    n_outside += 1;
                    continue;
                }
                tasks.push(Task { meta: i, r0, c0, nr, nc, rs, re, cs, ce, located: false, addr: 0, size: 0, mask: 0 });
            }
        }
    }
    tasks.sort_by(|a, b| (b.nr * b.nc).cmp(&(a.nr * a.nc))); // big first: better balance
    let t1 = Instant::now();
    st.meta_s = (t1 - t0).as_secs_f64();

    // ---------- phase 2: parallel fetch + decode ----------
    // Look up each needed chunk's file offset, size and filter mask once (cheap index lookups), so
    // the workers can read the stored bytes with pread(), without libhdf5 and without the lock.
    // (Chunks that could not be located are fetched with H5Dread_chunk under the lock.)
    #[allow(unused_mut)]
    let mut fds: Vec<Option<(fs::File, u64)>> = (0..files.len()).map(|_| None).collect();
    #[cfg(hdf5_direct)]
    {
        let mut want = vec![false; files.len()];
        for t in &tasks {
            if metas[t.meta].direct {
                want[metas[t.meta].file_idx] = true;
            }
        }
        for f in 0..files.len() {
            if !want[f] {
                continue;
            }
            // HDF5 addresses are relative to the base address (= user block size).
            let ub = unsafe {
                let fcpl = ffi::H5Fget_create_plist(open_files[f].id);
                if fcpl < 0 {
                    continue;
                }
                let mut ub: hsize_t = 0;
                let ok = ffi::H5Pget_userblock(fcpl, &mut ub) >= 0;
                ffi::H5Pclose(fcpl);
                if !ok {
                    continue;
                }
                ub
            };
            if let Ok(fh) = fs::File::open(&files[f]) {
                fds[f] = Some((fh, ub));
            }
        }
        for t in tasks.iter_mut() {
            let m = &metas[t.meta];
            let Some((_, ub)) = &fds[m.file_idx] else { continue };
            if !m.direct {
                continue;
            }
            let off = [t.r0 as hsize_t, t.c0 as hsize_t];
            let (mut mask, mut addr, mut size): (c_uint, u64, hsize_t) = (0, u64::MAX, 0);
            if unsafe { ffi::H5Dget_chunk_info_by_coord(m.ds.id, off.as_ptr(), &mut mask, &mut addr, &mut size) } < 0 {
                continue; // -> H5Dread_chunk
            }
            t.located = true;
            t.mask = mask;
            t.size = size;
            t.addr = if addr == u64::MAX || size == 0 { u64::MAX } else { addr + ub };
        }
    }
    let n_direct = AtomicUsize::new(0);
    let n_fallback = AtomicUsize::new(0);
    let n_bytes = AtomicU64::new(0);

    let result: Res<()> = tasks.par_iter().try_for_each_init(
        || (Vec::<u8>::new(), Vec::<u8>::new(), libdeflater::Decompressor::new()),
        |(buf_a, buf_b, inflater), t| -> Res<()> {
            let m = &metas[t.meta];
            let g = &grids[m.ch_idx];
            let gnc = g.ncols;
            let base = ptrs[m.ch_idx];
            let (r_lo, _, c_lo, _) = crops[m.ch_idx];
            let lut: &[f32] = m.lut.map(|i| luts[i].as_slice()).unwrap_or(&[]);
            let wn = t.ce - t.cs;
            // SAFETY: tasks write disjoint rectangles of the grid. `r` is a row of the chunk (rs..re).
            let out_row = |r: usize| unsafe {
                std::slice::from_raw_parts_mut(base.0.add((m.grid_row0 + t.r0 + r - r_lo) * gnc + t.c0 + t.cs - c_lo), wn)
            };
            let fill_nan = || (t.rs..t.re).for_each(|r| out_row(r).fill(f32::NAN));
            let chname = channels[m.ch_idx];
            let esz = m.kind.size();

            if m.direct {
                let full = (m.cdims[0] * m.cdims[1]) as usize * esz;
                let off = [t.r0 as hsize_t, t.c0 as hsize_t];
                let mut nbytes: hsize_t = 0;
                let mut mask: u32 = 0;
                if t.located {
                    if t.addr == u64::MAX {
                        fill_nan(); // never written -> fill value
                        n_direct.fetch_add(1, Ordering::Relaxed);
                        return Ok(());
                    }
                    nbytes = t.size;
                    mask = t.mask;
                    if buf_a.len() < nbytes as usize {
                        buf_a.resize(nbytes as usize, 0);
                    }
                    let fh = &fds[m.file_idx].as_ref().unwrap().0;
                    use std::os::unix::fs::FileExt;
                    fh.read_exact_at(&mut buf_a[..nbytes as usize], t.addr)
                        .map_err(|e| format!("{chname}: reading chunk failed: {e}"))?;
                } else {
                    let _lk = H5_LOCK.lock().unwrap();
                    h5_init();
                    let ok = unsafe { ffi::H5Dget_chunk_storage_size(m.ds.id, off.as_ptr(), &mut nbytes) } >= 0;
                    if !ok || nbytes == 0 {
                        drop(_lk);
                        fill_nan(); // never written -> fill value
                        n_direct.fetch_add(1, Ordering::Relaxed);
                        return Ok(());
                    }
                    if buf_a.len() < nbytes as usize {
                        buf_a.resize(nbytes as usize, 0);
                    }
                    let rc = unsafe { read_raw_chunk(m.ds.id, &off, &mut mask, &mut buf_a[..nbytes as usize]) };
                    if rc < 0 {
                        return Err(format!("{chname}: H5Dread_chunk failed"));
                    }
                }
                n_bytes.fetch_add(nbytes, Ordering::Relaxed);

                // Undo the filter pipeline in reverse order.
                let mut n = nbytes as usize;
                let mut in_a = true;
                for (fi, &f) in m.filters.iter().enumerate().rev() {
                    if mask & (1u32 << fi) != 0 {
                        continue; // filter skipped for this chunk
                    }
                    let (src, dst) = if in_a { (&*buf_a, &mut *buf_b) } else { (&*buf_b, &mut *buf_a) };
                    match f {
                        ffi::H5Z_FILTER_FLETCHER32 => {
                            if n < 4 {
                                return Err(format!("{chname}: fletcher32: short chunk"));
                            }
                            n -= 4;
                        }
                        ffi::H5Z_FILTER_DEFLATE => {
                            if dst.len() < full {
                                dst.resize(full, 0);
                            }
                            n = inflater
                                .zlib_decompress(&src[..n], &mut dst[..full])
                                .map_err(|e| format!("{chname}: inflate: {e:?}"))?;
                            in_a = !in_a;
                        }
                        ffi::H5Z_FILTER_SHUFFLE => {
                            if dst.len() < n {
                                dst.resize(n, 0);
                            }
                            unshuffle(&src[..n], esz, &mut dst[..n]);
                            in_a = !in_a;
                        }
                        _ => unreachable!(),
                    }
                }
                if n < full {
                    return Err(format!("{chname}: decoded chunk is smaller than expected"));
                }
                let cur: &[u8] = if in_a { buf_a } else { buf_b };
                let stride = m.cdims[1] as usize * esz;
                for r in t.rs..t.re {
                    let o = r * stride + t.cs * esz;
                    convert_span(m.kind, &cur[o..o + wn * esz], m.swap, lut, &m.cal, out_row(r));
                }
                n_direct.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }

            // Fallback: HDF5 decodes the needed part of this block into the native stored type.
            let hn = t.re - t.rs;
            let need = hn * wn * esz;
            if buf_a.len() < need {
                buf_a.resize(need, 0);
            }
            {
                let _lk = H5_LOCK.lock().unwrap();
                h5_init();
                let start = [(t.r0 + t.rs) as hsize_t, (t.c0 + t.cs) as hsize_t];
                let count = [hn as hsize_t, wn as hsize_t];
                unsafe {
                    ffi::H5Sselect_hyperslab(m.fspace.id, ffi::H5S_SELECT_SET, start.as_ptr(), std::ptr::null(), count.as_ptr(), std::ptr::null());
                    let ms = Hid::new(ffi::H5Screate_simple(2, count.as_ptr(), std::ptr::null()), ffi::H5Sclose, "memspace")?;
                    if ffi::H5Dread(m.ds.id, m.kind.native(), ms.id, m.fspace.id, ffi::H5P_DEFAULT, buf_a.as_mut_ptr() as *mut c_void) < 0 {
                        return Err(format!("{chname}: H5Dread failed"));
                    }
                }
            }
            let row = wn * esz;
            for k in 0..hn {
                convert_span(m.kind, &buf_a[k * row..(k + 1) * row], false, lut, &m.cal, out_row(t.rs + k));
            }
            n_fallback.fetch_add(1, Ordering::Relaxed);
            Ok(())
        },
    );
    result?;

    drop(metas); // close datasets before files
    drop(open_files);

    st.data_s = t1.elapsed().as_secs_f64();
    st.tasks = tasks.len() + n_outside;
    st.skipped = n_outside;
    st.direct = n_direct.into_inner();
    st.fallback = n_fallback.into_inner();
    st.raw_bytes = n_bytes.into_inner();
    let map = channels.iter().copied().zip(grids).collect();
    Ok((params, map, st))
}

fn describe_file(p: &Path) -> Res<String> {
    h5_init();
    let fid = unsafe { ffi::H5Fopen(cstr(&p.to_string_lossy()).as_ptr(), ffi::H5F_ACC_RDONLY, ffi::H5P_DEFAULT) };
    let file = Hid::new(fid, ffi::H5Fclose, "file").map_err(|_| format!("failed opening file: {}", p.display()))?;
    let pr = read_projection(file.id);
    let mut s = format!("projection: h={} a={} b={:.4} lon0={:.4}\n", pr.h, pr.a, pr.b, pr.lon0);
    let mut any = false;
    let names: Vec<String> = ALL_CHANNELS.iter().flat_map(|c| [c.to_string(), format!("{c}_hr")]).collect();
    for ch in &names {
        let path = format!("data/{ch}/measured/effective_radiance");
        if !h5_exists(file.id, &path) {
            continue;
        }
        any = true;
        let ds = open_ds(file.id, &path)?;
        let mut dims = [0 as hsize_t; 2];
        unsafe {
            let sp = Hid::new(ffi::H5Dget_space(ds.id), ffi::H5Sclose, &path)?;
            ffi::H5Sget_simple_extent_dims(sp.id, dims.as_mut_ptr(), std::ptr::null_mut());
        }
        s += &format!("  {:<7} shape=[{}, {}]", ch, dims[0], dims[1]);
        if let Some(sr) = scalar_f64(file.id, &format!("data/{ch}/measured/start_position_row")) {
            s += &format!(" start_position_row={}", sr as i64);
        }
        let l = inspect_layout(ds.id)?;
        s += &format!(" dtype={}", l.kind.name());
        s += &if l.chunked { format!(" chunks=[{}, {}]", l.cdims[0], l.cdims[1]) } else { " contiguous".into() };
        let fl: Vec<String> = l
            .filters
            .iter()
            .map(|(f, n)| match *f {
                ffi::H5Z_FILTER_DEFLATE => "deflate".into(),
                ffi::H5Z_FILTER_SHUFFLE => "shuffle".into(),
                ffi::H5Z_FILTER_FLETCHER32 => "fletcher32".into(),
                _ => format!("{f}:{n}"),
            })
            .collect();
        s += &format!(" filters=[{}] path={}\n", fl.join(","), if l.direct { "direct".into() } else { format!("fallback ({})", l.why_not) });
    }
    if !any {
        s += "  (no /data/<channel>/measured/effective_radiance found)\n";
    }
    Ok(s)
}

// ---------------------------------------------------------------------------
// Sun position, solar-zenith correction, day/night weight
// ---------------------------------------------------------------------------
/// Sun geometry for one instant: declination and Greenwich hour angle (sidereal time - right ascension), computed as
/// pyorbital does (and so satpy: its `sunz_corrected` and day/night blends): ~0.01 degree. The NOAA series used before differed
/// from it by up to 0.5 degree in zenith angle, which `1/cos(zenith)` turns into 10 % of a reflectance near the terminator.
#[derive(Clone, Copy, Debug)]
struct Sun {
    sin_decl: f64,
    cos_decl: f64,
    /// Greenwich mean sidereal time minus the sun's right ascension (radians).
    gha: f64,
}

/// Days since 1970-01-01 for a proleptic Gregorian date.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

impl Sun {
    /// `stamp` = "YYYYMMDDhhmmss" (UTC), shifted by `offset_s` seconds.
    fn at(stamp: &str, offset_s: f64) -> Option<Sun> {
        if !is_digits(stamp, 14) {
            return None;
        }
        let n = |a: usize, b: usize| stamp[a..b].parse::<i64>().ok();
        let (y, mo, d, hh, mi, ss) = (n(0, 4)?, n(4, 6)?, n(6, 8)?, n(8, 10)?, n(10, 12)?, n(12, 14)?);
        let secs = days_from_civil(y, mo, d) as f64 * 86400.0 + (hh * 3600 + mi * 60 + ss) as f64 + offset_s;
        // days since 2000-01-01 12:00 UTC, and in Julian centuries
        let days = (secs - (days_from_civil(2000, 1, 1) as f64 * 86400.0 + 43200.0)) / 86400.0;
        let jc = days / 36525.0;
        // Greenwich mean sidereal time (AIAA 2006-6753)
        let theta = 67310.54841 + jc * (876600.0 * 3600.0 + 8640184.812866 + jc * (0.093104 - jc * 6.2 * 10e-6));
        let gmst = deg2rad(theta / 240.0).rem_euclid(2.0 * PI);
        // ecliptic longitude of the sun
        let m = deg2rad(357.52910 + 35999.05030 * jc - 0.0001559 * jc * jc - 0.00000048 * jc * jc * jc);
        let l0 = 280.46645 + 36000.76983 * jc + 0.0003032 * jc * jc;
        let dl = (1.914600 - 0.004817 * jc - 0.000014 * jc * jc) * m.sin()
            + (0.019993 - 0.000101 * jc) * (2.0 * m).sin()
            + 0.000290 * (3.0 * m).sin();
        let eclon = deg2rad(l0 + dl);
        let eps = deg2rad(23.0 + 26.0 / 60.0 + 21.448 / 3600.0 - (46.8150 * jc + 0.00059 * jc * jc - 0.001813 * jc * jc * jc) / 3600.0);
        let (x, yy, z) = (eclon.cos(), eps.cos() * eclon.sin(), eps.sin() * eclon.sin());
        let r = (1.0 - z * z).sqrt();
        let decl = z.atan2(r);
        let ra = 2.0 * yy.atan2(x + r);
        Some(Sun { sin_decl: decl.sin(), cos_decl: decl.cos(), gha: gmst - ra })
    }
    /// Azimuth of the sun (degrees, 0..360) at a point, as pyorbital's `get_alt_az` (what satpy's angles use).
    fn azimuth(&self, lon: f64, lat: f64) -> f64 {
        let h = deg2rad(lon) + self.gha;
        let lat = deg2rad(lat);
        let az = (-h.sin()).atan2(lat.cos() * self.sin_decl / self.cos_decl - lat.sin() * h.cos());
        rad2deg(az).rem_euclid(360.0)
    }
    /// cos(hour angle) at a longitude.
    #[inline]
    fn cos_ha(&self, lon: f64) -> f64 {
        (deg2rad(lon) + self.gha).cos()
    }
    #[inline]
    fn cos_sza(&self, lon: f64, lat: f64) -> f64 {
        let (s, c) = deg2rad(lat).sin_cos();
        s * self.sin_decl + c * self.cos_decl * self.cos_ha(lon)
    }
}

/// Reflectance multiplier 1/cos(SZA), as satpy's `sunz_corrected`: full correction up to 88 degrees,
/// then fading out to 0 at 95 degrees (night).
#[inline]
fn sunz_factor(cos_z: f64) -> f32 {
    const LIMIT: f64 = 88.0;
    const MAX_SZA: f64 = 95.0;
    if !cos_z.is_finite() {
        return 0.0;
    }
    let limit_cos = deg2rad(LIMIT).cos();
    if cos_z > limit_cos {
        return (1.0 / cos_z) as f32;
    }
    let sza = cos_z.clamp(-1.0, 1.0).acos();
    let grad = (sza - deg2rad(LIMIT)) / (deg2rad(MAX_SZA) - deg2rad(LIMIT));
    let grad = (1.0 - (grad + 1.0).ln() / 2f64.ln()).max(0.0);
    (grad / limit_cos) as f32
}

// ---------------------------------------------------------------------------
// Rayleigh correction: satpy's `rayleigh_corrected` modifier (pyspectral, us-standard atmosphere, aerosol type rayleigh_only)
// ---------------------------------------------------------------------------
/// Pyspectral's table at the effective wavelength of FCI vis_04, vis_05 and vis_06 (444.3, 507.1, 635.6 nm), f32 little endian, reflectance
/// as a fraction: [band][sun zenith secant 1.00 + 0.25 i (96)][azimuth difference 10 i degrees (19)][satellite zenith secant 1.00 + 0.25 i (9)]
/// (research/experiments/make_rayleigh_table.py).
const RAYLEIGH_FCI: &[u8] = include_bytes!("rayleigh_fci.bin");
const RAY_NS: usize = 96;
const RAY_NA: usize = 19;
const RAY_NZ: usize = 9;

fn rayleigh_table() -> &'static Vec<f32> {
    static T: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    T.get_or_init(|| RAYLEIGH_FCI.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// The channels the correction applies to, and their band in the table.
fn rayleigh_band(ch: &str) -> Option<usize> {
    match ch {
        "vis_04" => Some(0),
        "vis_05" => Some(1),
        "vis_06" => Some(2),
        _ => None,
    }
}

/// Position on the WGS84 ellipsoid in km (x towards lon 0, as pyorbital's `observer_position` without the sidereal time).
fn ecef_km(lon_deg: f64, lat_deg: f64, alt_km: f64) -> [f64; 3] {
    const A: f64 = 6378.137;
    const F: f64 = 1.0 / 298.257223563;
    let (lon, lat) = (deg2rad(lon_deg), deg2rad(lat_deg));
    let (sl, cl) = lat.sin_cos();
    let c = 1.0 / (1.0 + F * (F - 2.0) * sl * sl).sqrt();
    let sq = c * (1.0 - F) * (1.0 - F);
    let achcp = (A * c + alt_km) * cl;
    [achcp * lon.cos(), achcp * lon.sin(), (A * sq + alt_km) * sl]
}

/// Azimuth (degrees from north, clockwise, 0..360) and zenith angle of the satellite seen from a point on the ground
/// (pyorbital's `get_observer_look`, which satpy's angles use). `sat` = ecef_km of the satellite.
fn sat_look(sat: &[f64; 3], lon_deg: f64, lat_deg: f64) -> (f64, f64) {
    let o = ecef_km(lon_deg, lat_deg, 0.0);
    let (rx, ry, rz) = (sat[0] - o[0], sat[1] - o[1], sat[2] - o[2]);
    let (lon, lat) = (deg2rad(lon_deg), deg2rad(lat_deg));
    let ((sin_lat, cos_lat), (sin_t, cos_t)) = (lat.sin_cos(), lon.sin_cos());
    let top_s = sin_lat * cos_t * rx + sin_lat * sin_t * ry - cos_lat * rz;
    let top_e = -sin_t * rx + cos_t * ry;
    let top_z = cos_lat * cos_t * rx + cos_lat * sin_t * ry + sin_lat * rz;
    let az = (-top_e).atan2(top_s) + PI;
    let rg = (rx * rx + ry * ry + rz * rz).sqrt();
    let el = (top_z / rg).min(1.0).asin();
    (rad2deg(az.rem_euclid(2.0 * PI)), 90.0 - rad2deg(el))
}

/// Rayleigh reflectance (percent) from the table for the sun and satellite zenith angles and the relative azimuth (all degrees), trilinear in
/// (sun secant, 180 - azimuth difference, satellite secant) like pyspectral (angles clipped to the table, NaN as 0).
fn rayleigh_reflectance(band: usize, sunz: f64, satz: f64, relazi: f64) -> f32 {
    let clip = |z: f64, secmax: f64| if z.is_finite() { z.clamp(0.0, rad2deg((1.0 / secmax).acos())) } else { 0.0 };
    let fs = ((1.0 / deg2rad(clip(sunz, 24.75)).cos()) - 1.0) / 0.25;
    let fz = ((1.0 / deg2rad(clip(satz, 3.0)).cos()) - 1.0) / 0.25;
    let fa = (180.0 - relazi) / 10.0;
    let split = |f: f64, n: usize| {
        let i = (f.floor().max(0.0) as usize).min(n - 2);
        (i, (f - i as f64) as f32)
    };
    let ((is, ws), (ia, wa), (iz, wz)) = (split(fs, RAY_NS), split(fa, RAY_NA), split(fz, RAY_NZ));
    let t = &rayleigh_table()[band * RAY_NS * RAY_NA * RAY_NZ..];
    let at = |a: usize, b: usize, c: usize| t[(a * RAY_NA + b) * RAY_NZ + c];
    let lerp = |a: f32, b: f32, w: f32| a * (1.0 - w) + b * w;
    let plane = |i: usize| {
        let row = |j: usize| lerp(at(i, j, iz), at(i, j, iz + 1), wz);
        lerp(row(ia), row(ia + 1), wa)
    };
    100.0 * lerp(plane(is), plane(is + 1), ws)
}

/// What satpy does with the table's value for a reflectance (percent) `v`, given the 0.64 um reflectance `red` (percent): relaxed where cloudy, clipped
/// to 0..100, and subtracted.
#[inline(always)]
fn rayleigh_correct(v: f32, ray: f32, red: f32) -> f32 {
    let r = if red < 20.0 { ray } else { (1.0 - (red - 20.0) / 80.0) * ray };
    v - r.clamp(0.0, 100.0)
}

/// Reflectance multiplier of satpy's `sunz_reduced` modifier (SunZenithReducer: limit 80, max_sza 90, strength 1.3): 1 up to 80 degrees,
/// falling to 0 at 90 degrees. Satpy's visible composites (cloud_type, true_color, ...) apply it after `sunz_corrected`.
#[inline]
fn sunz_reduction(cos_z: f64) -> f32 {
    const LIMIT: f64 = 80.0;
    const MAX_SZA: f64 = 90.0;
    const STRENGTH: f64 = 1.3;
    if !cos_z.is_finite() {
        return 0.0;
    }
    let sza = cos_z.clamp(-1.0, 1.0).acos().to_degrees();
    let r = ((sza - LIMIT) / (MAX_SZA - LIMIT)).clamp(0.0, 1.0);
    let r = 1.0 - (r + 1.0).log2();
    (r.powf(STRENGTH) / (r.powf(STRENGTH) + (1.0 - r).powf(STRENGTH))) as f32
}

/// Weight of the day composite: 1 for SZA <= lo, 0 for SZA >= hi, linear in cos(SZA) between.
#[inline]
fn day_weight(cos_z: f64, cos_lo: f64, cos_hi: f64) -> f64 {
    ((cos_z - cos_hi) / (cos_lo - cos_hi)).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Parallel renderer
// ---------------------------------------------------------------------------
/// One output product.
#[derive(Clone, Copy)]
enum Job {
    /// RGB composite.
    Rgb(&'static Recipe),
    /// Day composite blended into a night composite across the terminator.
    Blend(&'static Recipe, &'static Recipe),
    /// One calibrated channel as float32 (K or %).
    Channel(&'static str),
    /// A per-pixel formula of channels and the sun (SPECIALS).
    Special(&'static SpecialDef),
}
impl Job {
    fn name(&self) -> String {
        match self {
            Job::Rgb(r) => r.name.to_string(),
            Job::Blend(d, n) => format!("{}+{}", d.name, n.name),
            Job::Channel(c) => c.to_string(),
            Job::Special(d) => d.name.to_string(),
        }
    }
    fn channels(&self) -> Vec<&'static str> {
        match self {
            Job::Rgb(r) => r.channels(),
            Job::Blend(d, n) => {
                let mut v = d.channels();
                v.extend(n.channels().into_iter().filter(|c| !d.channels().contains(c)));
                v
            }
            Job::Channel(c) => vec![*c],
            Job::Special(d) => d.channels.to_vec(),
        }
    }
}

#[derive(Clone, Copy)]
struct RenderOpts {
    mode: Resample,
    /// Apply the solar-zenith correction to VIS/NIR reflectances.
    sunz: bool,
    /// With `sunz`: also satpy's `sunz_reduced` (sunz_reduction).
    reduce: bool,
    /// With `sunz`: satpy's `rayleigh_corrected` of vis_04, vis_05, vis_06 (after the sun correction, before `reduce`), for a satellite at
    /// (longitude, latitude in degrees, altitude in m).
    rayleigh: Option<[f64; 3]>,
    /// Day/night transition, SZA in degrees (fully day below .0, fully night above .1).
    twilight: (f64, f64),
}

enum Image {
    Rgba(Vec<u8>),
    Gray(Vec<f32>),
}

/// One product (kept for the unit tests; the CLI renders all products together with render_many).
#[cfg_attr(not(test), allow(dead_code))]
fn render(
    p: &Geos,
    out: &OutGrid,
    job: &Job,
    chans: &HashMap<&'static str, Grid>,
    o: &RenderOpts,
    sun: Option<&Sun>,
) -> Res<Image> {
    Ok(render_many(p, out, std::slice::from_ref(job), chans, o, sun, None)?.pop().unwrap())
}

// ---------------------------------------------------------------------------
// Fused renderer: all products of a slot in one pass
// ---------------------------------------------------------------------------
/// One colour component with its channels as indices into the plan's channel list.
#[derive(Clone, Copy)]
struct TermI {
    kind: u8, // 0 = Ch, 1 = Diff, 2 = Fn1, 3 = Green
    a: usize,
    b: usize,
    func: Func,
    min: f32,
    max: f32,
    ig: f32,
}

/// One pixel of a composite from the row's per-channel values (same arithmetic as `Resolved::eval_t`).
#[inline(always)]
fn eval_terms(t: &[TermI; 3], v: &[Vec<f32>], i: usize) -> Option<[u8; 3]> {
    let mut rgb = [0u8; 3];
    for (k, tt) in t.iter().enumerate() {
        let x = match tt.kind {
            0 => v[tt.a][i],
            1 => v[tt.a][i] - v[tt.b][i],
            3 => {
                let (va, vb) = (v[tt.a][i], v[tt.b][i]);
                if va.is_finite() && vb.is_finite() { eval_func(Func::TcGreen, va, vb) } else { f32::NAN }
            }
            _ => {
                let va = v[tt.a][i];
                if va.is_finite() { eval_func(tt.func, va, 0.0) } else { f32::NAN }
            }
        };
        if !x.is_finite() {
            return None;
        }
        rgb[k] = stretch_u8(x, tt.min, tt.max, tt.ig);
    }
    Some(rgb)
}

/// Per-thread row buffers: geometry, then source indices per distinct channel geometry, then
/// every channel's value. Every product is made from these, so the projection and the sampling
/// run once per output pixel instead of once per composite and channel use.
struct RowScratch {
    gx: Vec<f64>,
    gy: Vec<f64>,
    gc: Vec<f64>,
    vis: Vec<bool>,
    fac: Vec<f32>,
    /// sunz_reduced factor (1 unless `reduce`)
    facr: Vec<f32>,
    lon: Vec<f64>,
    lat: Vec<f64>,
    /// Rayleigh table value (percent) per table band (vis_04, vis_05, vis_06)
    ray: Vec<Vec<f32>>,
    red: Vec<f32>,
    idx: Vec<Vec<i64>>,
    wts: Vec<Vec<f64>>,
    val: Vec<Vec<f32>>,
}

/// Renders several products on the same grid in one pass; identical to rendering them one by one.
fn render_many(
    p: &Geos,
    out: &OutGrid,
    jobs: &[Job],
    chans: &HashMap<&'static str, Grid>,
    o: &RenderOpts,
    sun: Option<&Sun>,
    land: Option<&[u8]>,
) -> Res<Vec<Image>> {
    // ---- plan
    let mut names: Vec<&'static str> = Vec::new();
    let mut grid_of: Vec<()> = Vec::new(); // filled with the grids after planning
    let chan_index = |n: &'static str, names: &mut Vec<&'static str>, _g: &mut Vec<()>| -> Res<usize> {
        if let Some(k) = names.iter().position(|x| *x == n) {
            return Ok(k);
        }
        chans.get(n).ok_or_else(|| format!("channel not loaded: {n}"))?;
        names.push(n);
        Ok(names.len() - 1)
    };
    let resolve = |r: &Recipe, names: &mut Vec<&'static str>, grid_of: &mut Vec<()>| -> Res<[TermI; 3]> {
        let mut t = [TermI { kind: 0, a: 0, b: 0, func: Func::SnowBlue, min: 0.0, max: 0.0, ig: 1.0 }; 3];
        for (k, c) in r.comps.iter().enumerate() {
            let tt = &mut t[k];
            match c.e {
                Expr::Ch(a) => tt.a = chan_index(a, names, grid_of)?,
                Expr::Diff(a, b) => {
                    tt.kind = 1;
                    tt.a = chan_index(a, names, grid_of)?;
                    tt.b = chan_index(b, names, grid_of)?;
                }
                Expr::Func(Func::TcGreen, _) => {
                    tt.kind = 3;
                    tt.a = chan_index("vis_05", names, grid_of)?;
                    tt.b = chan_index("vis_08", names, grid_of)?;
                }
                Expr::Func(f, a) => {
                    tt.kind = 2;
                    tt.func = f;
                    tt.a = chan_index(a, names, grid_of)?;
                }
            }
            tt.min = c.min;
            tt.max = c.max;
            tt.ig = 1.0f32 / c.gamma;
        }
        Ok(t)
    };
    // (kind 0 = Rgb, 1 = Blend, 2 = Channel; day terms; night terms; channel)
    let mut plans: Vec<(u8, [TermI; 3], [TermI; 3], usize)> = Vec::new();
    let mut need_sun = o.sunz;
    let p_is_not_geos = out.proj != Proj::Geos;
    for job in jobs {
        plans.push(match job {
            Job::Rgb(r) => {
                let d = resolve(r, &mut names, &mut grid_of)?;
                (0, d, d, 0)
            }
            Job::Blend(d, n) => {
                need_sun = true;
                let d = resolve(d, &mut names, &mut grid_of)?;
                let n = resolve(n, &mut names, &mut grid_of)?;
                (1, d, n, 0)
            }
            Job::Special(def) if def.special == Special::GeoColor => {
                if !(o.sunz && o.reduce && o.rayleigh.is_some() && o.mode == Resample::Nearest) || p_is_not_geos {
                    return Err(format!("{}: needs --proj geos, --sunz-reduce, --rayleigh and nearest resampling", def.name));
                }
                if land.map_or(true, |m| m.len() != out.width * out.height) {
                    return Err(format!("{}: needs a land mask of the output's {} x {} pixels", def.name, out.height, out.width));
                }
                need_sun = true;
                // the six channels in the `a` and `b` fields, in the order of def.channels
                let mut d = [TermI { kind: 0, a: 0, b: 0, func: Func::SnowBlue, min: 0.0, max: 0.0, ig: 1.0 }; 3];
                for k in 0..3 {
                    d[k].a = chan_index(def.channels[2 * k], &mut names, &mut grid_of)?;
                    d[k].b = chan_index(def.channels[2 * k + 1], &mut names, &mut grid_of)?;
                }
                (4, d, d, 0)
            }
            Job::Special(def) => {
                if o.sunz {
                    return Err(format!("{}: --sunz / --sunz-reduce do not combine with it (it applies its own sun correction)", def.name));
                }
                need_sun = true;
                // the channels' indices go in the three `a` fields, in the order of def.channels (the last one repeats)
                let mut d = [TermI { kind: 0, a: 0, b: 0, func: Func::SnowBlue, min: 0.0, max: 0.0, ig: 1.0 }; 3];
                for k in 0..3 {
                    d[k].a = chan_index(def.channels[k.min(def.channels.len() - 1)], &mut names, &mut grid_of)?;
                }
                (3, d, d, if def.special == Special::DayNight { 0 } else { 1 })
            }
            Job::Channel(c) => {
                let k = chan_index(c, &mut names, &mut grid_of)?;
                let d = [TermI { kind: 0, a: 0, b: 0, func: Func::SnowBlue, min: 0.0, max: 0.0, ig: 1.0 }; 3];
                (2, d, d, k)
            }
        });
    }
    let need_sun = need_sun || o.rayleigh.is_some();
    let sun = if need_sun {
        Some(sun.ok_or("--sunz / --night need the slot time, which is read from the EUMETSAT file names")?)
    } else {
        None
    };
    let grid_of: Vec<&Grid> = names.iter().map(|n| &chans[n]).collect();
    // Channels with the same pixel grid share one index computation.
    let mut geoms: Vec<&Grid> = Vec::new();
    let geom_of: Vec<usize> = grid_of
        .iter()
        .map(|g| {
            geoms
                .iter()
                .position(|h| h.ncols == g.ncols && h.nrows == g.nrows && h.x0 == g.x0 && h.dx == g.dx && h.y0 == g.y0 && h.dy == g.dy)
                .unwrap_or_else(|| {
                    geoms.push(g);
                    geoms.len() - 1
                })
        })
        .collect();
    let refl: Vec<bool> = names.iter().map(|n| is_reflective(n)).collect();

    let (cos_lo, cos_hi) = (deg2rad(o.twilight.0).cos(), deg2rad(o.twilight.1).cos());
    let (w, h) = (out.width, out.height);
    let geos_out = out.proj == Proj::Geos;
    let sunz = o.sunz;
    let reduce = o.reduce;
    let rayleigh = o.rayleigh.is_some();
    let sat_xyz = o.rayleigh.map(|p| ecef_km(p[0], p[1], p[2] / 1000.0)).unwrap_or([0.0; 3]);
    // table band of every channel in the plan, and the plan's vis_06 (the reference of the relaxation)
    let ray_band: Vec<Option<usize>> = names.iter().map(|n| if rayleigh { rayleigh_band(n) } else { None }).collect();
    let k06 = names.iter().position(|n| *n == "vis_06");
    let mut ray_used = [false; 3];
    for b in ray_band.iter().flatten() {
        ray_used[*b] = true;
    }
    let bilinear = o.mode == Resample::Bilinear;
    let (cols, cos_ha): (Vec<ColTrig>, Vec<f64>) = if geos_out {
        (vec![], vec![])
    } else {
        (0..w)
            .into_par_iter()
            .map(|i| {
                let lon = out.lon_of_col(i);
                (p.col_trig(lon), sun.map_or(0.0, |s| s.cos_ha(lon)))
            })
            .unzip()
    };

    let mut imgs: Vec<Image> = plans
        .iter()
        .map(|pl| if pl.0 == 2 { Image::Gray(vec![f32::NAN; w * h]) } else { Image::Rgba(vec![0u8; w * h * 4]) })
        .collect();
    // Row j of every image is written by exactly one task.
    let bases: Vec<(SendPtr, *mut u8)> = imgs
        .iter_mut()
        .map(|im| match im {
            Image::Gray(v) => (SendPtr(v.as_mut_ptr()), std::ptr::null_mut()),
            Image::Rgba(v) => (SendPtr(std::ptr::null_mut()), v.as_mut_ptr()),
        })
        .collect();
    #[derive(Clone, Copy)]
    struct SendU8(*mut u8);
    unsafe impl Send for SendU8 {}
    unsafe impl Sync for SendU8 {}
    let bases: Vec<(SendPtr, SendU8)> = bases.into_iter().map(|(a, b)| (a, SendU8(b))).collect();

    let (nch, ng) = (names.len(), geoms.len());
    let new_scratch = || RowScratch {
        gx: vec![0.0; w],
        gy: vec![0.0; w],
        gc: vec![f64::NAN; w],
        vis: vec![false; w],
        fac: vec![1.0; w],
        facr: vec![1.0; w],
        lon: vec![f64::NAN; if rayleigh { w } else { 0 }],
        lat: vec![f64::NAN; if rayleigh { w } else { 0 }],
        ray: vec![vec![0.0; if rayleigh { w } else { 0 }]; 3],
        red: vec![0.0; if rayleigh { w } else { 0 }],
        idx: vec![vec![-1i64; if bilinear { 4 * w } else { w }]; ng],
        wts: if bilinear { vec![vec![0.0; 4 * w]; ng] } else { vec![] },
        val: vec![vec![0.0f32; w]; nch],
    };
    (0..h).into_par_iter().for_each_init(new_scratch, |s, j| {
        // 1. projection and sun
        if geos_out {
            let y = out.y_of_row(j);
            for i in 0..w {
                s.gx[i] = out.x_of_col(i);
                s.gy[i] = y;
                s.vis[i] = true;
            }
            if let Some(sn) = sun {
                for i in 0..w {
                    match p.scan_to_lonlat(s.gx[i], y) {
                        Some((lon, lat)) => {
                            s.gc[i] = sn.cos_sza(lon, lat);
                            if rayleigh {
                                s.lon[i] = lon;
                                s.lat[i] = lat;
                            }
                        }
                        None => s.vis[i] = false,
                    }
                }
            }
        } else {
            let lat = out.lat_of_row(j);
            let rt = p.row_trig(lat);
            for i in 0..w {
                match p.scan_from(&rt, &cols[i]) {
                    Some((sx, sy)) => {
                        s.gx[i] = sx;
                        s.gy[i] = sy;
                        s.vis[i] = true;
                    }
                    None => s.vis[i] = false,
                }
            }
            if let Some(sn) = sun {
                let (sin_lat, cos_lat) = deg2rad(lat).sin_cos();
                for i in 0..w {
                    s.gc[i] = sin_lat * sn.sin_decl + cos_lat * sn.cos_decl * cos_ha[i];
                }
                if rayleigh {
                    for i in 0..w {
                        s.lon[i] = out.lon_of_col(i);
                        s.lat[i] = lat;
                    }
                }
            }
        }
        if sunz {
            for i in 0..w {
                if s.vis[i] {
                    s.fac[i] = sunz_factor(s.gc[i]);
                    s.facr[i] = if reduce { sunz_reduction(s.gc[i]) } else { 1.0 };
                }
            }
        }
        if rayleigh {
            // the table's reflectance (percent) from the sun and satellite angles, for the bands the plan has
            let sn = sun.expect("the sun is needed for --rayleigh");
            for i in 0..w {
                if !s.vis[i] {
                    continue;
                }
                let (lon, lat) = (s.lon[i], s.lat[i]);
                let (sata, satz) = sat_look(&sat_xyz, lon, lat);
                let d = (sn.azimuth(lon, lat) - sata).abs();
                let rel = d.min(360.0 - d);
                let sunz_deg = rad2deg(s.gc[i].clamp(-1.0, 1.0).acos());
                for b in 0..3 {
                    if ray_used[b] {
                        s.ray[b][i] = rayleigh_reflectance(b, sunz_deg, satz, rel);
                    }
                }
            }
        }
        // 2. source positions, once per distinct geometry
        for (q, g) in geoms.iter().enumerate() {
            let ix = &mut s.idx[q];
            if !bilinear {
                for i in 0..w {
                    ix[i] = if s.vis[i] { g.nearest_index(s.gx[i], s.gy[i]) } else { -1 };
                }
            } else {
                let wt = &mut s.wts[q];
                for i in 0..w {
                    if s.vis[i] {
                        g.bilinear_taps(s.gx[i], s.gy[i], &mut ix[4 * i..4 * i + 4], &mut wt[4 * i..4 * i + 4]);
                    } else {
                        ix[4 * i..4 * i + 4].fill(-1);
                    }
                }
            }
        }
        // 3. channel values (solar-zenith corrected with --sunz)
        for k in 0..nch {
            let data = &grid_of[k].data;
            let ix = &s.idx[geom_of[k]];
            let v = &mut s.val[k];
            if !bilinear {
                for i in 0..w {
                    v[i] = if ix[i] < 0 { f32::NAN } else { data[ix[i] as usize] };
                }
            } else {
                let wt = &s.wts[geom_of[k]];
                for i in 0..w {
                    v[i] = Grid::bilinear_from_taps(data, &ix[4 * i..4 * i + 4], &wt[4 * i..4 * i + 4]);
                }
            }
            if sunz && refl[k] {
                for i in 0..w {
                    v[i] *= s.fac[i];
                }
            }
        }
        // 3b. Rayleigh correction of the sun-corrected reflectance, relaxed by the sun-corrected 0.64 um one; then satpy's sunz_reduced
        if rayleigh {
            if let Some(k6) = k06 {
                s.red.copy_from_slice(&s.val[k6]);
            }
            for k in 0..nch {
                if let Some(b) = ray_band[k] {
                    for i in 0..w {
                        s.val[k][i] = rayleigh_correct(s.val[k][i], s.ray[b][i], s.red[i]);
                    }
                }
            }
        }
        if reduce {
            for k in 0..nch {
                if refl[k] {
                    for i in 0..w {
                        s.val[k][i] *= s.facr[i];
                    }
                }
            }
        }
        // 4. products
        for (jb, pl) in plans.iter().enumerate() {
            if pl.0 == 2 {
                // SAFETY: row j belongs to this task only.
                let row = unsafe { std::slice::from_raw_parts_mut(bases[jb].0 .0.add(j * w), w) };
                let v = &s.val[pl.3];
                for i in 0..w {
                    if s.vis[i] {
                        row[i] = v[i];
                    }
                }
                continue;
            }
            let row = unsafe { std::slice::from_raw_parts_mut(bases[jb].1 .0.add(j * w * 4), w * 4) };
            let put = |row: &mut [u8], i: usize, c: [u8; 3]| row[4 * i..4 * i + 4].copy_from_slice(&[c[0], c[1], c[2], 255]);
            if pl.0 == 4 {
                let t = &pl.1;
                let (v04, v05, v06) = (&s.val[t[0].a], &s.val[t[0].b], &s.val[t[1].a]);
                let (v08, bt, bt38) = (&s.val[t[1].b], &s.val[t[2].a], &s.val[t[2].b]);
                let land = land.expect("checked in the plan");
                let red = grid_of[t[1].a];
                let ray6 = ray_band[t[1].a].expect("vis_06 has a Rayleigh table");
                // vis_06 of the pixel's 2 x 2 block, counted from the window's corner; the neighbours take this pixel's sun and
                // Rayleigh factors (500 m away)
                let ys = [out.y_of_row(j & !1), out.y_of_row((j | 1).min(h - 1))];
                for i in 0..w {
                    if !s.vis[i] {
                        continue;
                    }
                    let xs = [out.x_of_col(i & !1), out.x_of_col((i | 1).min(w - 1))];
                    let (mut sum, mut count) = (0.0f32, 0u32);
                    for &y in &ys {
                        for &x in &xs {
                            let q = red.nearest_index(x, y);
                            if q < 0 {
                                continue;
                            }
                            let raw = red.data[q as usize] * s.fac[i];
                            let v = rayleigh_correct(raw, s.ray[ray6][i], raw) * s.facr[i];
                            if v.is_finite() {
                                sum += v;
                                count += 1;
                            }
                        }
                    }
                    let mean06 = sum / count as f32;
                    put(row, i, eval_geo_color(v04[i], v05[i], v06[i], v08[i], mean06, bt[i], bt38[i], s.lat[i], s.gc[i], land[j * w + i] != 0));
                }
                continue;
            }
            if pl.0 == 3 {
                let (v0, v1, v2) = (&s.val[pl.1[0].a], &s.val[pl.1[1].a], &s.val[pl.1[2].a]);
                for i in 0..w {
                    if s.vis[i] {
                        let c = if pl.3 == 0 { eval_day_night(v0[i], v1[i], v2[i], s.gc[i]) } else { eval_ir_sandwich(v0[i], v1[i], s.gc[i]) };
                        if let Some(c) = c {
                            put(row, i, c);
                        }
                    }
                }
                continue;
            }
            if pl.0 == 0 {
                for i in 0..w {
                    if s.vis[i] {
                        if let Some(c) = eval_terms(&pl.1, &s.val, i) {
                            put(row, i, c);
                        }
                    }
                }
                continue;
            }
            for i in 0..w {
                if !s.vis[i] {
                    continue;
                }
                let wd = day_weight(s.gc[i], cos_lo, cos_hi);
                let c = if wd >= 1.0 {
                    eval_terms(&pl.1, &s.val, i)
                } else if wd <= 0.0 {
                    eval_terms(&pl.2, &s.val, i)
                } else {
                    match (eval_terms(&pl.1, &s.val, i), eval_terms(&pl.2, &s.val, i)) {
                        (Some(a), Some(b)) => {
                            let mix = |a: u8, b: u8| (wd * a as f64 + (1.0 - wd) * b as f64).round() as u8;
                            Some([mix(a[0], b[0]), mix(a[1], b[1]), mix(a[2], b[2])])
                        }
                        (a, b) => a.or(b),
                    }
                };
                if let Some(c) = c {
                    put(row, i, c);
                }
            }
        }
    });
    Ok(imgs)
}

// ---------------------------------------------------------------------------
// Output naming & writers (PNG + world file, GeoTIFF)
// ---------------------------------------------------------------------------
#[derive(Clone, Copy)]
enum CompressMode {
    Fast,
    Default,
    Best,
}

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Png,
    Tif,
}

fn format_timestamp(start: &Option<String>, fallback: &str) -> String {
    match start {
        Some(s) if s.len() == 14 => format!("{}T{}", &s[..8], &s[8..]),
        _ => fallback.to_string(),
    }
}

fn format_name(tpl: &str, seq: usize, seq_width: usize, comp: &str, ts: &str, b: &[f64; 4]) -> String {
    tpl.replace("{seq}", &format!("{seq:0seq_width$}"))
        .replace("{composite}", comp)
        .replace("{timestamp}", ts)
        .replace("{west}", &format!("{:.4}", b[0]))
        .replace("{south}", &format!("{:.4}", b[1]))
        .replace("{east}", &format!("{:.4}", b[2]))
        .replace("{north}", &format!("{:.4}", b[3]))
}

/// Georeferencing and provenance stored in every output (PNG tEXt / GeoTIFF GDAL metadata).
fn metadata(out: &OutGrid, composite: &str, slot: &str, units: Option<&str>) -> Vec<(String, String)> {
    let mut v = Vec::new();
    if out.proj != Proj::Geos {
        let b = out.bounds();
        v.push(("fcirgb:bounds".into(), format!("{:.6},{:.6},{:.6},{:.6}", b[0], b[1], b[2], b[3])));
    }
    v.push(("fcirgb:crs".into(), out.crs()));
    let e = out.extent();
    v.push(("fcirgb:extent".into(), format!("{:.6},{:.6},{:.6},{:.6}", e[0], e[1], e[2], e[3])));
    v.push(("fcirgb:version".into(), VERSION.into()));
    v.push(("fcirgb:composite".into(), composite.into()));
    v.push(("fcirgb:slot".into(), slot.into()));
    if let Some(u) = units {
        v.push(("fcirgb:units".into(), u.into()));
    }
    v
}

/// Very fast raw-deflate encoder for `--compress fast`: matches only against the previous pixel
/// (distance 4) or byte (distance 1), fixed Huffman codes, one block per strip. Lossless. A strip
/// that is not the last ends with an empty stored block (like Z_SYNC_FLUSH) so strips
/// concatenate into one valid stream.
struct FastDeflate {
    out: Vec<u8>,
    acc: u64,
    nb: u32,
}
struct FdTables {
    lit: [(u32, u32); 288],
    /// [distance 1, distance 4][length 3..=258] -> (bits, nbits)
    mat: [[(u32, u32); 259]; 2],
}
fn fd_tables() -> &'static FdTables {
    static T: std::sync::OnceLock<FdTables> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let rev = |v: u32, n: u32| (0..n).fold(0u32, |r, i| r | (((v >> i) & 1) << (n - 1 - i)));
        let mut lit = [(0u32, 0u32); 288];
        for i in 0..288u32 {
            let (code, n) = if i < 144 {
                (0x30 + i, 8)
            } else if i < 256 {
                (0x190 + (i - 144), 9)
            } else if i < 280 {
                (i - 256, 7)
            } else {
                (0xC0 + (i - 280), 8)
            };
            lit[i as usize] = (rev(code, n), n);
        }
        const BASE: [u32; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
        const EXT: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
        let mut mat = [[(0u32, 0u32); 259]; 2];
        for l in 3..=258u32 {
            let mut k = 28;
            while BASE[k] > l {
                k -= 1;
            }
            let (sb, sl) = lit[257 + k];
            let bits = sb | ((l - BASE[k]) << sl);
            let n = sl + EXT[k];
            mat[0][l as usize] = (bits, n + 5); // distance 1: code 0
            mat[1][l as usize] = (bits | (0x18 << n), n + 5); // distance 4: code 3, reversed
        }
        FdTables { lit, mat }
    })
}
impl FastDeflate {
    fn new(cap: usize) -> Self {
        FastDeflate { out: Vec::with_capacity(cap), acc: 0, nb: 0 }
    }
    #[inline(always)]
    fn put(&mut self, bits: u32, n: u32) {
        self.acc |= (bits as u64) << self.nb;
        self.nb += n;
        if self.nb >= 32 {
            self.out.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.nb -= 32;
        }
    }
    fn begin(&mut self, last: bool) {
        self.put(last as u32, 1);
        self.put(1, 2); // BTYPE=01 (fixed)
    }
    /// Encodes d; matches only within d.
    fn encode(&mut self, d: &[u8]) {
        let t = fd_tables();
        let n = d.len();
        let mut i = 0;
        while i < n {
            let c = d[i];
            let m4 = i >= 4 && d[i - 4] == c;
            let m1 = i >= 1 && d[i - 1] == c;
            if m4 || m1 {
                let lim = 258.min(n - i);
                let (mut l4, mut l1) = (0, 0);
                if m4 {
                    while l4 < lim && d[i + l4] == d[i + l4 - 4] {
                        l4 += 1;
                    }
                }
                if m1 && l4 < lim {
                    while l1 < lim && d[i + l1] == d[i + l1 - 1] {
                        l1 += 1;
                    }
                }
                let l = l4.max(l1);
                if l >= 3 {
                    let (b, nb) = t.mat[(l4 >= l1) as usize][l];
                    self.put(b, nb);
                    i += l;
                    continue;
                }
            }
            let (b, nb) = t.lit[c as usize];
            self.put(b, nb);
            i += 1;
        }
    }
    fn finish(mut self, last: bool) -> Vec<u8> {
        self.put(0, 7); // end of block (code 256)
        if !last {
            // empty stored block -> byte aligned
            self.put(0, 3);
            if self.nb % 8 != 0 {
                let pad = 8 - self.nb % 8;
                self.put(0, pad);
            }
            self.put(0x0000, 16);
            self.put(0xFFFF, 16);
        }
        while self.nb > 0 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.nb = self.nb.saturating_sub(8);
        }
        self.out
    }
}

/// PNG for `--compress fast`: unfiltered rows, the image data deflated in parallel strips (one
/// IDAT each) that form a single zlib stream.
fn write_png_fast(path: &Path, rgba: &[u8], out: &OutGrid, meta: &[(String, String)]) -> Res<()> {
    use std::io::Write;
    let (w, h) = (out.width, out.height);
    let row_bytes = w * 4;
    let line = row_bytes + 1;
    let workers = rayon::current_num_threads().max(1);
    let target = (h * line / (workers * 4)).clamp(256 << 10, 4 << 20);
    let rows_per = (target / line).max(1);
    let ns = h.div_ceil(rows_per);
    // (IDAT chunk body incl. type, adler32, raw length, crc)
    let pieces: Vec<(Vec<u8>, u32, u64, u32)> = (0..ns)
        .into_par_iter()
        .map(|si| {
            let (r0, r1) = (si * rows_per, ((si + 1) * rows_per).min(h));
            let last = si + 1 == ns;
            let raw_len = (r1 - r0) * line;
            let mut fd = FastDeflate::new(4 + raw_len + raw_len / 8 + 64);
            fd.out.extend_from_slice(b"IDAT");
            fd.begin(last);
            let mut ad = 1u32;
            for r in r0..r1 {
                let row = &rgba[r * row_bytes..(r + 1) * row_bytes];
                ad = adler32(ad, &[0]);
                ad = adler32(ad, row);
                fd.encode(&[0]);
                fd.encode(row);
            }
            let z = fd.finish(last);
            let crc = crc32(0, &z);
            (z, ad, raw_len as u64, crc)
        })
        .collect();
    let mut adler = 1u32;
    for p in &pieces {
        adler = adler32_combine(adler, p.1, p.2);
    }

    let f = fs::File::create(path).map_err(|x| format!("failed creating output PNG {}: {x}", path.display()))?;
    let mut wr = BufWriter::with_capacity(1 << 20, f);
    let io = |x: std::io::Error| format!("error writing PNG {}: {x}", path.display());
    let chunk = |wr: &mut BufWriter<fs::File>, typ: &[u8; 4], data: &[u8]| -> std::io::Result<()> {
        wr.write_all(&(data.len() as u32).to_be_bytes())?;
        wr.write_all(typ)?;
        wr.write_all(data)?;
        let crc = crc32(crc32(0, typ), data);
        wr.write_all(&crc.to_be_bytes())
    };
    wr.write_all(&[137, 80, 78, 71, 13, 10, 26, 10]).map_err(io)?;
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend((w as u32).to_be_bytes());
    ihdr.extend((h as u32).to_be_bytes());
    ihdr.extend([8, 6, 0, 0, 0]); // 8-bit RGBA
    chunk(&mut wr, b"IHDR", &ihdr).map_err(io)?;
    for (k, v) in meta {
        let mut t = k.as_bytes().to_vec();
        t.push(0);
        t.extend(v.as_bytes());
        chunk(&mut wr, b"tEXt", &t).map_err(io)?;
    }
    // zlib header as its own small IDAT, one IDAT per strip, then the Adler-32 trailer.
    chunk(&mut wr, b"IDAT", &[0x78, 0x01]).map_err(io)?;
    for (z, _, _, crc) in &pieces {
        wr.write_all(&((z.len() - 4) as u32).to_be_bytes()).map_err(io)?;
        wr.write_all(z).map_err(io)?;
        wr.write_all(&crc.to_be_bytes()).map_err(io)?;
    }
    chunk(&mut wr, b"IDAT", &adler.to_be_bytes()).map_err(io)?;
    chunk(&mut wr, b"IEND", &[]).map_err(io)?;
    wr.flush().map_err(io)
}

fn write_png(path: &Path, rgba: &[u8], out: &OutGrid, meta: &[(String, String)], cm: CompressMode) -> Res<()> {
    if matches!(cm, CompressMode::Fast) {
        return write_png_fast(path, rgba, out, meta);
    }
    let e = |x: png::EncodingError| format!("error writing PNG {}: {x}", path.display());
    let f = fs::File::create(path).map_err(|x| format!("failed creating output PNG {}: {x}", path.display()))?;
    let mut enc = png::Encoder::new(BufWriter::with_capacity(1 << 20, f), out.width as u32, out.height as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    match cm {
        CompressMode::Fast => {
            enc.set_compression(png::Compression::Fast);
            enc.set_filter(png::FilterType::NoFilter);
        }
        CompressMode::Default => enc.set_compression(png::Compression::Default),
        CompressMode::Best => enc.set_compression(png::Compression::Best),
    }
    for (k, v) in meta {
        enc.add_text_chunk(k.clone(), v.clone()).map_err(e)?;
    }
    let mut wr = enc.write_header().map_err(e)?;
    wr.write_image_data(rgba).map_err(e)?;
    wr.finish().map_err(e)
}

/// `x.pgw` world file plus `x.png.aux.xml` (GDAL/QGIS read CRS and geotransform from it).
fn write_world_files(path: &Path, out: &OutGrid) -> Res<()> {
    let gt = out.geotransform();
    let err = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    // World file: pixel size x, rotation, rotation, pixel size y (negative), centre of the top-left pixel.
    let wld = path.with_extension("pgw");
    let txt = format!("{}\n0\n0\n{}\n{}\n{}\n", gt[1], gt[5], gt[0] + gt[1] / 2.0, gt[3] + gt[5] / 2.0);
    fs::write(&wld, txt).map_err(|e| err(&wld, e))?;
    let aux = PathBuf::from(format!("{}.aux.xml", path.display()));
    let mapping = if out.proj == Proj::LatLon { "2,1" } else { "1,2" };
    let xml = format!(
        "<PAMDataset>\n  <SRS dataAxisToSRSAxisMapping=\"{mapping}\">{}</SRS>\n  <GeoTransform>{}, {}, {}, {}, {}, {}</GeoTransform>\n</PAMDataset>\n",
        xml_escape(&out.crs()),
        gt[0], gt[1], gt[2], gt[3], gt[4], gt[5]
    );
    fs::write(&aux, xml).map_err(|e| err(&aux, e))
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// GeoTIFF keys (directory, double params, ascii params) for the output CRS. The geostationary
/// encoding mirrors what GDAL writes (user-defined CRS + ESRI PE string), so GDAL/QGIS/rasterio
/// read it back as `+proj=geos ... sweep=y`.
fn geokeys(out: &OutGrid) -> (Vec<u16>, Vec<f64>, String) {
    let mut keys: Vec<[u16; 4]> = Vec::new();
    let mut dbl: Vec<f64> = Vec::new();
    let mut asc = String::new();
    let mut ascii = |keys: &mut Vec<[u16; 4]>, key: u16, s: &str| {
        keys.push([key, 34737, (s.len() + 1) as u16, asc.len() as u16]);
        asc.push_str(s);
        asc.push('|');
    };
    // GTModelType: projected / geographic / user-defined (GDAL only parses the ESRI PE string then)
    keys.push([1024, 0, 1, match out.proj { Proj::Merc => 1, Proj::LatLon => 2, Proj::Geos => 32767 }]);
    keys.push([1025, 0, 1, 1]); // GTRasterType: PixelIsArea
    match out.proj {
        Proj::Merc => keys.push([3072, 0, 1, 3857]),
        Proj::LatLon => keys.push([2048, 0, 1, 4326]),
        Proj::Geos => {
            let g = &out.geos;
            let rf = if g.a != g.b { g.a / (g.a - g.b) } else { 0.0 };
            ascii(&mut keys, 1026, "Geostationary satellite view");
            keys.push([2048, 0, 1, 32767]);
            ascii(&mut keys, 2049, "GCS Name = unknown|Datum = unknown|Ellipsoid = unknown|Primem = Greenwich|");
            keys.push([2050, 0, 1, 32767]);
            keys.push([2054, 0, 1, 9102]);
            keys.push([2056, 0, 1, 32767]);
            for (key, v) in [(2057u16, g.a), (2059, rf), (2061, 0.0)] {
                keys.push([key, 34736, 1, dbl.len() as u16]);
                dbl.push(v);
            }
            let pe = format!(
                "ESRI PE String = PROJCS[\"Geostationary\",GEOGCS[\"GCS_unknown\",DATUM[\"D_unknown\",SPHEROID[\"unknown\",{},{}]],\
PRIMEM[\"Greenwich\",0.0],UNIT[\"Degree\",0.0174532925199433]],PROJECTION[\"Geostationary_Satellite\"],\
PARAMETER[\"False_Easting\",0.0],PARAMETER[\"False_Northing\",0.0],PARAMETER[\"Longitude_Of_Center\",{}],\
PARAMETER[\"Height\",{}],PARAMETER[\"Option\",0.0],UNIT[\"Meter\",1.0]]",
                g.a, rf, g.lon0, g.h
            );
            ascii(&mut keys, 3073, &pe);
            keys.push([3076, 0, 1, 9001]);
        }
    }
    keys.sort_by_key(|k| k[0]);
    let mut dir = vec![1u16, 1, 0, keys.len() as u16];
    dir.extend(keys.iter().flatten());
    (dir, dbl, asc)
}

/// Minimal little-endian GeoTIFF writer: strips compressed with deflate in parallel,
/// RGBA uint8 (horizontal predictor) or one float32 band (NaN = nodata).
fn write_geotiff(path: &Path, img: &Image, out: &OutGrid, meta: &[(String, String)], cm: CompressMode) -> Res<()> {
    struct Tag {
        code: u16,
        typ: u16,
        count: u32,
        data: Vec<u8>,
    }
    let short = |code, v: &[u16]| Tag { code, typ: 3, count: v.len() as u32, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let long = |code, v: &[u32]| Tag { code, typ: 4, count: v.len() as u32, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let double = |code, v: &[f64]| Tag { code, typ: 12, count: v.len() as u32, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let ascii = |code, s: &str| {
        let mut d = s.as_bytes().to_vec();
        d.push(0);
        Tag { code, typ: 2, count: d.len() as u32, data: d }
    };

    let (w, h) = (out.width, out.height);
    let (spp, rgba) = match img {
        Image::Rgba(_) => (4usize, true),
        Image::Gray(_) => (1usize, false),
    };
    let row_bytes = w * 4; // 4 x u8 or 1 x f32
    let rps = ((256 * 1024) / row_bytes).clamp(1, h);
    let nstrips = h.div_ceil(rps);
    let level = match cm {
        CompressMode::Fast => 1,
        CompressMode::Default => 6,
        CompressMode::Best => 12,
    };
    let lvl = libdeflater::CompressionLvl::new(level).map_err(|_| "bad compression level")?;
    let strips: Vec<Vec<u8>> = (0..nstrips)
        .into_par_iter()
        .map(|s| {
            let (r0, r1) = (s * rps, ((s + 1) * rps).min(h));
            let mut raw: Vec<u8> = match img {
                Image::Rgba(v) => v[r0 * row_bytes..r1 * row_bytes].to_vec(),
                Image::Gray(v) => v[r0 * w..r1 * w].iter().flat_map(|x| x.to_le_bytes()).collect(),
            };
            if rgba {
                // Predictor 2: per-sample horizontal differences.
                for row in raw.chunks_exact_mut(row_bytes) {
                    for k in (4..row_bytes).rev() {
                        row[k] = row[k].wrapping_sub(row[k - 4]);
                    }
                }
            }
            let mut c = libdeflater::Compressor::new(lvl);
            let mut z = vec![0u8; c.zlib_compress_bound(raw.len())];
            let n = c.zlib_compress(&raw, &mut z).expect("deflate");
            z.truncate(n);
            z
        })
        .collect();

    let data_len: u64 = strips.iter().map(|s| s.len() as u64).sum();
    if data_len > u32::MAX as u64 / 2 {
        return Err("GeoTIFF would exceed 2 GB (BigTIFF not supported); use a larger --res or a smaller --bbox".into());
    }
    let mut offsets = Vec::with_capacity(nstrips);
    let mut pos = 8u32;
    for s in &strips {
        offsets.push(pos);
        pos += s.len() as u32;
    }
    let counts: Vec<u32> = strips.iter().map(|s| s.len() as u32).collect();

    let gt = out.geotransform();
    let (dir, dbl, asc) = geokeys(out);
    let mut gdal_md = String::from("<GDALMetadata>\n");
    for (k, v) in meta {
        // GDAL treats ':' as a key/value separator, so GeoTIFF keys use '_' (fcirgb_bounds, ...).
        gdal_md += &format!("  <Item name=\"{}\">{}</Item>\n", xml_escape(&k.replace(':', "_")), xml_escape(v));
    }
    gdal_md += "</GDALMetadata>";

    let mut tags = vec![
        long(256, &[w as u32]),
        long(257, &[h as u32]),
        short(258, &vec![if rgba { 8 } else { 32 }; spp]),
        short(259, &[8]),                       // deflate
        short(262, &[if rgba { 2 } else { 1 }]), // RGB / BlackIsZero
        long(273, &offsets),
        short(277, &[spp as u16]),
        long(278, &[rps as u32]),
        long(279, &counts),
        short(284, &[1]),
        ascii(305, &format!("fcirgb {VERSION}")),
        short(317, &[if rgba { 2 } else { 1 }]),
        short(339, &vec![if rgba { 1 } else { 3 }; spp]), // uint / IEEE float
        double(33550, &[gt[1], -gt[5], 0.0]),
        double(33922, &[0.0, 0.0, 0.0, gt[0], gt[3], 0.0]),
        short(34735, &dir),
        ascii(42112, &gdal_md),
    ];
    if rgba {
        tags.push(short(338, &[2])); // ExtraSamples: unassociated alpha
    } else {
        tags.push(ascii(42113, "nan"));
    }
    if !dbl.is_empty() {
        tags.push(double(34736, &dbl));
    }
    if !asc.is_empty() {
        let mut t = ascii(34737, &asc);
        t.count = asc.len() as u32 + 1;
        tags.push(t);
    }
    tags.sort_by_key(|t| t.code);

    // Layout: header | strips | IFD | out-of-line tag values.
    let ifd_off = (pos + 1) & !1;
    let ifd_len = 2 + 12 * tags.len() as u32 + 4;
    let mut extra: Vec<u8> = Vec::new();
    let mut ifd: Vec<u8> = (tags.len() as u16).to_le_bytes().to_vec();
    for t in &tags {
        ifd.extend(t.code.to_le_bytes());
        ifd.extend(t.typ.to_le_bytes());
        ifd.extend(t.count.to_le_bytes());
        if t.data.len() <= 4 {
            let mut v = t.data.clone();
            v.resize(4, 0);
            ifd.extend(v);
        } else {
            ifd.extend((ifd_off + ifd_len + extra.len() as u32).to_le_bytes());
            extra.extend(&t.data);
            if extra.len() % 2 == 1 {
                extra.push(0);
            }
        }
    }
    ifd.extend(0u32.to_le_bytes());

    let f = fs::File::create(path).map_err(|e| format!("failed creating {}: {e}", path.display()))?;
    let mut wr = BufWriter::with_capacity(1 << 20, f);
    let io = |e: std::io::Error| format!("error writing {}: {e}", path.display());
    use std::io::Write;
    wr.write_all(b"II\x2a\x00").map_err(io)?;
    wr.write_all(&ifd_off.to_le_bytes()).map_err(io)?;
    for s in &strips {
        wr.write_all(s).map_err(io)?;
    }
    if ifd_off > pos {
        wr.write_all(&[0]).map_err(io)?;
    }
    wr.write_all(&ifd).map_err(io)?;
    wr.write_all(&extra).map_err(io)?;
    wr.flush().map_err(io)
}

// ---------------------------------------------------------------------------
// Overlays: coastlines, borders, lat/lon grid, custom lines, text label
// ---------------------------------------------------------------------------
/// A polyline in lon/lat degrees.
type Polyline = Vec<(f64, f64)>;

// Natural Earth (public domain) 1:50m and 1:10m, see data/README.md.
static COAST_50M: &[u8] = include_bytes!("../data/coastlines_50m.bin");
static COAST_10M: &[u8] = include_bytes!("../data/coastlines_10m.bin");
static BORDERS_50M: &[u8] = include_bytes!("../data/borders_50m.bin");
static BORDERS_10M: &[u8] = include_bytes!("../data/borders_10m.bin");

/// Decodes the compact overlay format written by tools/make_overlay_data.py.
fn decode_fcov(blob: &[u8]) -> Res<Vec<Polyline>> {
    if blob.len() < 8 || &blob[..4] != b"FCOV" {
        return Err("bad overlay data".into());
    }
    let n = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
    let mut body = vec![0u8; n];
    libdeflater::Decompressor::new().zlib_decompress(&blob[8..], &mut body).map_err(|e| format!("overlay data: {e:?}"))?;
    if body.len() < 4 {
        return Err("overlay data truncated".into());
    }
    let nlines = u32::from_le_bytes(body[..4].try_into().unwrap()) as usize;
    let mut p = 4usize;
    let mut varint = || -> Res<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = *body.get(p).ok_or("overlay data truncated")?;
            p += 1;
            v |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err("bad varint in overlay data".into())
    };
    let unzz = |v: u64| ((v >> 1) as i64) ^ -((v & 1) as i64);
    let mut lines = Vec::with_capacity(nlines);
    for _ in 0..nlines {
        let npts = varint()? as usize;
        let (mut x, mut y) = (0i64, 0i64);
        let mut line = Vec::with_capacity(npts);
        for _ in 0..npts {
            x += unzz(varint()?);
            y += unzz(varint()?);
            line.push((x as f64 * 1e-5, y as f64 * 1e-5));
        }
        lines.push(line);
    }
    Ok(lines)
}

/// Lines and polygon rings of a GeoJSON file (FeatureCollection, Feature or bare geometry).
fn load_geojson_lines(path: &Path) -> Res<Vec<Polyline>> {
    let txt = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| format!("{}: {e}", path.display()))?;
    fn pts(c: &serde_json::Value) -> Polyline {
        c.as_array()
            .map(|a| a.iter().filter_map(|p| Some((p.get(0)?.as_f64()?, p.get(1)?.as_f64()?))).collect())
            .unwrap_or_default()
    }
    fn geom(g: &serde_json::Value, out: &mut Vec<Polyline>) {
        let c = &g["coordinates"];
        let arr = |c: &serde_json::Value| c.as_array().cloned().unwrap_or_default();
        match g["type"].as_str() {
            Some("LineString") => out.push(pts(c)),
            Some("MultiLineString") | Some("Polygon") => out.extend(arr(c).iter().map(pts)),
            Some("MultiPolygon") => out.extend(arr(c).iter().flat_map(arr).map(|r| pts(&r))),
            Some("GeometryCollection") => arr(&g["geometries"]).iter().for_each(|x| geom(x, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    match v["type"].as_str() {
        Some("FeatureCollection") => v["features"].as_array().into_iter().flatten().for_each(|f| geom(&f["geometry"], &mut out)),
        Some("Feature") => geom(&v["geometry"], &mut out),
        _ => geom(&v, &mut out),
    }
    out.retain(|l| l.len() >= 2);
    if out.is_empty() {
        return Err(format!("{}: no lines or polygons found", path.display()));
    }
    Ok(out)
}

/// Meridians and parallels every `step` degrees, densified to 0.5 degree.
fn grid_lines(step: f64) -> Vec<Polyline> {
    let mut v = Vec::new();
    let dense = |a: f64, b: f64| -> Vec<f64> {
        let n = ((b - a) / 0.5).ceil() as usize;
        (0..=n).map(|k| a + (b - a) * k as f64 / n as f64).collect()
    };
    let mut lon = -180.0;
    while lon <= 180.0 + 1e-9 {
        v.push(dense(-89.0, 89.0).into_iter().map(|lat| (lon, lat)).collect());
        lon += step;
    }
    let mut lat = -90.0 + step;
    while lat < 90.0 - 1e-9 {
        v.push(dense(-180.0, 180.0).into_iter().map(|lo| (lo, lat)).collect());
        lat += step;
    }
    v
}

fn parse_color(s: &str) -> Res<[u8; 4]> {
    let t = s.trim().to_ascii_lowercase();
    let named = match t.as_str() {
        "white" => Some([255, 255, 255, 255]),
        "black" => Some([0, 0, 0, 255]),
        "yellow" => Some([255, 255, 0, 255]),
        "red" => Some([255, 0, 0, 255]),
        "green" => Some([0, 200, 0, 255]),
        "blue" => Some([0, 90, 255, 255]),
        "cyan" => Some([0, 255, 255, 255]),
        "magenta" => Some([255, 0, 255, 255]),
        "orange" => Some([255, 150, 0, 255]),
        "gray" | "grey" => Some([160, 160, 160, 255]),
        _ => None,
    };
    if let Some(c) = named {
        return Ok(c);
    }
    let h = t.strip_prefix('#').unwrap_or(&t);
    let byte = |i: usize| u8::from_str_radix(&h[i..i + 2], 16);
    match h.len() {
        6 | 8 if h.bytes().all(|b| b.is_ascii_hexdigit()) => Ok([
            byte(0).unwrap(),
            byte(2).unwrap(),
            byte(4).unwrap(),
            if h.len() == 8 { byte(6).unwrap() } else { 255 },
        ]),
        _ => Err(format!("bad colour {s:?}: use a name (yellow, white, ...) or #RRGGBB / #RRGGBBAA")),
    }
}

struct LineLayer {
    lines: std::sync::Arc<Vec<Polyline>>,
    color: [u8; 4],
    width: f64,
}

/// Everything drawn on top of an RGB image.
#[derive(Default)]
struct Overlay {
    layers: Vec<LineLayer>,
    /// Label template ({composite}, {time}, {timestamp}).
    label: Option<String>,
    label_color: [u8; 4],
}

/// Continuous pixel coordinates (x right, y down; pixel centres at k + 0.5) of a lon/lat point.
fn to_pixel(out: &OutGrid, lon: f64, lat: f64) -> Option<(f64, f64)> {
    let (x, y) = match out.proj {
        Proj::Merc => {
            if lat.abs() > MAX_MERC_LAT {
                return None;
            }
            (lon_to_x(lon), lat_to_y(lat))
        }
        Proj::LatLon => (lon, lat),
        Proj::Geos => out.geos.lonlat_to_scan(lon, lat)?,
    };
    Some(((x - out.x_min) / out.res_x, (out.y_max - y) / out.res_y))
}

/// Rasterises polylines into an anti-aliased coverage mask (max-combined, so joints don't darken).
fn rasterize(cov: &mut [u8], w: usize, h: usize, out: &OutGrid, lines: &[Polyline], width: f64) {
    let hw = width / 2.0;
    let (wf, hf) = (w as f64, h as f64);
    let mut seg = |x0: f64, y0: f64, x1: f64, y1: f64| {
        let pad = hw + 1.0;
        if (x0 < -pad && x1 < -pad) || (y0 < -pad && y1 < -pad) || (x0 > wf + pad && x1 > wf + pad) || (y0 > hf + pad && y1 > hf + pad) {
            return;
        }
        let (dx, dy) = (x1 - x0, y1 - y0);
        let l2 = dx * dx + dy * dy;
        if l2 > (wf + hf) * (wf + hf) * 4.0 {
            return; // projection artefact (e.g. a jump across the map); never a real coastline segment
        }
        let ix0 = (x0.min(x1) - pad).floor().max(0.0) as usize;
        let ix1 = ((x0.max(x1) + pad).ceil().max(0.0) as usize).min(w);
        let iy0 = (y0.min(y1) - pad).floor().max(0.0) as usize;
        let iy1 = ((y0.max(y1) + pad).ceil().max(0.0) as usize).min(h);
        for j in iy0..iy1 {
            let py = j as f64 + 0.5;
            for i in ix0..ix1 {
                let px = i as f64 + 0.5;
                let t = if l2 > 0.0 { (((px - x0) * dx + (py - y0) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
                let (ex, ey) = (px - (x0 + t * dx), py - (y0 + t * dy));
                let d = (ex * ex + ey * ey).sqrt();
                let c = (hw + 0.5 - d).clamp(0.0, 1.0);
                if c > 0.0 {
                    let v = (c * 255.0).round() as u8;
                    let k = j * w + i;
                    if v > cov[k] {
                        cov[k] = v;
                    }
                }
            }
        }
    };
    for line in lines {
        let mut prev: Option<(f64, f64, f64)> = None; // x, y, lon
        for &(lon, lat) in line {
            let p = to_pixel(out, lon, lat);
            if let (Some((px, py, plon)), Some((x, y))) = (prev, p) {
                if (lon - plon).abs() <= 180.0 {
                    seg(px, py, x, y);
                }
            }
            prev = p.map(|(x, y)| (x, y, lon));
        }
    }
}

/// Alpha-composites `color` through the coverage mask onto an RGBA image.
fn composite(rgba: &mut [u8], cov: &[u8], color: [u8; 4]) {
    let ca = color[3] as f32 / 255.0;
    rgba.par_chunks_mut(4).zip(cov.par_iter()).for_each(|(px, &c)| {
        if c == 0 {
            return;
        }
        let a = c as f32 / 255.0 * ca;
        for k in 0..3 {
            px[k] = (px[k] as f32 * (1.0 - a) + color[k] as f32 * a).round() as u8;
        }
        px[3] = (a * 255.0 + px[3] as f32 * (1.0 - a)).round() as u8;
    });
}

/// Text in an 8x8 bitmap font on a dark box, bottom-left; scaled with the image size.
/// Text in an 8x8 bitmap font on a dark box, bottom-left (lifted a little); '\n' starts a new line.
fn draw_label(rgba: &mut [u8], w: usize, h: usize, text: &str, color: [u8; 4]) {
    let s = ((w.min(h) as f64) / 500.0).round().max(1.0) as usize; // pixel scale of the font
    let pad = 3 * s;
    let gap = 2 * s; // space between lines
    let lift = 6 * s; // extra distance from the bottom edge
    let max_chars = (w.saturating_sub(4 * pad) / (8 * s)).max(1);
    let lines: Vec<Vec<char>> = text
        .replace("\\n", "\n") // also accept a typed \n from the shell
        .split('\n')
        .map(|l| l.chars().take(max_chars).collect())
        .collect();
    let n_lines = lines.len();
    let bh = n_lines * 8 * s + (n_lines - 1) * gap + 2 * pad;
    if bh + pad + lift > h {
        return;
    }
    let (bx, by) = (pad, h - pad - lift - bh);

    for (li, line) in lines.iter().enumerate() {
        let y0 = by + pad + li * (8 * s + gap);
        for (n, ch) in line.iter().enumerate() {
            let code = if (*ch as u32) < 128 { *ch as usize } else { b'?' as usize };
            let glyph = font8x8::legacy::BASIC_LEGACY[code];
            for (gy, row) in glyph.iter().enumerate() {
                for gx in 0..8 {
                    if row & (1 << gx) == 0 {
                        continue;
                    }
                    for sy in 0..s {
                        for sx in 0..s {
                            let (i, j) = (bx + pad + (n * 8 + gx) * s + sx, y0 + gy * s + sy);
                            if i < w {
                                rgba[(j * w + i) * 4..(j * w + i) * 4 + 4]
                                     .copy_from_slice(&color);
                            }
                        }
                    }
                }
            }
        }
    }
}

impl Overlay {
    fn is_empty(&self) -> bool {
        self.layers.is_empty() && self.label.is_none()
    }
    fn draw(&self, rgba: &mut [u8], out: &OutGrid, composite_name: &str, ts: &str, time: &str) {
        let (w, h) = (out.width, out.height);
        let mut cov = vec![0u8; w * h];
        for layer in &self.layers {
            cov.fill(0);
            rasterize(&mut cov, w, h, out, &layer.lines, layer.width);
            composite(rgba, &cov, layer.color);
        }
        if let Some(t) = &self.label {
            let text = t.replace("{composite}", composite_name).replace("{time}", time).replace("{timestamp}", ts);
            draw_label(rgba, w, h, &text, self.label_color);
        }
    }
}

/// "YYYYMMDDhhmmss" -> "YYYY-MM-DD hh:mm UTC".
fn pretty_time(stamp: &Option<String>) -> String {
    match stamp {
        Some(s) if is_digits(s, 14) => format!("{}-{}-{}\n{}:{} UTC", &s[..4], &s[4..6], &s[6..8], &s[8..10], &s[10..12]),
        _ => "unknown time".into(),
    }
}

// ---------------------------------------------------------------------------
// Animation (--gif / --mp4): one file per composite, frames streamed slot by slot
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, PartialEq)]
enum AnimKind {
    Gif,
    Mp4,
}

enum Sink {
    /// GIF frames are quantised and written on a background thread while the next slot is read.
    Gif(std::sync::mpsc::SyncSender<Vec<u8>>, std::thread::JoinHandle<Res<()>>),
    Mp4(std::process::Child),
}

struct Anim {
    kind: AnimKind,
    path: PathBuf,
    fps: f64,
    size: Option<(usize, usize)>,
    sink: Option<Sink>,
    frames: usize,
}

impl Anim {
    fn push(&mut self, rgba: &[u8], w: usize, h: usize) -> Res<()> {
        if let Some(s) = self.size {
            if s != (w, h) {
                return Err(format!("{}: frame size changed from {}x{} to {w}x{h}", self.path.display(), s.0, s.1));
            }
        }
        if self.sink.is_none() {
            self.size = Some((w, h));
            self.sink = Some(match self.kind {
                AnimKind::Gif => {
                    if w > u16::MAX as usize || h > u16::MAX as usize {
                        return Err("GIF frames are limited to 65535 px per side".into());
                    }
                    let f = fs::File::create(&self.path).map_err(|e| format!("{}: {e}", self.path.display()))?;
                    let delay = (100.0 / self.fps).round().max(1.0) as u16;
                    let path = self.path.clone();
                    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(1);
                    let th = std::thread::spawn(move || -> Res<()> {
                        let e = |x: gif::EncodingError| format!("{}: {x}", path.display());
                        let mut enc = gif::Encoder::new(BufWriter::new(f), w as u16, h as u16, &[]).map_err(e)?;
                        enc.set_repeat(gif::Repeat::Infinite).map_err(e)?;
                        for mut buf in rx {
                            let mut fr = gif::Frame::from_rgba_speed(w as u16, h as u16, &mut buf, 10);
                            fr.delay = delay;
                            fr.dispose = gif::DisposalMethod::Background;
                            enc.write_frame(&fr).map_err(e)?;
                        }
                        Ok(())
                    });
                    Sink::Gif(tx, th)
                }
                AnimKind::Mp4 => {
                    let child = std::process::Command::new("ffmpeg")
                        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba"])
                        .args(["-s", &format!("{w}x{h}"), "-r", &format!("{}", self.fps), "-i", "-"])
                        .args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])
                        .args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
                        .arg(&self.path)
                        .stdin(std::process::Stdio::piped())
                        .spawn()
                        .map_err(|e| format!("cannot start ffmpeg (needed for --mp4): {e}"))?;
                    Sink::Mp4(child)
                }
            });
        }
        match self.sink.as_mut().unwrap() {
            Sink::Gif(tx, _) => tx.send(rgba.to_vec()).map_err(|_| format!("{}: GIF writer stopped", self.path.display()))?,
            Sink::Mp4(child) => {
                use std::io::Write;
                // Transparent pixels become black in the video.
                let mut frame = rgba.to_vec();
                frame.par_chunks_mut(4).for_each(|p| {
                    if p[3] == 0 {
                        p[..3].fill(0);
                    }
                });
                child.stdin.as_mut().unwrap().write_all(&frame).map_err(|e| format!("ffmpeg: {e}"))?;
            }
        }
        self.frames += 1;
        Ok(())
    }

    fn finish(mut self) -> Res<()> {
        match self.sink.take() {
            None => Ok(()),
            Some(Sink::Gif(tx, th)) => {
                drop(tx);
                th.join().map_err(|_| "GIF writer panicked".to_string())?
            }
            Some(Sink::Mp4(mut child)) => {
                drop(child.stdin.take());
                let st = child.wait().map_err(|e| format!("ffmpeg: {e}"))?;
                if st.success() { Ok(()) } else { Err(format!("ffmpeg failed ({st}) writing {}", self.path.display())) }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
fn parse_bbox(s: &str) -> Res<[f64; 4]> {
    let v = parse_list(s, 4, "--bbox requires 4 comma-separated numbers: west,south,east,north")?;
    Ok([v[0], v[1], v[2], v[3]])
}

fn parse_list(s: &str, n: usize, msg: &str) -> Res<Vec<f64>> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != n {
        return Err(msg.into());
    }
    parts
        .iter()
        .map(|p| p.trim().parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| format!("bad number {p:?}: {msg}")))
        .collect()
}

/// `--res` value: kilometres (default unit), degrees (`0.05deg`) or `native` (geos only).
#[derive(Clone, Copy, Debug, PartialEq)]
enum ResSpec {
    Km(f64),
    Deg(f64),
    Native,
}
fn parse_res(s: &str) -> Res<ResSpec> {
    let t = s.trim().to_ascii_lowercase();
    if t == "native" {
        return Ok(ResSpec::Native);
    }
    let (v, deg) = match t.strip_suffix("deg") {
        Some(v) => (v, true),
        None => (t.strip_suffix("km").unwrap_or(&t), false),
    };
    let x: f64 = num(v, "--res")?;
    if !(x.is_finite() && x > 0.0) {
        return Err("--res must be > 0".into());
    }
    Ok(if deg { ResSpec::Deg(x) } else { ResSpec::Km(x) })
}

fn parse_proj(s: &str) -> Res<Proj> {
    match norm_name(s).as_str() {
        "merc" | "mercator" | "webmercator" | "web_mercator" | "3857" | "epsg:3857" => Ok(Proj::Merc),
        "latlon" | "lonlat" | "plate_carree" | "4326" | "epsg:4326" => Ok(Proj::LatLon),
        "geos" | "geostationary" | "native" => Ok(Proj::Geos),
        v => Err(format!("bad --proj value {v:?}: use merc, latlon or geos")),
    }
}

fn print_help() {
    println!(
        "fcirgb ({VERSION}) — MTG FCI L1C -> georeferenced RGB composites (PNG / GeoTIFF)

Usage:
  fcirgb render <WHAT[,WHAT...]> <INPUTS>... [options]
        WHAT = a composite (see `fcirgb recipes`) or a channel name (ir_105, vis_06, ...;
               written as calibrated float32 GeoTIFF, needs --format tif)
  fcirgb recipes
  fcirgb info <FILE.nc>
  fcirgb project --lon L --lat B [--lon0 LON0]
  fcirgb project --x X --y Y [--lon0 LON0]
  fcirgb --version

Render options:
  -o, --out-dir DIR            output directory (default: fcirgb_out)
  --proj merc|latlon|geos      output projection (default: merc)
                                 merc   = Web-Mercator EPSG:3857
                                 latlon = plate carree EPSG:4326
                                 geos   = the satellite's own geostationary view, no reprojection
  --bbox=W,S,E,N               area in degrees (default: -75,-65,75,65; geos: the full disk)
  --res R                      pixel size: km (4, 2.5km), degrees (0.05deg) or `native` (geos)
                               (default: 4 km; geos: native = 1 km VIS/NIR, 2 km IR)
  --format png|tif             PNG (default) or GeoTIFF
  --world-file                 with PNG: also write .pgw + .png.aux.xml (CRS for GDAL/QGIS)
  --sunz                       solar-zenith correction of VIS/NIR reflectance (1/cos SZA)
  --rayleigh                   with --sunz: satpy's rayleigh_corrected on vis_04, vis_05, vis_06 (pyspectral table, us-standard); needs the satellite
                               position: --sat-pos LON,LAT,ALT_M (default 0,0,35786400)
  --sunz-reduce                --sunz plus satpy's `sunz_reduced` (signal falls to 0 between 80 and 90 degrees)
  --night NAME                 blend daytime composites into composite NAME on the night side
  --twilight LO,HI             day/night transition, solar zenith angle in degrees (default: 85,88)
  --shift DROW,DCOL            move every channel back by DROW metres (rows down) and DCOL metres (columns east): the image's offset from where it
                               usually is; cubic spline at each channel's own pixel size (the jitter correction of the better_forecast app)
  --geos-extent XMIN,YMIN,XMAX,YMAX  --proj geos: the grid is exactly this rectangle (geostationary metres) at --res km (no --bbox)
  --sun-offset SECONDS         time of the sun position, seconds after the reference time (default: 300; satpy uses 0)
  --sun-ref nominal|start      reference time: the cycle's nominal start (satpy's; from the cycle number) or the earliest sensing start of the files
                               there are (default; later for a partial slot)
  --coastlines[=COLOR]         draw coastlines (Natural Earth; default yellow)
  --borders[=COLOR]            draw country borders (default white)
  --grid[=STEP]                lat/lon grid every STEP degrees (default 10); --grid-color COLOR
  --lines FILE.geojson         draw your own lines/polygons (repeatable); --lines-color COLOR
  --line-width PX              line width in pixels (default: 1)
  --overlay-detail 50m|10m     Natural Earth scale (default: auto, 10m below 3 km pixels)
  --label[=TEXT]               text box bottom-left (default \"MTG FCI  {{composite}}  {{time}}\")
  --label-color COLOR          label text color (default: silver)
  --gif | --mp4                animate each composite across all slots (mp4 needs ffmpeg)
  --fps N                      animation frames per second (default: 4)
  --no-frames                  with --gif/--mp4: don't keep the single images
  --no-hrfi                    ignore HRFI files (default: HRFI channels replace FDHSI ones)
  --resample nearest|bilinear  (default: nearest)
  --name-template T            default: {{seq}}_{{composite}}_{{timestamp}}_{{west}}_{{south}}_{{east}}_{{north}}.png
  --max-pixels N               pixel guard (default: 150000000)
  --compress fast|default|best (default: fast)
  --seq-start N                first sequence number (default: 1)
  --seq-width N                zero-padding width (default: 3)
  --threads N                  worker threads (default: all cores)
  --no-flip-x                  do not mirror scan angle x
  --no-crop                    read the full disk even if --bbox covers less
  --overwrite                  overwrite existing outputs"
    );
}

/// Pulls the value of `--flag value` or `--flag=value`.
fn take_val(arg: &str, args: &[String], i: &mut usize) -> Res<String> {
    if let Some(eq) = arg.find('=') {
        return Ok(arg[eq + 1..].to_string());
    }
    *i += 1;
    args.get(*i).cloned().ok_or_else(|| format!("missing value for {arg}"))
}
/// `--name` -> Some(None), `--name=value` -> Some(Some(value)), else None.
fn opt_flag(arg: &str, name: &str) -> Option<Option<String>> {
    if arg == name {
        Some(None)
    } else {
        arg.strip_prefix(name).and_then(|r| r.strip_prefix('=')).map(|v| Some(v.to_string()))
    }
}
fn is_flag(arg: &str, name: &str) -> bool {
    arg == name || arg.starts_with(&format!("{name}="))
}
fn num<T: std::str::FromStr>(s: &str, what: &str) -> Res<T> {
    s.trim().parse().map_err(|_| format!("bad value for {what}: {s}"))
}

/// File name with the extension of the output format.
fn with_ext(name: String, fmt: Format) -> String {
    let lower = name.to_ascii_lowercase();
    let stem_len = [".png", ".tiff", ".tif"].iter().find(|e| lower.ends_with(*e)).map_or(name.len(), |e| name.len() - e.len());
    format!("{}{}", &name[..stem_len], if fmt == Format::Png { ".png" } else { ".tif" })
}

/// The products named on the command line (`dust,ir_105,...`), with `--night` applied.
fn parse_jobs(comp_arg: &str, night: Option<&str>) -> Res<Vec<Job>> {
    let mut jobs: Vec<Job> = Vec::new();
    for part in comp_arg.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if let Some(r) = find_recipe(part) {
            jobs.push(Job::Rgb(r));
        } else if let Some(d) = find_special(part) {
            jobs.push(Job::Special(d));
        } else if let Some(c) = ALL_CHANNELS.iter().find(|c| **c == norm_name(part)) {
            jobs.push(Job::Channel(c));
        } else {
            let names: Vec<&str> = RECIPES.iter().map(|r| r.name).chain(SPECIALS.iter().map(|d| d.name)).collect();
            return Err(format!(
                "unknown composite {part:?}; available: {} (or a channel: {})",
                names.join(", "),
                ALL_CHANNELS.join(", ")
            ));
        }
    }
    if jobs.is_empty() {
        return Err("no composite given".into());
    }
    if let Some(n) = night {
        let nr = find_recipe(n).ok_or_else(|| format!("--night: unknown composite {n:?}"))?;
        let mut used = false;
        for j in jobs.iter_mut() {
            if let Job::Rgb(r) = *j {
                if r.daytime {
                    *j = Job::Blend(r, nr);
                    used = true;
                }
            }
        }
        if !used {
            note!("note: --night only applies to daytime (☀) composites; nothing to blend.");
        }
    }
    Ok(jobs)
}

/// Every channel the products need, each once, in first-use order.
fn job_channels(jobs: &[Job], rayleigh: bool) -> Vec<&'static str> {
    let mut channels: Vec<&'static str> = Vec::new();
    for j in jobs {
        for ch in j.channels() {
            if !channels.contains(&ch) {
                channels.push(ch);
            }
        }
    }
    // the Rayleigh correction relaxes by the 0.64 um reflectance
    if rayleigh && channels.iter().any(|c| rayleigh_band(c).is_some()) && !channels.contains(&"vis_06") {
        channels.push("vis_06");
    }
    channels
}

/// Physical units of a single-channel product (None for RGB composites).
fn job_units(job: &Job) -> Option<&'static str> {
    match job {
        Job::Channel(c) => Some(if is_reflective(c) { "reflectance %" } else { "brightness temperature K" }),
        _ => None,
    }
}

/// Output grid settings (`--proj`, `--res`, `--bbox`, `--max-pixels`), with the defaults applied.
#[derive(Clone, Copy)]
struct GridSpec {
    proj: Proj,
    res: ResSpec,
    bbox: Option<[f64; 4]>,
    /// Geos only: the output grid is exactly this rectangle (xmin, ymin, xmax, ymax in geostationary metres) at `res` km.
    extent: Option<[f64; 4]>,
    /// The Merc / LatLon grid; None for geos, whose grid follows the source pixels of each slot.
    fixed: Option<OutGrid>,
    max_pixels: usize,
}

impl GridSpec {
    fn new(proj: Proj, res: Option<ResSpec>, bbox: Option<[f64; 4]>, extent: Option<[f64; 4]>, max_pixels: usize) -> Res<Self> {
        let res = match res {
            Some(r) => r,
            None if proj == Proj::Geos => ResSpec::Native,
            None => ResSpec::Km(4.0),
        };
        if extent.is_some() {
            if proj != Proj::Geos {
                return Err("--geos-extent is only for --proj geos".into());
            }
            if bbox.is_some() {
                return Err("--geos-extent and --bbox cannot be combined".into());
            }
            if !matches!(res, ResSpec::Km(_)) {
                return Err("--geos-extent needs --res in km".into());
            }
        }
        let bbox = match bbox {
            Some(b) => Some(b),
            None if proj == Proj::Geos => None,
            None => Some([-75.0, -65.0, 75.0, 65.0]),
        };
        let fixed: Option<OutGrid> = match (proj, res) {
            (Proj::Geos, ResSpec::Deg(_)) => return Err("--proj geos: give --res in km or `native`".into()),
            (Proj::Geos, _) => {
                if let Some(b) = &bbox {
                    OutGrid::check_bbox(b, 90.0)?;
                }
                None
            }
            (_, ResSpec::Native) => return Err("--res native is only for --proj geos".into()),
            (Proj::Merc, ResSpec::Km(k)) => Some(OutGrid::create(bbox.unwrap(), k * 1000.0)?),
            (Proj::Merc, ResSpec::Deg(d)) => Some(OutGrid::create(bbox.unwrap(), d * KM_PER_DEG * 1000.0)?),
            (Proj::LatLon, ResSpec::Km(k)) => Some(OutGrid::latlon(bbox.unwrap(), k / KM_PER_DEG)?),
            (Proj::LatLon, ResSpec::Deg(d)) => Some(OutGrid::latlon(bbox.unwrap(), d)?),
        };
        let spec = GridSpec { proj, res, bbox, extent, fixed, max_pixels };
        if let Some(g) = &spec.fixed {
            spec.check_size(g)?;
        }
        Ok(spec)
    }

    fn check_size(&self, g: &OutGrid) -> Res<()> {
        let n = g.width.saturating_mul(g.height);
        if n > self.max_pixels {
            return Err(format!(
                "output would be {}x{} = {n} px (> --max-pixels {}); use a larger --res or a smaller --bbox",
                g.width, g.height, self.max_pixels
            ));
        }
        Ok(())
    }

    /// Scan-angle area that covers the bbox (only called when there is one).
    fn bbox_window(&self, p: &Geos) -> ScanWindow {
        let b = self.bbox.expect("bbox_window without a bbox");
        let step = (b[2] - b[0]).max(b[3] - b[1]) / 1024.0;
        compute_scan_window(p, &OutGrid::latlon(b, step).expect("bbox checked"))
    }

    /// Bounds used in file names: the grid's lon/lat bounds, or (geos) the requested bbox / visible disk.
    fn name_bounds(&self) -> [f64; 4] {
        match (&self.fixed, self.bbox) {
            (Some(g), _) => g.bounds(),
            (None, Some(b)) => b,
            (None, None) => {
                let g = Geos::mtg();
                let r = rad2deg((g.a / (g.h + g.a)).acos());
                [-r, -r, r, r]
            }
        }
    }

    /// Reads one slot, cropped to what this grid can sample (unless `crop` is false).
    fn load(
        &self,
        files: &[PathBuf],
        channels: &[&'static str],
        flip_x: bool,
        crop: bool,
        hrfi: bool,
    ) -> Res<(Geos, HashMap<&'static str, Grid>, LoadStats)> {
        let fixed_cull = |p: &Geos| compute_scan_window(p, self.fixed.as_ref().expect("fixed grid"));
        let bbox_cull = |p: &Geos| self.bbox_window(p);
        // the extent plus 24 pixels of 500 m all round (the spline of --shift needs them; a few more rows are cheap)
        let extent_cull = |p: &Geos| {
            let e = self.extent.expect("extent");
            ScanWindow { any: true, xmin: e[0] / p.h, xmax: e[2] / p.h, ymin: e[1] / p.h, ymax: e[3] / p.h, margin: 24.0 * 500.0 / p.h }
        };
        let cull: Option<&dyn Fn(&Geos) -> ScanWindow> = match (crop, &self.fixed, self.bbox) {
            (false, _, _) => None,
            (true, Some(_), _) => Some(&fixed_cull),
            (true, None, Some(_)) => Some(&bbox_cull),
            (true, None, None) if self.extent.is_some() => Some(&extent_cull),
            (true, None, None) => None,
        };
        load_slot(files, channels, flip_x, cull, hrfi)
    }

    /// The output grid of a loaded slot (geos grids follow the slot's source pixels).
    fn slot_grid(&self, params: &Geos, grids: &HashMap<&'static str, Grid>) -> Res<OutGrid> {
        if let Some(g) = self.fixed {
            return Ok(g);
        }
        if let (Some(e), ResSpec::Km(k)) = (self.extent, self.res) {
            let h = params.h;
            let size = |lo: f64, hi: f64| (((hi - lo) / (k * 1000.0)).round() as usize).max(1);
            let g = OutGrid { proj: Proj::Geos, x_min: e[0] / h, y_max: e[3] / h, res_x: k * 1000.0 / h, res_y: k * 1000.0 / h,
                              width: size(e[0], e[2]), height: size(e[1], e[3]), geos: *params };
            self.check_size(&g)?;
            return Ok(g);
        }
        let win = match self.bbox {
            None => None,
            Some(_) => {
                let w = self.bbox_window(params);
                if !w.any {
                    return Err("the --bbox is not seen by the satellite".into());
                }
                Some([w.xmin - w.margin, w.xmax + w.margin, w.ymin - w.margin, w.ymax + w.margin])
            }
        };
        let r = match self.res {
            ResSpec::Km(k) => Some(k * 1000.0 / params.h),
            _ => None,
        };
        let g = OutGrid::geostationary(params, win, r, grids)?;
        self.check_size(&g)?;
        Ok(g)
    }
}

type LineCache = Mutex<HashMap<&'static str, std::sync::Arc<Vec<Polyline>>>>;

/// Natural Earth lines, decoded once per process.
fn natural_earth(key: &'static str) -> Res<std::sync::Arc<Vec<Polyline>>> {
    static CACHE: std::sync::OnceLock<LineCache> = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(v) = cache.lock().unwrap_or_else(|p| p.into_inner()).get(key) {
        return Ok(v.clone());
    }
    let blob = match key {
        "coast_50m" => COAST_50M,
        "coast_10m" => COAST_10M,
        "borders_50m" => BORDERS_50M,
        _ => BORDERS_10M,
    };
    let v = std::sync::Arc::new(decode_fcov(blob)?);
    cache.lock().unwrap_or_else(|p| p.into_inner()).insert(key, v.clone());
    Ok(v)
}

/// Overlay settings (coastlines, borders, grid, own lines, label), drawn on RGB outputs.
#[derive(Clone)]
struct OverlayOpts {
    coast: Option<[u8; 4]>,
    borders: Option<[u8; 4]>,
    grid: Option<std::sync::Arc<Vec<Polyline>>>,
    grid_color: [u8; 4],
    custom_lines: Vec<std::sync::Arc<Vec<Polyline>>>,
    lines_color: [u8; 4],
    line_width: f64,
    label: Option<String>,
    label_color: [u8; 4],
    detail: Option<String>,
}

impl OverlayOpts {
    fn wants(&self) -> bool {
        self.coast.is_some() || self.borders.is_some() || self.grid.is_some() || !self.custom_lines.is_empty() || self.label.is_some()
    }

    /// The overlay for one output grid (Natural Earth detail follows the pixel size).
    fn build(&self, og: &OutGrid) -> Res<Overlay> {
        let mut overlay = Overlay { layers: Vec::new(), label: self.label.clone(), label_color: self.label_color };
        if !self.wants() {
            return Ok(overlay);
        }
        let px_km = match og.proj {
            Proj::Merc => og.res_x / 1000.0,
            Proj::LatLon => og.res_x * KM_PER_DEG,
            Proj::Geos => og.res_x * og.geos.h / 1000.0,
        };
        let d = self.detail.clone().unwrap_or_else(|| if px_km < 3.0 { "10m".into() } else { "50m".into() });
        let ten = d == "10m";
        if let Some(lines) = &self.grid {
            overlay.layers.push(LineLayer { lines: lines.clone(), color: self.grid_color, width: self.line_width * 0.8 });
        }
        if let Some(c) = self.borders {
            let lines = natural_earth(if ten { "borders_10m" } else { "borders_50m" })?;
            overlay.layers.push(LineLayer { lines, color: c, width: self.line_width });
        }
        if let Some(c) = self.coast {
            let lines = natural_earth(if ten { "coast_10m" } else { "coast_50m" })?;
            overlay.layers.push(LineLayer { lines, color: c, width: self.line_width });
        }
        for l in &self.custom_lines {
            overlay.layers.push(LineLayer { lines: l.clone(), color: self.lines_color, width: self.line_width });
        }
        Ok(overlay)
    }
}

/// `fcirgb render` options, parsed and checked. Shared by the CLI and the Python module.
struct RenderArgs {
    jobs: Vec<Job>,
    inputs: Vec<PathBuf>,
    out_dir: PathBuf,
    spec: GridSpec,
    fmt: Format,
    world: bool,
    ropts: RenderOpts,
    /// Seconds after the slot start at which the sun is computed (--sun-offset; default 300 = mid-slot).
    sun_offset: f64,
    /// Compute the sun from the cycle's nominal start (--sun-ref nominal) instead of the earliest sensing start.
    sun_nominal: bool,
    /// Move every channel back by (rows down, columns east) metres before sampling (--shift).
    shift: Option<[f64; 2]>,
    /// Land (non-zero) / water of every output pixel, row by row, for geo_color (set by the Python bindings; no command line option).
    land: Option<Vec<u8>>,
    tpl: String,
    cm: CompressMode,
    seq_start: usize,
    seq_width: usize,
    flip_x: bool,
    crop: bool,
    overwrite: bool,
    threads: usize,
    overlay: OverlayOpts,
    anim_kind: Option<AnimKind>,
    fps: f64,
    no_frames: bool,
    hrfi: bool,
}

/// Parses `<WHAT> <INPUTS>... [options]` (everything after `render`).
fn parse_render_args(args: &[String]) -> Res<RenderArgs> {
    let comp_arg = args.first().ok_or("render requires <COMPOSITE>")?;
    let mut out_dir = PathBuf::from("fcirgb_out");
    let mut bbox_s: Option<String> = None;
    let mut res_s: Option<String> = None;
    let mut proj = Proj::Merc;
    let mut fmt = Format::Png;
    let mut world = false;
    let mut sunz = false;
    let mut reduce = false;
    let mut rayleigh_on = false;
    let mut sat_pos = [0.0f64, 0.0, 35_786_400.0];
    let mut night: Option<String> = None;
    let mut twilight = (85.0, 88.0);
    let mut sun_offset = 300.0f64;
    let mut sun_nominal = false;
    let mut shift: Option<[f64; 2]> = None;
    let mut extent: Option<[f64; 4]> = None;
    let mut resample = Resample::Nearest;
    let mut tpl = "{seq}_{composite}_{timestamp}_{west}_{south}_{east}_{north}.png".to_string();
    let mut max_pixels: usize = 150_000_000;
    let mut cm = CompressMode::Fast;
    let (mut seq_start, mut seq_width) = (1usize, 3usize);
    let (mut flip_x, mut crop, mut overwrite) = (true, true, false);
    let mut threads = 0usize;
    let mut inputs: Vec<PathBuf> = Vec::new();
    // overlays
    let mut coast: Option<[u8; 4]> = None;
    let mut borders: Option<[u8; 4]> = None;
    let mut grid: Option<f64> = None;
    let mut grid_color = [255u8, 255, 255, 110];
    let mut line_files: Vec<PathBuf> = Vec::new();
    let mut lines_color = [0u8, 255, 255, 255];
    let mut line_width = 1.0f64;
    let mut label_tpl: Option<String> = None;
    let mut label_color = [0u8, 0, 0, 255];
    let mut detail: Option<String> = None;
    // animation
    let mut anim_kind: Option<AnimKind> = None;
    let mut fps = 4.0f64;
    let mut no_frames = false;
    let mut hrfi = true;

    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-o" || is_flag(a, "--out-dir") {
            out_dir = take_val(a, args, &mut i)?.into();
        } else if is_flag(a, "--bbox") {
            bbox_s = Some(take_val(a, args, &mut i)?);
        } else if is_flag(a, "--res") {
            res_s = Some(take_val(a, args, &mut i)?);
        } else if is_flag(a, "--proj") {
            proj = parse_proj(&take_val(a, args, &mut i)?)?;
        } else if is_flag(a, "--format") {
            fmt = match norm_name(&take_val(a, args, &mut i)?).as_str() {
                "png" => Format::Png,
                "tif" | "tiff" | "geotiff" => Format::Tif,
                v => return Err(format!("bad --format value: {v} (use png or tif)")),
            };
        } else if a == "--world-file" {
            world = true;
        } else if a == "--sunz" {
            sunz = true;
        } else if a == "--rayleigh" {
            rayleigh_on = true;
        } else if is_flag(a, "--sat-pos") {
            let v = parse_list(&take_val(a, args, &mut i)?, 3, "--sat-pos needs LON,LAT,ALT_M: the satellite's position in degrees and metres")?;
            sat_pos = [v[0], v[1], v[2]];
        } else if a == "--sunz-reduce" {
            sunz = true;
            reduce = true;
        } else if is_flag(a, "--night") {
            night = Some(take_val(a, args, &mut i)?);
        } else if is_flag(a, "--twilight") {
            let v = parse_list(&take_val(a, args, &mut i)?, 2, "--twilight needs LO,HI solar zenith angles in degrees")?;
            if !(v[0] < v[1]) {
                return Err("--twilight: LO must be smaller than HI".into());
            }
            twilight = (v[0], v[1]);
        } else if is_flag(a, "--sun-offset") {
            let v = take_val(a, args, &mut i)?;
            sun_offset = v.parse::<f64>().map_err(|_| "--sun-offset needs a number of seconds after the slot start".to_string())?;
        } else if is_flag(a, "--shift") {
            let v = parse_list(&take_val(a, args, &mut i)?, 2, "--shift needs DROW,DCOL: metres, rows down and columns east")?;
            shift = Some([v[0], v[1]]);
        } else if is_flag(a, "--geos-extent") {
            let v = parse_list(&take_val(a, args, &mut i)?, 4, "--geos-extent needs XMIN,YMIN,XMAX,YMAX in geostationary metres")?;
            if !(v[0] < v[2] && v[1] < v[3]) {
                return Err("--geos-extent: XMIN < XMAX and YMIN < YMAX".into());
            }
            extent = Some([v[0], v[1], v[2], v[3]]);
        } else if is_flag(a, "--sun-ref") {
            sun_nominal = match norm_name(&take_val(a, args, &mut i)?).as_str() {
                "nominal" => true,
                "start" => false,
                _ => return Err("--sun-ref needs nominal or start".into()),
            };
        } else if is_flag(a, "--resample") {
            resample = match norm_name(&take_val(a, args, &mut i)?).as_str() {
                "nearest" => Resample::Nearest,
                "bilinear" => Resample::Bilinear,
                v => return Err(format!("bad --resample value: {v}")),
            };
        } else if is_flag(a, "--name-template") {
            tpl = take_val(a, args, &mut i)?;
        } else if is_flag(a, "--max-pixels") {
            max_pixels = num(&take_val(a, args, &mut i)?, "--max-pixels")?;
        } else if is_flag(a, "--compress") {
            cm = match norm_name(&take_val(a, args, &mut i)?).as_str() {
                "fast" => CompressMode::Fast,
                "default" => CompressMode::Default,
                "best" => CompressMode::Best,
                v => return Err(format!("bad --compress value: {v}")),
            };
        } else if is_flag(a, "--seq-start") {
            seq_start = num(&take_val(a, args, &mut i)?, "--seq-start")?;
        } else if is_flag(a, "--seq-width") {
            seq_width = num(&take_val(a, args, &mut i)?, "--seq-width")?;
        } else if is_flag(a, "--threads") {
            threads = num(&take_val(a, args, &mut i)?, "--threads")?;
        } else if let Some(v) = opt_flag(a, "--coastlines") {
            coast = Some(match v { Some(c) => parse_color(&c)?, None => [255, 255, 0, 255] });
        } else if let Some(v) = opt_flag(a, "--borders") {
            borders = Some(match v { Some(c) => parse_color(&c)?, None => [255, 255, 255, 220] });
        } else if let Some(v) = opt_flag(a, "--grid") {
            let st: f64 = match v { Some(x) => num(&x, "--grid")?, None => 10.0 };
            if !(st > 0.0 && st <= 90.0) {
                return Err("--grid step must be in (0, 90] degrees".into());
            }
            grid = Some(st);
        } else if is_flag(a, "--grid-color") {
            grid_color = parse_color(&take_val(a, args, &mut i)?)?;
        } else if is_flag(a, "--lines-color") {
            lines_color = parse_color(&take_val(a, args, &mut i)?)?;
        } else if is_flag(a, "--label-color") {
            label_color = parse_color(&take_val(a, args, &mut i)?)?;
        } else if is_flag(a, "--lines") {
            line_files.push(take_val(a, args, &mut i)?.into());
        } else if is_flag(a, "--line-width") {
            line_width = num(&take_val(a, args, &mut i)?, "--line-width")?;
            if !(line_width > 0.0 && line_width <= 50.0) {
                return Err("--line-width must be in (0, 50] pixels".into());
            }
        } else if let Some(v) = opt_flag(a, "--label") {
            label_tpl = Some(v.unwrap_or_else(|| "MTG FCI\n{composite}\n{time}".into()));
        } else if is_flag(a, "--overlay-detail") {
            let d = take_val(a, args, &mut i)?.to_ascii_lowercase();
            if !["50m", "10m", "auto"].contains(&d.as_str()) {
                return Err("--overlay-detail: use 50m, 10m or auto".into());
            }
            detail = (d != "auto").then_some(d);
        } else if a == "--gif" {
            anim_kind = Some(AnimKind::Gif);
        } else if a == "--mp4" {
            anim_kind = Some(AnimKind::Mp4);
        } else if is_flag(a, "--fps") {
            fps = num(&take_val(a, args, &mut i)?, "--fps")?;
            if !(fps > 0.0 && fps <= 100.0) {
                return Err("--fps must be in (0, 100]".into());
            }
        } else if a == "--no-frames" {
            no_frames = true;
        } else if a == "--no-hrfi" {
            hrfi = false;
        } else if a == "--no-flip-x" {
            flip_x = false;
        } else if a == "--no-crop" {
            crop = false;
        } else if a == "--overwrite" {
            overwrite = true;
        } else if a.starts_with("--") {
            return Err(format!("unknown option {a} (see fcirgb --help)"));
        } else {
            inputs.push(a.into());
        }
        i += 1;
    }
    if inputs.is_empty() {
        return Err("no input files or directories provided".into());
    }
    if world && fmt != Format::Png {
        note!("note: --world-file only applies to PNG (GeoTIFF carries its georeferencing inside).");
    }

    // ---- what to make ----
    let jobs = parse_jobs(comp_arg, night.as_deref())?;
    if fmt == Format::Png && jobs.iter().any(|j| matches!(j, Job::Channel(_))) && !no_frames {
        return Err("single channels are written as calibrated float32 GeoTIFF: add --format tif".into());
    }
    if no_frames && anim_kind.is_none() {
        return Err("--no-frames only makes sense with --gif or --mp4".into());
    }
    if anim_kind == Some(AnimKind::Mp4) && std::process::Command::new("ffmpeg").arg("-version").output().is_err() {
        return Err("--mp4 needs ffmpeg on the PATH (or use --gif)".into());
    }

    // ---- overlays (drawn on RGB outputs) ----
    let custom_lines: Vec<std::sync::Arc<Vec<Polyline>>> =
        line_files.iter().map(|f| load_geojson_lines(f).map(std::sync::Arc::new)).collect::<Res<_>>()?;
    let overlay = OverlayOpts {
        coast,
        borders,
        grid: grid.map(|st| std::sync::Arc::new(grid_lines(st))),
        grid_color,
        custom_lines,
        lines_color,
        line_width,
        label: label_tpl,
        label_color,
        detail,
    };
    if overlay.wants() && jobs.iter().any(|j| matches!(j, Job::Channel(_))) {
        note!("note: overlays are drawn on RGB composites only, not on single-channel data.");
    }

    // ---- output grid ----
    let res = res_s.as_deref().map(parse_res).transpose()?;
    let bbox = bbox_s.as_deref().map(parse_bbox).transpose()?;
    let spec = GridSpec::new(proj, res, bbox, extent, max_pixels)?;

    if rayleigh_on && !sunz {
        return Err("--rayleigh needs --sunz (it corrects the sun-corrected reflectance)".into());
    }
    let rayleigh = if rayleigh_on { Some(sat_pos) } else { None };

    Ok(RenderArgs {
        jobs,
        inputs,
        out_dir,
        spec,
        fmt,
        world,
        ropts: RenderOpts { mode: resample, sunz, reduce, rayleigh, twilight },
        sun_offset,
        sun_nominal,
        shift,
        land: None,
        tpl,
        cm,
        seq_start,
        seq_width,
        flip_x,
        crop,
        overwrite,
        threads,
        overlay,
        anim_kind,
        fps,
        no_frames,
        hrfi,
    })
}

/// Runs `f` on a pool of `n` threads (0 = rayon's global pool, i.e. all cores).
fn with_threads<T: Send>(n: usize, f: impl FnOnce() -> Res<T> + Send) -> Res<T> {
    if n == 0 {
        return f();
    }
    rayon::ThreadPoolBuilder::new().num_threads(n).build().map_err(|e| e.to_string())?.install(f)
}

/// `fcirgb render ...`; returns the files written (images and animations).
fn run_render(args: &[String]) -> Res<Vec<PathBuf>> {
    let ra = parse_render_args(args)?;
    with_threads(ra.threads, || execute_render(&ra))
}

fn execute_render(ra: &RenderArgs) -> Res<Vec<PathBuf>> {
    let jobs = &ra.jobs;
    let (fmt, cm, no_frames, overwrite) = (ra.fmt, ra.cm, ra.no_frames, ra.overwrite);
    let label = ra.spec.name_bounds();
    let mut written: Vec<PathBuf> = Vec::new();

    let slots = discover_slots(&ra.inputs)?;
    let out_dir = &ra.out_dir;
    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let channels = job_channels(jobs, ra.ropts.rayleigh.is_some());
    let size = ra.spec.fixed.map_or("geostationary grid".to_string(), |g| format!("{}x{} px", g.width, g.height));
    note!(
        "{}: {} slot(s), channels {:?}, output {} ({})",
        jobs.iter().map(|j| j.name()).collect::<Vec<_>>().join(", "),
        slots.len(),
        channels,
        size,
        match ra.spec.proj {
            Proj::Merc => "EPSG:3857",
            Proj::LatLon => "EPSG:4326",
            Proj::Geos => "native geos",
        }
    );
    for j in jobs {
        if let Job::Rgb(r) = j {
            if r.daytime && !ra.ropts.sunz {
                note!("note: {} uses solar channels; the night side will be dark (try --sunz / --night).", r.name);
            }
        }
    }

    // One animation per RGB product, named after the first and last slot.
    let mut anims: Vec<Option<Anim>> = Vec::with_capacity(jobs.len());
    for j in jobs {
        let Some(kind) = ra.anim_kind else {
            anims.push(None);
            continue;
        };
        if matches!(j, Job::Channel(_)) {
            note!("note: {} is a data channel; it is not animated.", j.name());
            anims.push(None);
            continue;
        }
        let first = format_timestamp(&slots[0].start, &slots[0].key);
        let last = format_timestamp(&slots[slots.len() - 1].start, &slots[slots.len() - 1].key);
        let ext = if kind == AnimKind::Gif { "gif" } else { "mp4" };
        let path = out_dir.join(format!("{}_{first}_{last}.{ext}", j.name()));
        if path.exists() && !overwrite {
            return Err(format!("{} exists (use --overwrite)", path.display()));
        }
        anims.push(Some(Anim { kind, path, fps: ra.fps, size: None, sink: None, frames: 0 }));
    }
    if ra.anim_kind.is_some() && slots.len() == 1 {
        note!("note: only one slot found; the animation will have a single frame.");
    }
    for (si, slot) in slots.iter().enumerate() {
        let ts = format_timestamp(&slot.start, &slot.key);
        let mut paths = Vec::with_capacity(jobs.len());
        for (k, j) in jobs.iter().enumerate() {
            let seq = ra.seq_start + si * jobs.len() + k;
            let path = out_dir.join(with_ext(format_name(&ra.tpl, seq, ra.seq_width, &j.name(), &ts, &label), fmt));
            if path.exists() && !overwrite && !no_frames {
                return Err(format!("{} exists (use --overwrite)", path.display()));
            }
            paths.push(path);
        }

        let t0 = Instant::now();
        let (params, mut grids, ls) = ra
            .spec
            .load(&slot.files, &channels, ra.flip_x, ra.crop, ra.hrfi)
            .map_err(|e| format!("loading slot {} ({} files): {e}", slot.key, slot.files.len()))?;
        if let Some([dr, dc]) = ra.shift {
            grids.values_mut().for_each(|g| shift_grid(g, dr, dc, params.h));
        }
        let read_s = t0.elapsed().as_secs_f64();
        let og = ra.spec.slot_grid(&params, &grids)?;
        let sun = (if ra.sun_nominal { slot.nominal.as_deref() } else { slot.start.as_deref() }).and_then(|s| Sun::at(s, ra.sun_offset)); // default mid-slot: start + 5 min
        let overlay = ra.overlay.build(&og)?;
        let time_txt = pretty_time(&slot.start);

        // All products rendered together (projection + sampling once per pixel), in groups of at most
        // ~1 GiB of images; a product needing an unknown sun gets its own group (earlier ones are written).
        let mut group: Vec<Option<Image>> = Vec::new();
        let (mut g_lo, mut g_hi, mut group_s) = (0usize, 0usize, 0.0f64);
        let px_bytes = og.width * og.height * 4;
        for (k, (job, path)) in jobs.iter().zip(&paths).enumerate() {
            if k == g_hi {
                let needs_sun = |j: &Job| sun.is_none() && (ra.ropts.sunz || matches!(j, Job::Blend(..) | Job::Special(_)));
                g_lo = k;
                g_hi = k + 1;
                let mut bytes = px_bytes;
                while g_hi < jobs.len() && !needs_sun(&jobs[k]) && !needs_sun(&jobs[g_hi]) && bytes + px_bytes <= 1 << 30 {
                    bytes += px_bytes;
                    g_hi += 1;
                }
                let t = Instant::now();
                group = render_many(&params, &og, &jobs[g_lo..g_hi], &grids, &ra.ropts, sun.as_ref(), None)?.into_iter().map(Some).collect();
                group_s = t.elapsed().as_secs_f64() / (g_hi - g_lo) as f64;
            }
            let r0 = Instant::now() - std::time::Duration::from_secs_f64(group_s);
            let mut img = group[k - g_lo].take().unwrap();
            if let Image::Rgba(v) = &mut img {
                if !overlay.is_empty() {
                    overlay.draw(v, &og, &job.name(), &ts, &time_txt);
                }
                if let Some(a) = anims[k].as_mut() {
                    a.push(v, og.width, og.height)?;
                }
            }
            let r1 = Instant::now();
            let meta = metadata(&og, &job.name(), &ts, job_units(job));
            match (fmt, &img) {
                _ if no_frames => {}
                (Format::Tif, _) => write_geotiff(path, &img, &og, &meta, cm)?,
                (Format::Png, Image::Rgba(v)) => {
                    write_png(path, v, &og, &meta, cm)?;
                    if ra.world {
                        write_world_files(path, &og)?;
                    }
                }
                (Format::Png, Image::Gray(_)) => unreachable!("checked above"),
            }
            if !no_frames {
                written.push(path.clone());
            }
            let r2 = Instant::now();
            let mut line = if no_frames {
                format!("[{}/{}] {} {ts} (frame)", si + 1, slots.len(), job.name())
            } else {
                format!("[{}/{}] {}", si + 1, slots.len(), path.display())
            };
            if k == 0 {
                line += &format!(
                    "  read {read_s:.2}s (meta {:.2}s, data {:.2}s, {} chunks: {} direct, {} fallback, {} outside bbox, {:.1} MiB compressed)",
                    ls.meta_s, ls.data_s, ls.tasks, ls.direct, ls.fallback, ls.skipped, ls.raw_bytes as f64 / 1048576.0
                );
                if !ls.hrfi.is_empty() {
                    line += &format!("  HRFI: {}", ls.hrfi.join(","));
                }
                if ra.spec.fixed.is_none() {
                    line += &format!("  {}x{} px", og.width, og.height);
                }
            }
            note!("{line}  render {:.2}s  write {:.2}s", (r1 - r0).as_secs_f64(), (r2 - r1).as_secs_f64());
        }
    }
    for a in anims.into_iter().flatten() {
        let (path, n) = (a.path.clone(), a.frames);
        let t = Instant::now();
        a.finish()?;
        note!("animation: {} ({n} frames, finished in {:.2}s)", path.display(), t.elapsed().as_secs_f64());
        written.push(path);
    }
    Ok(written)
}

/// One slot rendered into memory (the Python module's `render`): the same pipeline as
/// `fcirgb render`, overlays included, but the images are returned instead of written.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
struct SlotImages {
    key: String,
    start: Option<String>,
    timestamp: String,
    og: OutGrid,
    stats: LoadStats,
    /// (product name, units of single channels, image)
    products: Vec<(String, Option<&'static str>, Image)>,
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
fn render_in_memory(ra: &RenderArgs) -> Res<SlotImages> {
    let mut slots = discover_slots(&ra.inputs)?;
    if slots.len() != 1 {
        let keys: Vec<&str> = slots.iter().map(|s| s.key.as_str()).collect();
        return Err(format!("the inputs hold {} slots ({}); render one slot at a time", slots.len(), keys.join(", ")));
    }
    let slot = slots.pop().unwrap();
    let channels = job_channels(&ra.jobs, ra.ropts.rayleigh.is_some());
    let (params, mut grids, stats) = ra
        .spec
        .load(&slot.files, &channels, ra.flip_x, ra.crop, ra.hrfi)
        .map_err(|e| format!("loading slot {} ({} files): {e}", slot.key, slot.files.len()))?;
    if let Some([dr, dc]) = ra.shift {
        grids.values_mut().for_each(|g| shift_grid(g, dr, dc, params.h));
    }
    let og = ra.spec.slot_grid(&params, &grids)?;
    let sun = (if ra.sun_nominal { slot.nominal.as_deref() } else { slot.start.as_deref() }).and_then(|s| Sun::at(s, ra.sun_offset));
    let ts = format_timestamp(&slot.start, &slot.key);
    let overlay = ra.overlay.build(&og)?;
    let time_txt = pretty_time(&slot.start);
    let images = render_many(&params, &og, &ra.jobs, &grids, &ra.ropts, sun.as_ref(), ra.land.as_deref())?;
    drop(grids);
    let mut products = Vec::with_capacity(images.len());
    for (job, mut img) in ra.jobs.iter().zip(images) {
        if let Image::Rgba(v) = &mut img {
            if !overlay.is_empty() {
                overlay.draw(v, &og, &job.name(), &ts, &time_txt);
            }
        }
        products.push((job.name(), job_units(job), img));
    }
    Ok(SlotImages { key: slot.key, start: slot.start, timestamp: ts, og, stats, products })
}

fn run_project(args: &[String]) -> Res<()> {
    let (mut lon, mut lat, mut x, mut y, mut lon0) = (None, None, None, None, 0.0f64);
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let v: f64 = num(&take_val(a, args, &mut i)?, a)?;
        match a.split('=').next().unwrap() {
            "--lon" => lon = Some(v),
            "--lat" => lat = Some(v),
            "--x" => x = Some(v),
            "--y" => y = Some(v),
            "--lon0" => lon0 = v,
            _ => return Err(format!("unknown project flag: {a}")),
        }
        i += 1;
    }
    let p = Geos::from_rf(Geos::MTG_H, Geos::MTG_A, Geos::MTG_RF, lon0);
    match (lon, lat, x, y) {
        (Some(lo), Some(la), None, None) => match p.lonlat_to_scan(lo, la) {
            None => println!("{{\"visible\":false}}"),
            Some((sx, sy)) => println!("{{\"visible\":true,\"x\":{sx},\"y\":{sy}}}"),
        },
        (None, None, Some(sx), Some(sy)) => match p.scan_to_lonlat(sx, sy) {
            None => println!("{{\"visible\":false}}"),
            Some((lo, la)) => println!("{{\"visible\":true,\"lon\":{lo},\"lat\":{la}}}"),
        },
        _ => return Err("provide either --lon and --lat, or --x and --y".into()),
    }
    Ok(())
}

/// Runs the command line (`argv[0]` is the program name) and returns the process exit code.
/// The `fcirgb` binary and the `fcirgb` command installed by the Python package both call this.
pub fn cli_main(args: Vec<String>) -> i32 {
    if args.len() < 2 {
        print_help();
        return 1;
    }
    let r = match args[1].as_str() {
        "-V" | "--version" => {
            println!("fcirgb {VERSION}");
            Ok(())
        }
        "-h" | "--help" => {
            print_help();
            Ok(())
        }
        "recipes" => {
            for r in RECIPES {
                println!("{:<20}{}", r.name, r.desc);
            }
            for d in SPECIALS {
                println!("{:<20}{}", d.name, d.desc);
            }
            Ok(())
        }
        "info" => match args.get(2) {
            Some(f) => describe_file(Path::new(f)).map(|s| print!("{s}")),
            None => Err("info requires <FILE.nc>".into()),
        },
        "project" => run_project(&args[2..]),
        "render" => run_render(&args[2..]).map(|_| ()),
        c => Err(format!("unknown command: {c}")),
    };
    match r {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests (end-to-end tests against a numpy/pyproj reference live in tests/, run with pytest)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    fn grid(ncols: usize, nrows: usize, x0: f64, dx: f64, y0: f64, dy: f64, data: Vec<f32>) -> Grid {
        Grid { ncols, nrows, x0, dx, y0, dy, data }
    }

    // ---- calibration ----
    fn bt_to_rad(bt: f64, vc: f64, a: f64, b: f64, c1: f64, c2: f64) -> f64 {
        c1 * vc.powi(3) / (((c2 * vc) / (a * bt + b)).exp() - 1.0)
    }

    #[test]
    fn bt_roundtrip() {
        let (vc, a, b, c1, c2) = (948.0, 0.9996, 0.35, 1.19104e-5, 1.43877);
        for bt in [200.0, 250.0, 288.15, 320.0] {
            let rad = bt_to_rad(bt, vc, a, b, c1, c2);
            assert!((rad_to_bt(rad, vc, a, b, c1, c2) - bt).abs() < 1e-8);
        }
    }

    #[test]
    fn nonpositive_radiance_is_nan() {
        for r in [0.0, -1.0, f64::NAN] {
            assert!(rad_to_bt(r, 948.0, 1.0, 0.0, 1.19104e-5, 1.43877).is_nan());
        }
    }

    #[test]
    fn reflectance_scaling() {
        let cesi = 1000.0;
        assert!((rad_to_refl(cesi / PI, cesi, 1.0) - 100.0).abs() < 1e-9);
        assert!(rad_to_refl(100.0, cesi, 1.02) > rad_to_refl(100.0, cesi, 1.0));
    }

    #[test]
    fn lut_matches_direct_calibration() {
        let ir = Calib {
            scale: 0.03, off: 1.0, fill: Some(65535.0), vr: Some((0.0, 4095.0)),
            vc: 929.0, a: 0.9983, b: 0.627, c1: 1.1910427e-5, c2: 1.4387752, sed: 1.0, ..Default::default()
        };
        let vis = Calib { refl: true, cesi: 60.0, sed: 0.98, ..ir };
        for cal in [ir, vis] {
            let lut = build_lut(Kind::U16, &cal);
            for v in [0u16, 1, 17, 2000, 4095, 4096, 65535] {
                let (a, b) = (lut[v as usize], cal.apply(v as f64));
                assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "v={v}");
            }
            assert!(lut[65535].is_nan() && lut[4096].is_nan()); // fill / outside valid_range
        }
    }

    #[test]
    fn convert_span_handles_byte_order_and_types() {
        let cal = Calib { scale: 1.0, off: 0.0, refl: true, cesi: PI * 100.0, sed: 1.0, ..Default::default() };
        let lut = build_lut(Kind::U16, &cal);
        let vals = [1u16, 300, 4000];
        let le: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let be: Vec<u8> = vals.iter().flat_map(|v| v.swap_bytes().to_ne_bytes()).collect();
        let (mut a, mut b) = ([0f32; 3], [0f32; 3]);
        convert_span(Kind::U16, &le, false, &lut, &cal, &mut a);
        convert_span(Kind::U16, &be, true, &lut, &cal, &mut b);
        assert_eq!(a, b);
        assert!((a[1] - 300.0).abs() < 1e-3);
        let f: Vec<u8> = [300.0f32].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut c = [0f32; 1];
        convert_span(Kind::F32, &f, false, &[], &cal, &mut c);
        assert!((c[0] - 300.0).abs() < 1e-3);
    }

    #[test]
    fn unshuffle_inverts_hdf5_shuffle() {
        let data: Vec<u8> = (0..23u8).collect(); // 5 x 4-byte elements + 3 trailing bytes
        let (esz, nel) = (4, 5);
        let mut shuffled = vec![0u8; data.len()];
        for i in 0..nel {
            for b in 0..esz {
                shuffled[b * nel + i] = data[i * esz + b];
            }
        }
        shuffled[nel * esz..].copy_from_slice(&data[nel * esz..]);
        let mut out = vec![0u8; data.len()];
        unshuffle(&shuffled, esz, &mut out);
        assert_eq!(out, data);
    }

    // ---- geostationary projection ----
    #[test]
    fn nadir_is_zero() {
        let (x, y) = Geos::mtg().lonlat_to_scan(0.0, 0.0).unwrap();
        assert!(x.abs() < 1e-12 && y.abs() < 1e-12);
    }

    #[test]
    fn signs_east_and_north_positive() {
        let p = Geos::mtg();
        let (x, y) = p.lonlat_to_scan(20.0, 30.0).unwrap();
        assert!(x > 0.0 && y > 0.0);
        let (x, y) = p.lonlat_to_scan(-20.0, -30.0).unwrap();
        assert!(x < 0.0 && y < 0.0);
    }

    #[test]
    fn geos_roundtrip() {
        let p = Geos::mtg();
        for (lon, lat) in [(23.7, 40.6), (-45.0, -30.0), (60.0, 10.0), (0.0, 70.0), (-70.0, 5.0)] {
            let (x, y) = p.lonlat_to_scan(lon, lat).unwrap();
            let (lon2, lat2) = p.scan_to_lonlat(x, y).unwrap();
            assert!((lon - lon2).abs() < 1e-8 && (lat - lat2).abs() < 1e-8, "{lon},{lat}");
        }
    }

    #[test]
    fn far_side_and_off_earth() {
        let p = Geos::mtg();
        assert!(p.lonlat_to_scan(120.0, 0.0).is_none());
        assert!(p.lonlat_to_scan(180.0, 0.0).is_none());
        assert!(p.lonlat_to_scan(0.0, 89.0).is_none());
        assert!(p.scan_to_lonlat(0.2, 0.0).is_none());
    }

    #[test]
    fn nonzero_sub_satellite_longitude() {
        let p = Geos::from_rf(Geos::MTG_H, Geos::MTG_A, Geos::MTG_RF, 9.5);
        let (x, y) = p.lonlat_to_scan(9.5, 0.0).unwrap();
        assert!(x.abs() < 1e-12 && y.abs() < 1e-12);
        assert!(p.scan_to_lonlat(0.05, 0.02).unwrap().0 > 9.5);
    }

    // ---- Web-Mercator ----
    #[test]
    fn mercator_roundtrip() {
        for lat in [-60.0, -10.0, 0.0, 33.3, 70.0] {
            assert!((y_to_lat(lat_to_y(lat)) - lat).abs() < 1e-9);
        }
        for lon in [-170.0, -1.0, 0.0, 23.5, 179.0] {
            assert!((x_to_lon(lon_to_x(lon)) - lon).abs() < 1e-9);
        }
    }

    #[test]
    fn grid_shape_and_bounds() {
        let g = OutGrid::create([-10.0, -10.0, 10.0, 10.0], 10_000.0).unwrap();
        assert!(g.width > 200 && g.height > 200);
        let b = g.bounds();
        assert!((b[0] + 10.0).abs() < 1e-9 && (b[3] - 10.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_bad_bbox() {
        assert!(OutGrid::create([10.0, 0.0, 0.0, 10.0], 1000.0).is_err());
        assert!(OutGrid::create([0.0, -90.0, 10.0, 10.0], 1000.0).is_err());
        assert!(OutGrid::create([0.0, 0.0, 10.0, 10.0], 0.0).is_err());
        assert!(parse_bbox("1,2,3").is_err());
        assert!(parse_bbox("1,2,x,4").is_err());
        assert_eq!(parse_bbox("-75,-65,75,65").unwrap(), [-75.0, -65.0, 75.0, 65.0]);
    }

    #[test]
    fn pixel_centres_are_inside_bounds() {
        let g = OutGrid::create([0.0, 30.0, 40.0, 50.0], 5_000.0).unwrap();
        let b = g.bounds();
        assert!(g.lon_of_col(0) > b[0] && g.lon_of_col(g.width - 1) < b[2]);
        assert!(g.lat_of_row(0) < b[3] && g.lat_of_row(g.height - 1) > b[1]);
    }

    #[test]
    fn scan_window_covers_every_rendered_pixel() {
        let p = Geos::mtg();
        for bbox in [[5.0, 20.0, 30.0, 45.0], [-75.0, -65.0, 75.0, 65.0], [-20.0, -10.0, 10.0, 15.0]] {
            let out = OutGrid::create(bbox, 20_000.0).unwrap();
            let w = compute_scan_window(&p, &out);
            assert!(w.any);
            for j in 0..out.height {
                let rt = p.row_trig(out.lat_of_row(j));
                for i in 0..out.width {
                    if let Some((sx, sy)) = p.scan_from(&rt, &p.col_trig(out.lon_of_col(i))) {
                        assert!(sx >= w.xmin - w.margin && sx <= w.xmax + w.margin);
                        assert!(sy >= w.ymin - w.margin && sy <= w.ymax + w.margin);
                    }
                }
            }
        }
        let far = OutGrid::create([150.0, -5.0, 170.0, 5.0], 20_000.0).unwrap();
        assert!(!compute_scan_window(&p, &far).any);
    }

    // ---- grid sampling ----
    fn g3x2() -> Grid {
        grid(3, 2, 0.0, 1.0, 10.0, -1.0, vec![0.0, 1.0, 2.0, 10.0, 11.0, 12.0])
    }

    #[test]
    fn nearest_hits_and_misses() {
        let g = g3x2();
        assert_eq!(g.nearest(1.0, 10.0), 1.0);
        assert_eq!(g.nearest(2.2, 9.0), 12.0);
        assert!(g.nearest(-0.6, 10.0).is_nan());
        assert!(g.nearest(0.0, 11.0).is_nan());
    }

    #[test]
    fn bilinear_interpolates_and_skips_nan() {
        let mut g = g3x2();
        assert!((g.bilinear(0.5, 10.0) - 0.5).abs() < 1e-6);
        assert!((g.bilinear(0.5, 9.5) - 5.5).abs() < 1e-5);
        g.data[1] = f32::NAN;
        assert!(g.bilinear(0.5, 10.0).abs() < 1e-6);
    }

    // ---- recipes ----
    #[test]
    fn lookup_is_forgiving() {
        assert!(find_recipe("Dust").is_some());
        assert!(find_recipe("natural-color").is_some());
        assert!(find_recipe("nope").is_none());
    }

    #[test]
    fn every_recipe_channel_is_known() {
        for r in RECIPES {
            for c in r.channels() {
                assert!(ALL_CHANNELS.contains(&c), "{} uses unknown channel {c}", r.name);
            }
        }
    }

    #[test]
    fn recipe_channels() {
        assert_eq!(find_recipe("dust").unwrap().channels(), vec!["ir_123", "ir_105", "ir_87"]);
        assert_eq!(find_recipe("snow").unwrap().channels(), vec!["vis_08", "nir_16", "ir_38"]);
        assert_eq!(find_recipe("true_color").unwrap().channels(), vec!["vis_06", "vis_05", "vis_08", "vis_04"]);
    }

    #[test]
    fn custom_functions() {
        assert!((eval_func(Func::TcRed, 110.0, 0.0) - 0.982).abs() < 1e-3);
        assert!((eval_func(Func::TcBlue, 0.0, 0.0) - 0.018).abs() < 1e-3);
        assert!((eval_func(Func::TcGreen, 110.0, 110.0) - 0.982).abs() < 1e-3);
        assert_eq!(eval_func(Func::SnowBlue, 260.0, 0.0), 0.0);
        assert_eq!(eval_func(Func::SnowBlue, 400.0, 0.0), 30.0);
        assert!((eval_func(Func::SnowBlue, 300.0, 0.0) - 15.0).abs() < 1e-6);
    }

    #[test]
    fn stretch_endpoints_inversion_and_gamma() {
        assert_eq!(stretch_u8(-10.0, 0.0, 10.0, 1.0), 0);
        assert_eq!(stretch_u8(20.0, 0.0, 10.0, 1.0), 255);
        assert_eq!(stretch_u8(5.0, 0.0, 10.0, 1.0), 128);
        assert_eq!(stretch_u8(243.0, 243.0, 208.0, 1.0), 0);
        assert_eq!(stretch_u8(208.0, 243.0, 208.0, 1.0), 255);
        assert!(stretch_u8(5.0, 0.0, 10.0, 1.0 / 2.5) > stretch_u8(5.0, 0.0, 10.0, 1.0));
    }

    // ---- renderer ----
    fn const_grid(v: f32) -> Grid {
        let n = 41; // covers +/-0.2 rad: the whole disk
        let d = 0.4 / (n as f64 - 1.0);
        grid(n, n, -0.2, d, 0.2, -d, vec![v; n * n])
    }
    fn chans(pairs: &[(&'static str, f32)]) -> HashMap<&'static str, Grid> {
        pairs.iter().map(|(k, v)| (*k, const_grid(*v))).collect()
    }
    fn small_out() -> OutGrid {
        OutGrid::create([-5.0, -5.0, 5.0, 5.0], 100_000.0).unwrap()
    }
    fn render_rgba(p: &Geos, out: &OutGrid, r: &'static Recipe, ch: &HashMap<&'static str, Grid>, m: Resample) -> Res<Vec<u8>> {
        let o = RenderOpts { mode: m, sunz: false, reduce: false, rayleigh: None, twilight: (85.0, 88.0) };
        match render(p, out, &Job::Rgb(r), ch, &o, None)? {
            Image::Rgba(v) => Ok(v),
            Image::Gray(_) => unreachable!(),
        }
    }
    fn dust_chans() -> HashMap<&'static str, Grid> {
        chans(&[("ir_123", 276.0), ("ir_105", 275.0), ("ir_87", 267.5)])
    }

    #[test]
    fn dust_constant_colours() {
        let out = small_out();
        let buf = render_rgba(&Geos::mtg(), &out, find_recipe("dust").unwrap(), &dust_chans(), Resample::Nearest).unwrap();
        let mid = (out.height / 2 * out.width + out.width / 2) * 4;
        let exp = [stretch_u8(1.0, -7.1, 2.4, 1.0), stretch_u8(7.5, 0.2, 12.7, 1.0 / 2.5), stretch_u8(275.0, 260.9, 289.0, 1.0), 255];
        assert_eq!(&buf[mid..mid + 4], &exp);
    }

    #[test]
    fn off_disk_and_nan_are_transparent() {
        let off = OutGrid::create([100.0, -5.0, 120.0, 5.0], 100_000.0).unwrap();
        let buf = render_rgba(&Geos::mtg(), &off, find_recipe("dust").unwrap(), &dust_chans(), Resample::Nearest).unwrap();
        assert!(buf.chunks(4).all(|p| p[3] == 0));
        let mut ch = dust_chans();
        ch.get_mut("ir_87").unwrap().data.fill(f32::NAN);
        let buf = render_rgba(&Geos::mtg(), &small_out(), find_recipe("dust").unwrap(), &ch, Resample::Bilinear).unwrap();
        assert!(buf.chunks(4).all(|p| p[3] == 0));
    }

    #[test]
    fn snow_and_true_color_render_opaque() {
        let ch = chans(&[("vis_04", 40.0), ("vis_05", 45.0), ("vis_06", 50.0), ("vis_08", 55.0), ("nir_16", 20.0), ("ir_38", 300.0)]);
        let out = small_out();
        for name in ["snow", "true_color"] {
            let buf = render_rgba(&Geos::mtg(), &out, find_recipe(name).unwrap(), &ch, Resample::Nearest).unwrap();
            let mid = (out.height / 2 * out.width + out.width / 2) * 4;
            assert_eq!(buf[mid + 3], 255, "{name}");
            assert!(buf[mid..mid + 3].iter().any(|&v| v > 0), "{name}");
        }
    }

    #[test]
    fn missing_channel_is_an_error() {
        let ch = chans(&[("ir_105", 275.0)]);
        assert!(render_rgba(&Geos::mtg(), &small_out(), find_recipe("dust").unwrap(), &ch, Resample::Nearest).is_err());
    }

    // ---- inputs & naming ----
    const NAME: &str = "W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--CHK-BODY--L2P-NC4E_C_EUMT_20260620121234_IDPFI_OPE_20260620120000_20260620120957_N__T_0070_0003.nc";

    #[test]
    fn parses_real_style_name() {
        let (start, cycle) = parse_fci_name(Path::new(NAME));
        assert_eq!(start.as_deref(), Some("20260620120000"));
        assert_eq!(cycle.as_deref(), Some("0070"));
        assert_eq!(parse_fci_name(Path::new("foo.nc")), (None, None));
    }

    #[test]
    fn missing_input_is_error() {
        assert!(discover_slots(&[PathBuf::from("/definitely/not/here.nc")]).is_err());
    }

    #[test]
    fn timestamp_and_name_template() {
        assert_eq!(format_timestamp(&Some("20260620120000".into()), "x"), "20260620T120000");
        assert_eq!(format_timestamp(&None, "fallback"), "fallback");
        assert_eq!(format_name("{seq}_{composite}.png", 7, 1, "dust", "t", &[0.0; 4]), "7_dust.png");
        let n = format_name("{seq}_{composite}_{timestamp}_{west}_{north}.png", 7, 3, "dust", "20260620T120000", &[1.0, 2.0, 3.0, 4.5]);
        assert_eq!(n, "007_dust_20260620T120000_1.0000_4.5000.png");
    }

    // ---- projections ----
    #[test]
    fn latlon_grid() {
        let g = OutGrid::latlon([-10.0, 20.0, 10.0, 30.0], 0.5).unwrap();
        assert_eq!((g.width, g.height), (40, 20));
        assert_eq!(g.bounds(), [-10.0, 20.0, 10.0, 30.0]);
        assert!((g.lon_of_col(0) + 9.75).abs() < 1e-12 && (g.lat_of_row(0) - 29.75).abs() < 1e-12);
        assert_eq!(g.geotransform(), [-10.0, 0.5, 0.0, 30.0, 0.0, -0.5]);
        assert_eq!(g.crs(), "EPSG:4326");
        assert!(OutGrid::latlon([0.0, -91.0, 1.0, 0.0], 0.1).is_err());
    }

    #[test]
    fn geos_native_grid_is_the_source_grid() {
        let g = const_grid(1.0); // 41 x 41 px of 0.01 rad
        let ch: HashMap<&'static str, Grid> = [("ir_105", g)].into_iter().collect();
        let p = Geos::mtg();
        let og = OutGrid::geostationary(&p, None, None, &ch).unwrap();
        assert_eq!((og.width, og.height), (41, 41));
        let src = &ch["ir_105"];
        for i in [0, 7, 40] {
            assert!((og.x_of_col(i) - (src.x0 + i as f64 * src.dx)).abs() < 1e-12);
            assert!((og.y_of_row(i) - (src.y0 + i as f64 * src.dy)).abs() < 1e-12);
        }
        assert!((og.geotransform()[1] - src.dx * p.h).abs() < 1e-6);
        assert!(og.crs().starts_with("+proj=geos +h=35786400"));
        // window: only centres inside are kept
        let w = OutGrid::geostationary(&p, Some([-0.051, 0.051, -0.031, 0.031]), None, &ch).unwrap();
        assert_eq!((w.width, w.height), (11, 7));
        // coarser resolution
        let c = OutGrid::geostationary(&p, None, Some(0.04), &ch).unwrap();
        assert_eq!((c.width, c.height), (11, 11));
        assert!(OutGrid::geostationary(&p, Some([1.0, 2.0, 1.0, 2.0]), None, &ch).is_err());
    }

    #[test]
    fn geos_render_returns_source_pixels() {
        let mut g = const_grid(0.0);
        for (k, v) in g.data.iter_mut().enumerate() {
            *v = 250.0 + k as f32 * 0.01;
        }
        let ch: HashMap<&'static str, Grid> = [("ir_105", g)].into_iter().collect();
        let p = Geos::mtg();
        let og = OutGrid::geostationary(&p, None, None, &ch).unwrap();
        let o = RenderOpts { mode: Resample::Nearest, sunz: false, reduce: false, rayleigh: None, twilight: (85.0, 88.0) };
        let Image::Gray(v) = render(&p, &og, &Job::Channel("ir_105"), &ch, &o, None).unwrap() else { panic!() };
        assert_eq!(v, ch["ir_105"].data);
    }

    #[test]
    fn res_and_proj_parsing() {
        assert_eq!(parse_res("4").unwrap(), ResSpec::Km(4.0));
        assert_eq!(parse_res("2.5km").unwrap(), ResSpec::Km(2.5));
        assert_eq!(parse_res("0.05deg").unwrap(), ResSpec::Deg(0.05));
        assert_eq!(parse_res("Native").unwrap(), ResSpec::Native);
        assert!(parse_res("0").is_err() && parse_res("x").is_err());
        assert_eq!(parse_proj("EPSG:4326").unwrap(), Proj::LatLon);
        assert_eq!(parse_proj("geostationary").unwrap(), Proj::Geos);
        assert!(parse_proj("utm").is_err());
        assert_eq!(with_ext("a_b.png".into(), Format::Tif), "a_b.tif");
        assert_eq!(with_ext("a.tif".into(), Format::Png), "a.png");
        assert_eq!(with_ext("frame".into(), Format::Tif), "frame.tif");
    }

    // ---- sun ----
    #[test]
    fn sun_position() {
        // June solstice ~noon UTC: sun overhead near (lon ~0, lat 23.44).
        let s = Sun::at("20260621120000", 0.0).unwrap();
        let sza = rad2deg(s.cos_sza(0.4, 23.44).acos()); // equation of time ~ -1.7 min -> sub-solar ~0.4E
        assert!(sza < 0.3, "sza {sza}");
        // Equinox at 06:00 UTC: sun on the horizon at the Greenwich equator, high at 90E.
        let e = Sun::at("20260320060000", 0.0).unwrap();
        assert!((rad2deg(e.cos_sza(0.0, 0.0).acos()) - 90.0).abs() < 2.5);
        assert!(rad2deg(e.cos_sza(90.0, 0.0).acos()) < 3.0);
        // Offset crosses midnight and the year boundary.
        let y = Sun::at("20261231235500", 600.0).unwrap();
        let j = Sun::at("20270101000500", 0.0).unwrap();
        assert!((y.gha - j.gha).abs() < 1e-6 && (y.sin_decl - j.sin_decl).abs() < 1e-9);
        assert!(Sun::at("2026", 0.0).is_none());
    }

    #[test]
    fn shift_moves_the_content_like_a_cubic_spline() {
        // smooth field: after shift_grid the pixel at (x, y) holds f(x + dcol, y - drow)
        let (nr, nc, d) = (80usize, 120usize, 500.0f64);
        let f = |x: f64, y: f64| (x / 9000.0).sin() + (y / 7000.0).cos() + 0.3 * (x / 4000.0).sin() * (y / 5000.0).sin();
        let mut g = Grid { ncols: nc, nrows: nr, x0: 0.0, dx: d, y0: 0.0, dy: -d, data: vec![0.0; nr * nc] };
        for i in 0..nr {
            for j in 0..nc {
                g.data[i * nc + j] = f(j as f64 * d, -(i as f64) * d) as f32;
            }
        }
        let (drow, dcol) = (130.0, -210.0);
        shift_grid(&mut g, drow, dcol, 1.0);
        let mut worst = 0.0f64;
        for i in 15..nr - 15 {
            for j in 15..nc - 15 {
                let want = f(j as f64 * d + dcol, -(i as f64) * d - drow);
                worst = worst.max((g.data[i * nc + j] as f64 - want).abs());
            }
        }
        assert!(worst < 1e-4, "worst error {worst}");
        // whole pixels: a pure copy
        let mut h = Grid { ncols: 6, nrows: 4, x0: 0.0, dx: d, y0: 0.0, dy: -d, data: (0..24).map(|v| v as f32).collect() };
        shift_grid(&mut h, 0.0, d, 1.0); // out(x) = in(x + d): the content comes from one column to the east
        assert!((h.data[1 * 6 + 2] - 9.0).abs() < 1e-3 && (h.data[2 * 6 + 3] - 16.0).abs() < 1e-3);
    }

    #[test]
    fn geo_color_pixels() {
        // satpy's cira_stretch: 2.23 % is 0, 100 % is 0.83, nothing below 0, no data stays no data
        assert!(cira_stretch(2.23).abs() < 1e-3 && (cira_stretch(100.0) - 0.8305).abs() < 1e-3);
        assert_eq!(cira_stretch(-5.0), 0.0);
        assert!(cira_stretch(f32::NAN).is_nan());
        let nan = f32::NAN;
        // day: a grey surface is grey, whatever the infrared says
        let day = eval_geo_color(50.0, 50.0, 50.0, 50.0, 50.0, 280.0, 280.0, 45.0, 1.0, true);
        assert_eq!(day, [unit_to_u8(cira_stretch(50.0)); 3]);
        // night: a cloud top colder than the threshold is opaque, its grey from the temperature (200 K: 110 / 120)
        assert_eq!(eval_geo_color(nan, nan, nan, nan, nan, 200.0, nan, 30.0, -1.0, true), [unit_to_u8(110.0 / 120.0); 3]);
        // night: low cloud is light blue; 1 K of 10.5 - 3.8 um counts over water, not over land
        assert_eq!(eval_geo_color(nan, nan, nan, nan, nan, 300.0, 295.0, 45.0, -1.0, false), [140, 191, 250]);
        assert_eq!(eval_geo_color(nan, nan, nan, nan, nan, 300.0, 299.0, 45.0, -1.0, true), [0; 3]);
        assert!(eval_geo_color(nan, nan, nan, nan, nan, 300.0, 299.0, 45.0, -1.0, false)[2] > 0);
        // no data at all: black
        assert_eq!(eval_geo_color(nan, nan, nan, nan, nan, nan, nan, 45.0, 0.5, false), [0; 3]);
    }

    #[test]
    fn shift_keeps_empty_pixels_empty() {
        let (nr, nc, d) = (60usize, 90usize, 500.0f64);
        let mut g = Grid { ncols: nc, nrows: nr, x0: 0.0, dx: d, y0: 0.0, dy: -d, data: vec![1.0; nr * nc] };
        for i in 30..35 {
            for j in 50..60 {
                g.data[i * nc + j] = f32::NAN;
            }
        }
        shift_grid(&mut g, 0.0, 1000.0, 1.0); // two columns west
        for j in 0..nc {
            let empty = g.data[32 * nc + j].is_nan();
            assert_eq!(empty, (48..58).contains(&j), "column {j}");
        }
        assert!(g.data[10 * nc + 10].is_finite() && (g.data[10 * nc + 10] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn shift_with_empty_pixels_at_the_end_of_rows() {
        // the limb of the disk: rows that start and end with long runs of empty pixels (the rows at the top of the FCI window)
        let (nr, nc, d) = (60usize, 11000usize, 500.0f64);
        let mut g = Grid { ncols: nc, nrows: nr, x0: 0.0, dx: d, y0: 0.0, dy: -d, data: vec![2.0; nr * nc] };
        for i in 0..40 {
            for j in (0..1107).chain(8144..nc) {
                g.data[i * nc + j] = f32::NAN;
            }
        }
        for sh in [(0.0, 120.0), (-65.0, 0.0), (-65.0, 120.0)] {
            let mut h = Grid { ncols: nc, nrows: nr, x0: 0.0, dx: d, y0: 0.0, dy: -d, data: g.data.clone() };
            shift_grid(&mut h, sh.0, sh.1, 1.0);
            for i in 0..nr {
                let v = h.data[i * nc + 4000];
                assert!(v.is_finite() && (v - 2.0).abs() < 1e-3, "shift {sh:?} row {i}: {v}");
            }
            assert!(h.data[10 * nc + 20].is_nan() && h.data[10 * nc + 9000].is_nan() && h.data[50 * nc + 9000].is_finite());
        }
    }

    #[test]
    fn geos_extent_is_the_grid() {
        let e = [-2_312_000.0, 2_860_000.0, 3_128_000.0, 5_140_000.0];
        let spec = GridSpec::new(Proj::Geos, Some(ResSpec::Km(0.5)), None, Some(e), 150_000_000).unwrap();
        let p = Geos::mtg();
        let g = spec.slot_grid(&p, &HashMap::new()).unwrap();
        assert_eq!((g.width, g.height), (10880, 4560));
        let ex = g.extent();
        for k in 0..4 {
            assert!((ex[k] - e[k]).abs() < 1e-3, "edge {k}: {} vs {}", ex[k], e[k]);
        }
        assert!(GridSpec::new(Proj::Geos, Some(ResSpec::Km(0.5)), Some([0.0, 0.0, 1.0, 1.0]), Some(e), 1).is_err());
        assert!(GridSpec::new(Proj::Merc, None, None, Some(e), 1).is_err());
    }

    #[test]
    fn rayleigh_pieces() {
        // table corner: sun and satellite at the zenith, azimuth difference 0 (the table is read at 180 - 0 = the last azimuth node)
        let t = rayleigh_table();
        let want = 100.0 * t[2 * RAY_NS * RAY_NA * RAY_NZ + (0 * RAY_NA + 18) * RAY_NZ + 0];
        assert!((rayleigh_reflectance(2, 0.0, 0.0, 0.0) - want).abs() < 1e-4);
        // more path at a low sun: more Rayleigh reflectance; blue more than red
        assert!(rayleigh_reflectance(2, 70.0, 20.0, 90.0) > rayleigh_reflectance(2, 30.0, 20.0, 90.0));
        assert!(rayleigh_reflectance(0, 50.0, 20.0, 90.0) > rayleigh_reflectance(2, 50.0, 20.0, 90.0));
        assert_eq!(rayleigh_reflectance(1, f64::NAN, f64::NAN, 10.0), rayleigh_reflectance(1, 0.0, 0.0, 10.0));
        // the satellite is overhead at the sub-satellite point and lower in the sky towards the north
        let sat = ecef_km(0.0, 0.0, 35786.4);
        assert!(sat_look(&sat, 0.0, 0.0).1 < 0.01);
        let (az, z) = sat_look(&sat, 0.0, 50.0);
        assert!((az - 180.0).abs() < 0.5 && z > 55.0 && z < 62.0, "az {az} z {z}");
        // relaxed under cloud: nothing taken off at a reflectance of 100 %
        assert_eq!(rayleigh_correct(50.0, 3.0, 10.0), 47.0);
        assert_eq!(rayleigh_correct(100.0, 3.0, 100.0), 100.0);
        // the sun in the south at noon over Greenwich in December
        let sun = Sun::at("20261221120000", 0.0).unwrap();
        let az = sun.azimuth(0.0, 50.0);
        assert!((az - 180.0).abs() < 3.0, "sun azimuth {az}");
    }

    #[test]
    fn special_composites() {
        // the palette: grey above 253 K, the end values clamp
        let g = ir_palette(300.0);
        assert!((g[0] - g[1]).abs() < 1e-5 && (g[1] - g[2]).abs() < 1e-5);
        assert_eq!(ir_palette(100.0), ir_palette(170.0));
        assert_eq!(ir_palette(400.0), ir_palette(330.0));
        // day_night at night: cold cloud lighter than warm ground; missing channel: nothing
        let cold = eval_day_night(0.0, 220.0, 220.0, -0.5).unwrap();
        let warm = eval_day_night(0.0, 285.0, 285.0, -0.5).unwrap();
        assert!(cold[0] > warm[0]);
        assert!(eval_day_night(f32::NAN, 220.0, 220.0, -0.5).is_none());
        // ir_sandwich: the palette alone at night, times the (capped) visible by day, black by day without the visible
        let rgb = ir_palette(230.0);
        let night = [unit_to_u8(rgb[0]), unit_to_u8(rgb[1]), unit_to_u8(rgb[2])];
        assert_eq!(eval_ir_sandwich(50.0, 230.0, -0.5).unwrap(), night);
        assert_eq!(eval_ir_sandwich(100.0, 230.0, 0.8).unwrap(), night);
        assert_eq!(eval_ir_sandwich(f32::NAN, 230.0, 0.8).unwrap(), [0, 0, 0]);
        assert!(eval_ir_sandwich(50.0, f32::NAN, 0.8).is_none());
    }

    #[test]
    fn sunz_factor_and_day_weight() {
        assert!((sunz_factor(1.0) - 1.0).abs() < 1e-6);
        assert!((sunz_factor(0.5) - 2.0).abs() < 1e-6);
        let lim = deg2rad(88.0).cos();
        assert!(((sunz_factor(lim + 1e-9) as f64 - 1.0 / lim) / (1.0 / lim)).abs() < 1e-4);
        assert!(sunz_factor(deg2rad(91.0).cos()) < (1.0 / lim) as f32);
        assert_eq!(sunz_factor(deg2rad(96.0).cos()), 0.0);
        let (lo, hi) = (deg2rad(85.0).cos(), deg2rad(88.0).cos());
        assert_eq!(day_weight(deg2rad(30.0).cos(), lo, hi), 1.0);
        assert_eq!(day_weight(deg2rad(100.0).cos(), lo, hi), 0.0);
        let mid = day_weight(deg2rad(86.5).cos(), lo, hi);
        assert!(mid > 0.3 && mid < 0.7);
    }

    #[test]
    fn blend_picks_day_and_night_sides() {
        let ch = chans(&[("nir_16", 50.0), ("vis_08", 50.0), ("vis_06", 50.0), ("ir_123", 276.0), ("ir_105", 275.0), ("ir_87", 267.5)]);
        let p = Geos::mtg();
        let out = OutGrid::create([-60.0, -5.0, 60.0, 5.0], 200_000.0).unwrap();
        // 06:00 UTC equinox: east of ~0E is day, west is night.
        let sun = Sun::at("20260320060000", 0.0).unwrap();
        let o = RenderOpts { mode: Resample::Nearest, sunz: false, reduce: false, rayleigh: None, twilight: (85.0, 88.0) };
        let job = Job::Blend(find_recipe("natural_color").unwrap(), find_recipe("dust").unwrap());
        let Image::Rgba(b) = render(&p, &out, &job, &ch, &o, Some(&sun)).unwrap() else { panic!() };
        let row = out.height / 2;
        let px = |i: usize| &b[(row * out.width + i) * 4..(row * out.width + i) * 4 + 4];
        let day = [stretch_u8(50.0, 0.0, 100.0, 1.0); 3];
        let dust = render_rgba(&p, &out, find_recipe("dust").unwrap(), &ch, Resample::Nearest).unwrap();
        assert_eq!(&px(out.width - 1)[..3], &day);
        assert_eq!(px(0), &dust[(row * out.width) * 4..(row * out.width) * 4 + 4]);
        assert!(render(&p, &out, &job, &ch, &o, None).is_err()); // needs the sun
    }

    #[test]
    fn sunz_brightens_low_sun_reflectance() {
        let ch = chans(&[("vis_06", 20.0)]);
        let p = Geos::mtg();
        let out = OutGrid::latlon([-60.0, -1.0, 60.0, 1.0], 1.0).unwrap();
        let sun = Sun::at("20260320120000", 0.0).unwrap();
        let o = RenderOpts { mode: Resample::Nearest, sunz: true, reduce: false, rayleigh: None, twilight: (85.0, 88.0) };
        let Image::Gray(v) = render(&p, &out, &Job::Channel("vis_06"), &ch, &o, Some(&sun)).unwrap() else { panic!() };
        let row = out.height / 2;
        let (centre, edge) = (v[row * out.width + out.width / 2], v[row * out.width + 2]);
        assert!((centre - 20.0).abs() < 0.2, "{centre}");
        assert!(edge > 30.0, "{edge}");
    }

    // ---- GeoTIFF ----
    fn tiff_tags(path: &Path) -> HashMap<u16, (u16, u32, Vec<u8>)> {
        let b = fs::read(path).unwrap();
        assert_eq!(&b[..4], b"II\x2a\x00");
        let u16_ = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
        let u32_ = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let ifd = u32_(4) as usize;
        let mut m = HashMap::new();
        for k in 0..u16_(ifd) as usize {
            let e = ifd + 2 + 12 * k;
            let (code, typ, count) = (u16_(e), u16_(e + 2), u32_(e + 4));
            let size = count as usize * match typ { 2 => 1, 3 => 2, 4 => 4, 12 => 8, _ => 1 };
            let data = if size <= 4 { b[e + 8..e + 8 + size].to_vec() } else { b[u32_(e + 8) as usize..u32_(e + 8) as usize + size].to_vec() };
            m.insert(code, (typ, count, data));
        }
        m
    }

    #[test]
    fn geotiff_roundtrip_float() {
        let out = OutGrid::latlon([0.0, 0.0, 3.0, 2.0], 1.0).unwrap();
        let vals = vec![1.5f32, f32::NAN, 3.0, 4.0, 5.0, 6.25];
        let dir = std::env::temp_dir().join(format!("fcirgb_t{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.tif");
        write_geotiff(&path, &Image::Gray(vals.clone()), &out, &metadata(&out, "ir_105", "x", Some("K")), CompressMode::Default).unwrap();
        let t = tiff_tags(&path);
        assert_eq!(t[&256].2, 3u32.to_le_bytes());
        assert_eq!(t[&339].2, 3u16.to_le_bytes()); // float
        let off = u32::from_le_bytes(t[&273].2[..4].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(t[&279].2[..4].try_into().unwrap()) as usize;
        let b = fs::read(&path).unwrap();
        let mut raw = vec![0u8; 24];
        libdeflater::Decompressor::new().zlib_decompress(&b[off..off + n], &mut raw).unwrap();
        let got: Vec<f32> = raw.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert!(got.iter().zip(&vals).all(|(a, b)| a == b || (a.is_nan() && b.is_nan())));
        let md = String::from_utf8(t[&42112].2.clone()).unwrap();
        assert!(md.contains("<Item name=\"fcirgb_composite\">ir_105</Item>"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn geokeys_per_projection() {
        let m = OutGrid::create([0.0, 0.0, 1.0, 1.0], 1000.0).unwrap();
        let (d, _, _) = geokeys(&m);
        assert_eq!(d, vec![1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857]);
        let mut g = m;
        g.proj = Proj::Geos;
        let (d, dbl, asc) = geokeys(&g);
        assert_eq!(d[3] as usize * 4 + 4, d.len());
        assert!(asc.contains("Geostationary_Satellite") && asc.contains("PARAMETER[\"Height\",35786400]"));
        assert!((dbl[0] - 6378137.0).abs() < 1e-6 && (dbl[1] - 298.257223563).abs() < 1e-6);
    }

    // ---- overlays ----
    #[test]
    fn embedded_natural_earth_decodes() {
        for (blob, min_lines) in [(COAST_50M, 1000), (COAST_10M, 4000), (BORDERS_50M, 300), (BORDERS_10M, 5000)] {
            let lines = decode_fcov(blob).unwrap();
            assert!(lines.len() >= min_lines);
            assert!(lines.iter().flatten().all(|&(lon, lat)| lon.abs() <= 180.0 + 1e-6 && lat.abs() <= 90.0 + 1e-6));
        }
        assert!(decode_fcov(b"nope").is_err());
    }

    #[test]
    fn colours_and_pixels() {
        assert_eq!(parse_color("yellow").unwrap(), [255, 255, 0, 255]);
        assert_eq!(parse_color("#102030").unwrap(), [16, 32, 48, 255]);
        assert_eq!(parse_color("#10203080").unwrap(), [16, 32, 48, 128]);
        assert!(parse_color("#12").is_err() && parse_color("puce").is_err());
        let g = OutGrid::latlon([-10.0, -10.0, 10.0, 10.0], 1.0).unwrap();
        assert_eq!(to_pixel(&g, 0.0, 0.0), Some((10.0, 10.0)));
        let m = OutGrid::create([-10.0, -10.0, 10.0, 10.0], 10_000.0).unwrap();
        assert!(to_pixel(&m, 0.0, 89.0).is_none());
        let (x, y) = to_pixel(&m, -10.0, 10.0).unwrap();
        assert!(x.abs() < 1e-9 && y.abs() < 1.0);
        assert_eq!(pretty_time(&Some("20260620120000".into())), "2026-06-20\n12:00 UTC");
    }

    #[test]
    fn rasterized_line_has_the_requested_width() {
        let g = OutGrid::latlon([0.0, 0.0, 20.0, 20.0], 1.0).unwrap();
        let mut cov = vec![0u8; 400];
        rasterize(&mut cov, 20, 20, &g, &[vec![(2.0, 10.0), (18.0, 10.0)]], 2.0);
        // horizontal line on the boundary between rows 9 and 10: both fully covered, rows 8/11 not
        assert_eq!(cov[9 * 20 + 10], 255);
        assert_eq!(cov[10 * 20 + 10], 255);
        assert!(cov[8 * 20 + 10] < 200 && cov[11 * 20 + 10] < 200);
        assert_eq!(cov[0], 0);
    }
}

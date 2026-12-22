//! Python bindings (PyO3): the native module `fcirgb._fcirgb`.
//!
//! Compiled only with `--features python` (maturin turns it on, see pyproject.toml). The user-facing
//! API with keyword arguments, docstrings and type hints is the pure-Python package in
//! `python/fcirgb/__init__.py`; this module is kept small and takes the same option list as the CLI,
//! so option parsing and checking exist exactly once (`parse_render_args`).
//!
//! * Every call releases the GIL (`py.detach`) while Rust works, so other Python threads keep running.
//! * libhdf5 is not thread-safe, so calls that read files are serialised by `PY_LOCK`.
//! * Images are handed to NumPy without a copy (the Rust `Vec` becomes the array's buffer).

use super::*;
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pyo3::create_exception!(
    fcirgb,
    FcirgbError,
    PyException,
    "Raised for every error fcirgb reports (bad options, missing channels, unreadable files, ...)."
);

fn to_py(e: String) -> PyErr {
    FcirgbError::new_err(e)
}

/// Serialises all calls that touch libhdf5 or the global QUIET flag.
static PY_LOCK: Mutex<()> = Mutex::new(());

fn locked<T>(quiet: bool, f: impl FnOnce() -> Res<T>) -> Res<T> {
    let _guard = PY_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    set_quiet(quiet);
    let r = f();
    set_quiet(false);
    r
}

/// Runs the command line exactly like the `fcirgb` binary; returns the exit code.
#[pyfunction(name = "cli_main")]
fn py_cli_main(py: Python<'_>, argv: Vec<String>) -> i32 {
    py.detach(|| {
        let _guard = PY_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        super::cli_main(argv)
    })
}

/// `fcirgb render <args...>`: writes files, returns their paths (as strings).
#[pyfunction]
#[pyo3(signature = (args, quiet = true))]
fn render_files(py: Python<'_>, args: Vec<String>, quiet: bool) -> PyResult<Vec<String>> {
    let paths = py.detach(|| locked(quiet, || run_render(&args))).map_err(to_py)?;
    Ok(paths.iter().map(|p| p.to_string_lossy().into_owned()).collect())
}

fn proj_name(p: Proj) -> &'static str {
    match p {
        Proj::Merc => "merc",
        Proj::LatLon => "latlon",
        Proj::Geos => "geos",
    }
}

/// Renders ONE slot into memory. `args` are the `render` arguments (what, inputs, options).
/// Returns a dict: slot, start, timestamp, grid (dict), stats (dict), products (list of dicts with
/// name, units, data). RGB data is uint8 (height, width, 4), channels float32 (height, width).
#[pyfunction]
#[pyo3(signature = (args, quiet = true, land_mask = None))]
fn render_arrays<'py>(
    py: Python<'py>,
    args: Vec<String>,
    quiet: bool,
    land_mask: Option<PyReadonlyArrayDyn<'py, bool>>,
) -> PyResult<Bound<'py, PyDict>> {
    // (copied: the GIL is released while rendering)
    let land: Option<Vec<u8>> = land_mask.map(|m| m.as_array().iter().map(|&b| b as u8).collect());
    let si = py
        .detach(|| {
            locked(quiet, || {
                let mut ra = parse_render_args(&args)?;
                ra.land = land;
                with_threads(ra.threads, || render_in_memory(&ra))
            })
        })
        .map_err(to_py)?;
    let og = si.og;
    let (w, h) = (og.width, og.height);

    let grid = PyDict::new(py);
    grid.set_item("proj", proj_name(og.proj))?;
    grid.set_item("crs", og.crs())?;
    grid.set_item("width", w)?;
    grid.set_item("height", h)?;
    grid.set_item("geotransform", og.geotransform().to_vec())?;
    grid.set_item("extent", og.extent().to_vec())?;
    grid.set_item("bounds", if og.proj == Proj::Geos { None } else { Some(og.bounds().to_vec()) })?;
    let g = og.geos;
    grid.set_item("geos", (g.h, g.a, g.b, g.lon0))?;

    let stats = PyDict::new(py);
    let st = &si.stats;
    stats.set_item("meta_s", st.meta_s)?;
    stats.set_item("data_s", st.data_s)?;
    stats.set_item("chunks", st.tasks)?;
    stats.set_item("direct", st.direct)?;
    stats.set_item("fallback", st.fallback)?;
    stats.set_item("skipped", st.skipped)?;
    stats.set_item("compressed_bytes", st.raw_bytes)?;
    stats.set_item("hrfi", st.hrfi.clone())?;

    let products = PyList::empty(py);
    for (name, units, img) in si.products {
        let d = PyDict::new(py);
        d.set_item("name", name)?;
        d.set_item("units", units)?;
        match img {
            Image::Rgba(v) => d.set_item("data", v.into_pyarray(py).reshape([h, w, 4])?)?,
            Image::Gray(v) => d.set_item("data", v.into_pyarray(py).reshape([h, w])?)?,
        }
        products.append(d)?;
    }

    let out = PyDict::new(py);
    out.set_item("slot", si.key)?;
    out.set_item("start", si.start)?;
    out.set_item("timestamp", si.timestamp)?;
    out.set_item("grid", grid)?;
    out.set_item("stats", stats)?;
    out.set_item("products", products)?;
    Ok(out)
}

/// Slots found in the inputs (files and/or folders), in time order.
#[pyfunction]
fn find_slots<'py>(py: Python<'py>, inputs: Vec<std::path::PathBuf>) -> PyResult<Bound<'py, PyList>> {
    let slots = py.detach(|| discover_slots(&inputs)).map_err(to_py)?;
    let out = PyList::empty(py);
    for s in slots {
        let d = PyDict::new(py);
        d.set_item("timestamp", format_timestamp(&s.start, &s.key))?;
        d.set_item("key", s.key)?;
        d.set_item("start", s.start)?;
        d.set_item("files", s.files.iter().map(|f| f.to_string_lossy().into_owned()).collect::<Vec<_>>())?;
        out.append(d)?;
    }
    Ok(out)
}

/// All composites: list of (name, description, daytime, channels).
#[pyfunction]
fn recipes() -> Vec<(&'static str, &'static str, bool, Vec<&'static str>)> {
    RECIPES.iter().map(|r| (r.name, r.desc, r.daytime, r.channels())).collect()
}

/// `fcirgb info FILE`: channels, shapes, storage and read path of one file, as text.
#[pyfunction]
fn info(py: Python<'_>, path: std::path::PathBuf) -> PyResult<String> {
    py.detach(|| locked(true, || describe_file(&path))).map_err(to_py)
}

fn geos_from(lon0: f64, h: Option<f64>, a: Option<f64>, b: Option<f64>) -> Geos {
    let d = Geos::from_rf(Geos::MTG_H, Geos::MTG_A, Geos::MTG_RF, lon0);
    let (h, a) = (h.unwrap_or(d.h), a.unwrap_or(d.a));
    let b = b.unwrap_or(if a == d.a { d.b } else { a * (1.0 - 1.0 / Geos::MTG_RF) });
    Geos { h, a, b, lon0 }
}

type ArrPair<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>);

/// Applies `f` element-wise to two same-shape float64 arrays (GIL released, all cores).
fn map_pairs<'py>(
    py: Python<'py>,
    u: PyReadonlyArrayDyn<'py, f64>,
    v: PyReadonlyArrayDyn<'py, f64>,
    f: impl Fn(f64, f64) -> Option<(f64, f64)> + Sync + Send,
) -> PyResult<ArrPair<'py>> {
    if u.shape() != v.shape() {
        return Err(FcirgbError::new_err(format!("shape mismatch: {:?} vs {:?}", u.shape(), v.shape())));
    }
    let shape = u.shape().to_vec();
    let (us, vs) = (u.as_slice()?, v.as_slice()?);
    let (a, b): (Vec<f64>, Vec<f64>) = py.detach(|| {
        us.par_iter()
            .zip(vs.par_iter())
            .map(|(&p, &q)| f(p, q).unwrap_or((f64::NAN, f64::NAN)))
            .unzip()
    });
    Ok((a.into_pyarray(py).reshape(shape.clone())?, b.into_pyarray(py).reshape(shape)?))
}

/// lon/lat (degrees) -> scan angles x, y (radians, east/north positive); NaN where not visible.
#[pyfunction]
#[pyo3(signature = (lon, lat, lon0 = 0.0, h = None, a = None, b = None))]
fn lonlat_to_scan<'py>(
    py: Python<'py>,
    lon: PyReadonlyArrayDyn<'py, f64>,
    lat: PyReadonlyArrayDyn<'py, f64>,
    lon0: f64,
    h: Option<f64>,
    a: Option<f64>,
    b: Option<f64>,
) -> PyResult<ArrPair<'py>> {
    let p = geos_from(lon0, h, a, b);
    map_pairs(py, lon, lat, move |lo, la| if lo.is_finite() && la.is_finite() { p.lonlat_to_scan(lo, la) } else { None })
}

/// Scan angles x, y (radians) -> lon/lat (degrees); NaN off the Earth.
#[pyfunction]
#[pyo3(signature = (x, y, lon0 = 0.0, h = None, a = None, b = None))]
fn scan_to_lonlat<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
    y: PyReadonlyArrayDyn<'py, f64>,
    lon0: f64,
    h: Option<f64>,
    a: Option<f64>,
    b: Option<f64>,
) -> PyResult<ArrPair<'py>> {
    let p = geos_from(lon0, h, a, b);
    map_pairs(py, x, y, move |sx, sy| if sx.is_finite() && sy.is_finite() { p.scan_to_lonlat(sx, sy) } else { None })
}

#[pymodule(gil_used = false)]
fn _fcirgb(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", VERSION)?;
    m.add("CHANNELS", ALL_CHANNELS.to_vec())?;
    m.add("FcirgbError", m.py().get_type::<FcirgbError>())?;
    m.add_function(wrap_pyfunction!(py_cli_main, m)?)?;
    m.add_function(wrap_pyfunction!(render_files, m)?)?;
    m.add_function(wrap_pyfunction!(render_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(find_slots, m)?)?;
    m.add_function(wrap_pyfunction!(recipes, m)?)?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add_function(wrap_pyfunction!(lonlat_to_scan, m)?)?;
    m.add_function(wrap_pyfunction!(scan_to_lonlat, m)?)?;
    Ok(())
}

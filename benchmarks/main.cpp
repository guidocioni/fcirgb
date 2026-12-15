// fcirgb — MTG FCI L1C -> georeferenced RGB composites (PNG / GeoTIFF). C++17 port of main.rs.
//
// Build:   cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
//          (needs libhdf5, libdeflate and zlib; see CMakeLists.txt)
// Run:     ./build/fcirgb render dust,natural_color /path/to/slot -o out
// Test:    ./build/fcirgb_tests && FCIRGB_BIN=build/fcirgb pytest
//
// Reader design:
//   * libhdf5 is effectively single-threaded, so every HDF5 call goes through one mutex
//     and is kept tiny: a serial metadata pass, then each HDF5 chunk is fetched still
//     compressed (H5Dread_chunk). Inflate (libdeflate), unshuffle and calibration run in
//     parallel on all cores (thread pool below), straight into the final grid.
//   * uint8/uint16 counts are calibrated through a lookup table (no per-pixel log/pow).
//   * chunks whose scan-angle footprint can't touch the output bbox are skipped.
//   * unsupported filters / layouts fall back to a chunk-aligned H5Dread in the stored type.
//
// Numerics: every formula is written in the same order as the Rust original and the build
// disables FMA contraction (-ffp-contract=off), so outputs are bit-identical to fcirgb (Rust).

#include <hdf5.h>
#include <libdeflate.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "font8x8.h"

extern char** environ;

namespace fs = std::filesystem;
using std::size_t;
using std::string;

#ifndef FCIRGB_VERSION
#define FCIRGB_VERSION "0.7.0"
#endif
static const char* const VERSION = FCIRGB_VERSION;
static constexpr double PI = 3.14159265358979323846264338327950288;
static constexpr double AU_KM = 149597870.7;
static constexpr double MERC_R = 6378137.0;
static constexpr double MAX_MERC_LAT = 85.05112878;
static const std::array<const char*, 16> ALL_CHANNELS = {
    "vis_04", "vis_05", "vis_06", "vis_08", "vis_09", "nir_13", "nir_16", "nir_22", "ir_38", "wv_63",
    "wv_73",  "ir_87",  "ir_97",  "ir_105", "ir_123", "ir_133",
};
static const double NaN = std::numeric_limits<double>::quiet_NaN();
static const float NaNf = std::numeric_limits<float>::quiet_NaN();

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------
/// Error type of the whole program: thrown, caught in main() and printed as "error: ...".
struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

static string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
static string fmt(const char* f, ...) {
    va_list ap, ap2;
    va_start(ap, f);
    va_copy(ap2, ap);
    int n = std::vsnprintf(nullptr, 0, f, ap);
    va_end(ap);
    string s(n > 0 ? size_t(n) : 0, '\0');
    if (n > 0) std::vsnprintf(s.data(), size_t(n) + 1, f, ap2);
    va_end(ap2);
    return s;
}

/// Rust's `{}` (Display) for f64: shortest round-trip digits, never an exponent.
static string fmt_f64(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    char buf[64];
    // Shortest mantissa ("d.ddde±x") that round-trips.
    for (int p = 0; p <= 17; ++p) {
        std::snprintf(buf, sizeof buf, "%.*e", p, v);
        if (std::strtod(buf, nullptr) == v) break;
    }
    string s(buf);
    bool neg = s[0] == '-';
    if (neg) s.erase(0, 1);
    size_t e = s.find('e');
    int exp10 = std::atoi(s.c_str() + e + 1);
    string digits;
    for (size_t i = 0; i < e; ++i)
        if (s[i] != '.') digits += s[i];
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    string out;
    int point = exp10 + 1;  // digits before the decimal point
    if (digits == "0") {
        out = "0";
    } else if (point <= 0) {
        out = "0." + string(size_t(-point), '0') + digits;
    } else if (size_t(point) >= digits.size()) {
        out = digits + string(size_t(point) - digits.size(), '0');
    } else {
        out = digits.substr(0, size_t(point)) + "." + digits.substr(size_t(point));
    }
    return (neg ? "-" : "") + out;
}

static inline double deg2rad(double d) { return d * (PI / 180.0); }
static inline double rad2deg(double r) { return r * (180.0 / PI); }
/// f64::min / f64::max semantics (the non-NaN operand wins).
static inline double fmin_(double a, double b) { return std::fmin(a, b); }
static inline double fmax_(double a, double b) { return std::fmax(a, b); }
template <class T>
static inline T clampv(T v, T lo, T hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static string norm_name(std::string_view s) {
    string o;
    o.reserve(s.size());
    for (char c : s) o += c == '-' ? '_' : char(std::tolower((unsigned char)c));
    return o;
}
static bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }
static bool ends_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}
static bool is_reflective(std::string_view ch) { return starts_with(ch, "vis") || starts_with(ch, "nir"); }
static string to_lower(std::string_view s) {
    string o(s);
    for (auto& c : o) c = char(std::tolower((unsigned char)c));
    return o;
}
static string trim(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return string(s.substr(a, b - a));
}
static std::vector<string> split(std::string_view s, char sep) {
    std::vector<string> v;
    size_t st = 0;
    for (;;) {
        size_t p = s.find(sep, st);
        v.emplace_back(s.substr(st, p == s.npos ? s.npos : p - st));
        if (p == s.npos) break;
        st = p + 1;
    }
    return v;
}
static string replace_all(string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    size_t p = 0;
    while ((p = s.find(from, p)) != s.npos) {
        s.replace(p, from.size(), to);
        p += to.size();
    }
    return s;
}
static string join(const std::vector<string>& v, std::string_view sep) {
    string o;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) o += sep;
        o += v[i];
    }
    return o;
}

static double secs_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}
using Clock = std::chrono::steady_clock;

/// Allocator for the big grids and images: new elements are left uninitialised (no memset of
/// hundreds of MB), and blocks of 8 MiB or more are mapped directly and marked for transparent
/// huge pages, which turns ~250k page faults per slot into a few hundred.
template <class T>
struct DefaultInitAlloc : std::allocator<T> {
    using value_type = T;
    template <class U>
    struct rebind {
        using other = DefaultInitAlloc<U>;
    };
    DefaultInitAlloc() = default;
    template <class U>
    DefaultInitAlloc(const DefaultInitAlloc<U>&) {}
    static constexpr size_t BIG = size_t(8) << 20;
    T* allocate(size_t n) {
        size_t bytes = n * sizeof(T);
        if (bytes < BIG) return std::allocator<T>{}.allocate(n);
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
#ifdef MADV_HUGEPAGE
        ::madvise(p, bytes, MADV_HUGEPAGE);
#endif
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t n) {
        size_t bytes = n * sizeof(T);
        if (bytes < BIG)
            std::allocator<T>{}.deallocate(p, n);
        else
            ::munmap(p, bytes);
    }
    template <class U>
    bool operator==(const DefaultInitAlloc<U>&) const { return true; }
    template <class U>
    bool operator!=(const DefaultInitAlloc<U>&) const { return false; }
    template <class U>
    void construct(U* p) noexcept {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A>
    void construct(U* p, A&&... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
};
using FVec = std::vector<float, DefaultInitAlloc<float>>;
using BVec = std::vector<uint8_t, DefaultInitAlloc<uint8_t>>;

// ---------------------------------------------------------------------------
// Thread pool (the role rayon plays in the Rust version)
// ---------------------------------------------------------------------------
/// Persistent workers; `for_each(n, grain, f)` calls f(i, worker) for i in 0..n with dynamic
/// scheduling. The calling thread works too (worker 0). The first exception thrown by a task
/// stops the remaining work and is re-thrown in the caller.
class Pool {
   public:
    explicit Pool(size_t n) : n_(std::max<size_t>(1, n)) {
        for (size_t w = 1; w < n_; ++w) th_.emplace_back([this, w] { worker(w); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    size_t size() const { return n_; }

    template <class F>
    void for_each(size_t n, size_t grain, F&& f) {
        if (n == 0) return;
        grain = std::max<size_t>(1, grain);
        if (n_ == 1 || n <= grain) {
            for (size_t i = 0; i < n; ++i) f(i, size_t(0));
            return;
        }
        std::lock_guard<std::mutex> serial(run_m_);
        struct Ctx {
            F* f;
            size_t n, grain;
            std::atomic<size_t> next{0};
            std::atomic<bool> abort{false};
            std::mutex em;
            std::exception_ptr err;
        } c;
        c.f = &f;
        c.n = n;
        c.grain = grain;
        auto body = [](void* p, size_t wid) {
            Ctx& c = *static_cast<Ctx*>(p);
            while (!c.abort.load(std::memory_order_relaxed)) {
                size_t i = c.next.fetch_add(c.grain, std::memory_order_relaxed);
                if (i >= c.n) break;
                size_t e = std::min(i + c.grain, c.n);
                try {
                    for (size_t k = i; k < e; ++k) (*c.f)(k, wid);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(c.em);
                    if (!c.err) c.err = std::current_exception();
                    c.abort = true;
                }
            }
        };
        {
            std::lock_guard<std::mutex> lk(m_);
            body_ = body;
            ctx_ = &c;
            active_ = n_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        body(&c, 0);
        {
            std::unique_lock<std::mutex> lk(m_);
            done_.wait(lk, [&] { return active_ == 0; });
        }
        if (c.err) std::rethrow_exception(c.err);
    }

   private:
    void worker(size_t wid) {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
            auto b = body_;
            void* c = ctx_;
            lk.unlock();
            b(c, wid);
            lk.lock();
            if (--active_ == 0) done_.notify_one();
        }
    }
    size_t n_;
    std::vector<std::thread> th_;
    std::mutex m_, run_m_;
    std::condition_variable cv_, done_;
    uint64_t gen_ = 0;
    size_t active_ = 0;
    bool stop_ = false;
    void (*body_)(void*, size_t) = nullptr;
    void* ctx_ = nullptr;
};

static size_t g_threads = 0;  // 0 = all cores (--threads)
static Pool& pool() {
    static Pool p(g_threads ? g_threads : std::max(1u, std::thread::hardware_concurrency()));
    return p;
}
template <class F>
static void par_for(size_t n, F&& f, size_t grain = 1) {
    pool().for_each(n, grain, std::forward<F>(f));
}

// ---------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------
static inline double rad_to_bt(double rad, double vc, double a, double b, double c1, double c2) {
    if (!(rad > 0.0) || !std::isfinite(rad)) return NaN;
    double nom = c2 * vc;
    double vc3 = vc * vc * vc;  // Rust powi(3)
    double denom = a * std::log(1.0 + c1 * vc3 / rad);
    if (!std::isfinite(denom) || denom == 0.0 || a == 0.0) return NaN;
    return nom / denom - b / a;
}
static inline double rad_to_refl(double rad, double cesi, double sed) {
    if (!std::isfinite(rad) || !std::isfinite(cesi) || cesi == 0.0) return NaN;
    return 100.0 * rad * PI * sed * sed / cesi;
}

// ---------------------------------------------------------------------------
// Geostationary projection (CGMS, sweep y)
// ---------------------------------------------------------------------------
struct RowTrig {
    double a_cos, b_sin, cphi, sphi;
};
struct ColTrig {
    double s, c;
};
struct Geos {
    double h = 0, a = 0, b = 0, lon0 = 0;
    static constexpr double MTG_A = 6378137.0;
    static constexpr double MTG_RF = 298.257223563;
    static constexpr double MTG_H = 35786400.0;

    static Geos from_rf(double h, double a, double rf, double lon0) {
        double b = rf != 0.0 ? a * (1.0 - 1.0 / rf) : a;
        return Geos{h, a, b, lon0};
    }
    static Geos mtg() { return from_rf(MTG_H, MTG_A, MTG_RF, 0.0); }
    double e2() const { return 1.0 - (b * b) / (a * a); }
    RowTrig row_trig(double lat_deg) const {
        double phi = deg2rad(lat_deg);
        double phic = std::atan(((b * b) / (a * a)) * std::tan(phi));
        double sphi = std::sin(phic), cphi = std::cos(phic);
        double rl = b / std::sqrt(fmax_(1e-18, 1.0 - e2() * cphi * cphi));
        return RowTrig{rl * cphi, rl * sphi, cphi, sphi};
    }
    ColTrig col_trig(double lon_deg) const {
        double d = deg2rad(lon_deg - lon0);
        return ColTrig{std::sin(d), std::cos(d)};
    }
    /// Scan angle (x, y) of a point, false when it is on the far side.
    inline bool scan_from(const RowTrig& r, const ColTrig& c, double& ox, double& oy) const {
        double hs = h + a;
        double r1 = hs - r.a_cos * c.c;
        double r2 = -r.a_cos * c.s;
        double r3 = -r.b_sin;
        double dot = r1 * r.cphi * c.c + r2 * r.cphi * c.s + r3 * r.sphi;
        if (dot <= 0.0) return false;
        double rn = std::sqrt(r1 * r1 + r2 * r2 + r3 * r3);
        ox = std::atan2(-r2, r1);
        oy = std::asin(clampv(-r3 / rn, -1.0, 1.0));
        return true;
    }
    std::optional<std::pair<double, double>> lonlat_to_scan(double lon, double lat) const {
        double x, y;
        if (!scan_from(row_trig(lat), col_trig(lon), x, y)) return std::nullopt;
        return std::make_pair(x, y);
    }
    std::optional<std::pair<double, double>> scan_to_lonlat(double x, double y) const {
        double hs = h + a;
        double sx = std::sin(x), cx = std::cos(x), sy = std::sin(y), cy = std::cos(y);
        double ab = (a * a) / (b * b);
        double k = cy * cy + ab * sy * sy;
        double t = hs * cx * cy;
        double disc = t * t - k * (hs * hs - a * a);
        if (disc < 0.0) return std::nullopt;
        double sn = (t - std::sqrt(disc)) / k;
        double s1 = hs - sn * cx * cy;
        double s2 = sn * sx * cy;
        double s3 = sn * sy;
        double lat = std::atan(ab * s3 / std::sqrt(s1 * s1 + s2 * s2));
        return std::make_pair(lon0 + rad2deg(std::atan2(s2, s1)), rad2deg(lat));
    }
};

// ---------------------------------------------------------------------------
// Web-Mercator output grid
// ---------------------------------------------------------------------------
static double lon_to_x(double lon) { return MERC_R * deg2rad(lon); }
static double lat_to_y(double lat) { return MERC_R * std::log(std::tan(PI / 4.0 + deg2rad(lat) / 2.0)); }
static double x_to_lon(double x) { return rad2deg(x / MERC_R); }
static double y_to_lat(double y) { return rad2deg(2.0 * std::atan(std::exp(y / MERC_R)) - PI / 2.0); }

/// Output projection: Web-Mercator EPSG:3857 (metres), lat-lon EPSG:4326 (degrees), or the
/// native geostationary view (scan angles; CRS in metres = angle * h).
enum class Proj { Merc, LatLon, Geos };

/// Kilometres per degree of longitude at the equator (WGS84 / Web-Mercator sphere).
static const double KM_PER_DEG = MERC_R * PI / 180.0 / 1000.0;

struct Grid;
using GridMap = std::map<string, Grid>;

/// Regular output grid. Units of x_min / y_max / res_*: metres (Merc), degrees (LatLon),
/// scan-angle radians, east and north positive (Geos).
struct OutGrid {
    Proj proj = Proj::Merc;
    double x_min = 0, y_max = 0, res_x = 0, res_y = 0;
    size_t width = 0, height = 0;
    Geos geos = Geos::mtg();

    static void check_bbox(const std::array<double, 4>& b, double max_lat) {
        double w = b[0], s = b[1], e = b[2], n = b[3];
        if (!(w < e && s < n)) throw Error("bbox must satisfy west < east and south < north");
        if (s < -max_lat || n > max_lat) throw Error("bbox latitudes must be within ±" + fmt_f64(max_lat));
    }
    static void check_res(double res) {
        if (!(std::isfinite(res) && res > 0.0)) throw Error("resolution must be > 0");
    }
    static size_t count(double v) {
        double r = std::round(v);
        return r >= 1.0 ? size_t(r) : 1;  // (.round() as i64).max(1) as usize
    }
    /// Web-Mercator grid, `res` in metres.
    static OutGrid create(std::array<double, 4> b, double res) {
        check_bbox(b, MAX_MERC_LAT);
        check_res(res);
        OutGrid g;
        g.proj = Proj::Merc;
        g.x_min = lon_to_x(b[0]);
        g.y_max = lat_to_y(b[3]);
        g.width = count((lon_to_x(b[2]) - g.x_min) / res);
        g.height = count((g.y_max - lat_to_y(b[1])) / res);
        g.res_x = g.res_y = res;
        return g;
    }
    /// Lat-lon grid, `res` in degrees.
    static OutGrid latlon(std::array<double, 4> b, double res) {
        check_bbox(b, 90.0);
        check_res(res);
        OutGrid g;
        g.proj = Proj::LatLon;
        g.x_min = b[0];
        g.y_max = b[3];
        g.width = count((b[2] - b[0]) / res);
        g.height = count((b[3] - b[1]) / res);
        g.res_x = g.res_y = res;
        return g;
    }
    static OutGrid geostationary(const Geos& p, std::optional<std::array<double, 4>> win, std::optional<double> res,
                                 const GridMap& grids);

    inline double x_of_col(size_t i) const { return x_min + (double(i) + 0.5) * res_x; }
    inline double y_of_row(size_t j) const { return y_max - (double(j) + 0.5) * res_y; }
    /// Longitude of a column centre (Merc / LatLon only).
    double lon_of_col(size_t i) const { return proj == Proj::Merc ? x_to_lon(x_of_col(i)) : x_of_col(i); }
    /// Latitude of a row centre (Merc / LatLon only).
    double lat_of_row(size_t j) const { return proj == Proj::Merc ? y_to_lat(y_of_row(j)) : y_of_row(j); }
    std::array<double, 4> extent_native() const {
        return {x_min, y_max - double(height) * res_y, x_min + double(width) * res_x, y_max};
    }
    /// Outer edges in lon/lat degrees (W, S, E, N); Merc / LatLon only.
    std::array<double, 4> bounds() const {
        auto e = extent_native();
        if (proj == Proj::Merc) return {x_to_lon(e[0]), y_to_lat(e[1]), x_to_lon(e[2]), y_to_lat(e[3])};
        return e;
    }
    /// Factor from grid units to CRS units (geos: radians -> metres).
    double crs_scale() const { return proj == Proj::Geos ? geos.h : 1.0; }
    std::array<double, 4> extent() const {
        auto e = extent_native();
        double k = crs_scale();
        return {e[0] * k, e[1] * k, e[2] * k, e[3] * k};
    }
    /// GDAL-style geotransform in CRS units.
    std::array<double, 6> geotransform() const {
        double k = crs_scale();
        return {x_min * k, res_x * k, 0.0, y_max * k, 0.0, -res_y * k};
    }
    /// "EPSG:3857", "EPSG:4326", or a PROJ string for the geostationary view.
    string crs() const {
        switch (proj) {
            case Proj::Merc: return "EPSG:3857";
            case Proj::LatLon: return "EPSG:4326";
            default:
                return "+proj=geos +h=" + fmt_f64(geos.h) + " +a=" + fmt_f64(geos.a) + " +b=" + fmt_f64(geos.b) +
                       " +lon_0=" + fmt_f64(geos.lon0) + " +sweep=y +units=m +no_defs";
        }
    }
};

// ---------------------------------------------------------------------------
// Native scan-angle grid & samplers
// ---------------------------------------------------------------------------
enum class Resample { Nearest, Bilinear };

/// round() (half away from zero), exactly, but inlined: trunc + exact fractional part.
static inline double round_ha(double x) {
    double t = std::trunc(x);
    if (std::fabs(x - t) >= 0.5) t += std::copysign(1.0, x);
    return t;
}

struct Grid {
    size_t ncols = 0, nrows = 0;
    double x0 = 0, dx = 0, y0 = 0, dy = 0;
    FVec data;

    /// Index of the nearest source pixel, -1 outside the grid.
    inline int64_t nearest_index(double x, double y) const {
        double c = round_ha((x - x0) / dx);
        double r = round_ha((y - y0) / dy);
        if (c < 0.0 || r < 0.0 || c >= double(ncols) || r >= double(nrows)) return -1;
        return int64_t(size_t(r) * ncols + size_t(c));
    }
    /// The 4 bilinear neighbours (index, -1 = outside the grid) and their weights; all -1 when
    /// the point is more than half a pixel outside.
    inline void bilinear_taps(double x, double y, int64_t ix[4], double wt[4]) const {
        double fc = (x - x0) / dx;
        double fr = (y - y0) / dy;
        if (fc < -0.5 || fr < -0.5 || fc > double(ncols) - 0.5 || fr > double(nrows) - 0.5) {
            ix[0] = ix[1] = ix[2] = ix[3] = -1;
            return;
        }
        double c0 = std::floor(fc), r0 = std::floor(fr);
        double tx = fc - c0, ty = fr - r0;
        const double wr[2] = {1.0 - ty, ty};
        const double wc[2] = {1.0 - tx, tx};
        for (int ir = 0; ir < 2; ++ir) {
            for (int ic = 0; ic < 2; ++ic) {
                double c = c0 + double(ic);
                double r = r0 + double(ir);
                int k = 2 * ir + ic;
                ix[k] = (c < 0.0 || r < 0.0 || c >= double(ncols) || r >= double(nrows)) ? -1 : int64_t(size_t(r) * ncols + size_t(c));
                wt[k] = wr[ir] * wc[ic];
            }
        }
    }
    /// Weighted mean of the finite neighbours (NaN when there are none).
    static inline float bilinear_from_taps(const float* data, const int64_t ix[4], const double wt[4]) {
        double acc = 0.0, wsum = 0.0;
        for (int k = 0; k < 4; ++k) {
            if (ix[k] < 0) continue;
            float v = data[ix[k]];
            double w = wt[k];
            if (std::isfinite(v) && w > 0.0) {
                acc += double(v) * w;
                wsum += w;
            }
        }
        return wsum > 0.0 ? float(acc / wsum) : NaNf;
    }
    inline float nearest(double x, double y) const {
        int64_t k = nearest_index(x, y);
        return k < 0 ? NaNf : data[size_t(k)];
    }
    inline float bilinear(double x, double y) const {
        int64_t ix[4];
        double wt[4];
        bilinear_taps(x, y, ix, wt);
        return bilinear_from_taps(data.data(), ix, wt);
    }
};

/// Geostationary grid. `win` = scan-angle rectangle (xmin, xmax, ymin, ymax) to cover, or none
/// for everything the satellite delivered. `res` in radians, or none for the native pixel grid
/// of the finest loaded channel (output pixels are then exactly the source pixels).
OutGrid OutGrid::geostationary(const Geos& p, std::optional<std::array<double, 4>> win, std::optional<double> res,
                               const GridMap& grids) {
    const Grid* g = nullptr;
    for (auto& kv : grids)
        if (!g || std::fabs(kv.second.dx) < std::fabs(g->dx)) g = &kv.second;
    if (!g) throw Error("no channel loaded");
    const double inf = std::numeric_limits<double>::infinity();
    auto w = win.value_or(std::array<double, 4>{-inf, inf, -inf, inf});
    // Centres of the source pixels that overlap the window, per axis.
    struct Span {
        double mn, mx;
        size_t n;
    };
    auto centres = [inf](double c0, double d, size_t n, double lo, double hi) -> std::optional<Span> {
        double half = std::fabs(d) / 2.0;
        Span s{inf, -inf, 0};
        for (size_t k = 0; k < n; ++k) {
            double c = c0 + double(k) * d;
            if (c + half > lo && c - half < hi) {
                s.mn = fmin_(s.mn, c);
                s.mx = fmax_(s.mx, c);
                ++s.n;
            }
        }
        if (s.n == 0) return std::nullopt;
        return s;
    };
    auto sx = centres(g->x0, g->dx, g->ncols, w[0], w[1]);
    auto sy = centres(g->y0, g->dy, g->nrows, w[2], w[3]);
    if (!sx || !sy) throw Error("the requested area is not seen by the satellite");
    double rx = std::fabs(g->dx), ry = std::fabs(g->dy);
    OutGrid og;
    og.proj = Proj::Geos;
    og.x_min = sx->mn - rx / 2.0;
    og.y_max = sy->mx + ry / 2.0;
    og.res_x = rx;
    og.res_y = ry;
    og.width = sx->n;
    og.height = sy->n;
    og.geos = p;
    if (res) {
        double r = *res;
        check_res(r);
        double x1 = sx->mx + rx / 2.0, y0 = sy->mn - ry / 2.0;
        og.res_x = og.res_y = r;
        // Round up so the whole requested area is covered.
        double wv = std::ceil((x1 - og.x_min) / r - 1e-9), hv = std::ceil((og.y_max - y0) / r - 1e-9);
        og.width = std::max<size_t>(wv > 0 ? size_t(wv) : 0, 1);
        og.height = std::max<size_t>(hv > 0 ? size_t(hv) : 0, 1);
    }
    return og;
}

// ---------------------------------------------------------------------------
// Recipes
// ---------------------------------------------------------------------------
enum class Func { None, SnowBlue, TcRed, TcGreen, TcBlue };
enum class ExprKind { Ch, Diff, Func };
struct Expr {
    ExprKind kind;
    const char* a;
    const char* b;
    Func func;
};
static constexpr Expr Ch(const char* a) { return Expr{ExprKind::Ch, a, nullptr, Func::None}; }
static constexpr Expr Diff(const char* a, const char* b) { return Expr{ExprKind::Diff, a, b, Func::None}; }
static constexpr Expr Fn(Func f, const char* a) { return Expr{ExprKind::Func, a, nullptr, f}; }
struct Comp {
    Expr e;
    float min, max, gamma;
};
struct Recipe {
    const char* name;
    const char* desc;
    std::array<Comp, 3> comps;
    bool daytime;

    std::vector<string> channels() const {
        std::vector<string> out;
        auto add = [&](const char* c) {
            if (std::find(out.begin(), out.end(), c) == out.end()) out.emplace_back(c);
        };
        for (auto& c : comps) {
            switch (c.e.kind) {
                case ExprKind::Ch: add(c.e.a); break;
                case ExprKind::Diff:
                    add(c.e.a);
                    add(c.e.b);
                    break;
                case ExprKind::Func:
                    add(c.e.a);
                    if (c.e.func == Func::TcGreen) {
                        add("vis_05");
                        add("vis_08");
                    }
                    break;
            }
        }
        return out;
    }
};
static constexpr Comp c(Expr e, float mn, float mx, float g) { return Comp{e, mn, mx, g}; }

static const Recipe RECIPES[] = {
    {"dust", "Dust RGB: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5",
     {c(Diff("ir_123", "ir_105"), -7.1f, 2.4f, 1.0f), c(Diff("ir_105", "ir_87"), 0.2f, 12.7f, 2.5f), c(Ch("ir_105"), 260.9f, 289.0f, 1.0f)}, false},
    {"ash", "Ash RGB: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5",
     {c(Diff("ir_123", "ir_105"), -7.1f, 2.4f, 1.0f), c(Diff("ir_105", "ir_87"), -3.2f, 4.4f, 1.0f), c(Ch("ir_105"), 242.8f, 303.1f, 1.0f)}, false},
    {"fog", "Fog RGB: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5",
     {c(Diff("ir_123", "ir_105"), -4.0f, 2.0f, 1.0f), c(Diff("ir_105", "ir_87"), 0.0f, 6.0f, 1.0f), c(Ch("ir_105"), 243.0f, 283.0f, 1.0f)}, false},
    {"night_microphysics", "Night microphysics (Xenia definition): R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5",
     {c(Diff("ir_123", "ir_105"), -4.0f, 2.0f, 1.0f), c(Diff("ir_105", "ir_87"), -4.0f, 6.0f, 1.0f), c(Ch("ir_105"), 243.0f, 293.0f, 1.0f)}, false},
    {"24h_microphysics", "24h microphysics: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5",
     {c(Diff("ir_123", "ir_105"), -7.1f, 2.4f, 1.0f), c(Diff("ir_105", "ir_87"), 0.2f, 5.2f, 1.2f), c(Ch("ir_105"), 247.8f, 303.1f, 1.0f)}, false},
    {"airmass", "Airmass RGB: R=WV6.3-WV7.3, G=IR9.7-IR10.5, B=WV6.3 (inverted)",
     {c(Diff("wv_63", "wv_73"), -23.8f, 1.4f, 1.0f), c(Diff("ir_97", "ir_105"), -39.7f, 4.1f, 1.0f), c(Ch("wv_63"), 244.5f, 209.4f, 1.0f)}, false},
    {"overshooting_tops", "Overshooting tops: R=WV6.3-IR10.5, G=IR9.7-IR10.5, B=WV6.3 (inverted)",
     {c(Diff("wv_63", "ir_105"), -23.8f, 6.4f, 1.0f), c(Diff("ir_97", "ir_105"), -29.9f, 23.6f, 1.0f), c(Ch("wv_63"), 244.5f, 191.4f, 1.0f)}, false},
    {"natural_color", "Natural colour: R=NIR1.6, G=VIS0.8, B=VIS0.6 (daytime only)",
     {c(Ch("nir_16"), 0.0f, 100.0f, 1.0f), c(Ch("vis_08"), 0.0f, 100.0f, 1.0f), c(Ch("vis_06"), 0.0f, 100.0f, 1.0f)}, true},
    {"cloud_phase", "Cloud phase: R=NIR1.6, G=NIR2.2, B=VIS0.6 (daytime only)",
     {c(Ch("nir_16"), 0.0f, 50.0f, 1.0f), c(Ch("nir_22"), 0.0f, 50.0f, 1.0f), c(Ch("vis_06"), 0.0f, 100.0f, 1.0f)}, true},
    {"day_microphysics", "Day microphysics: R=VIS0.8, G=NIR1.6, B=IR10.5 (daytime only)",
     {c(Ch("vis_08"), 0.0f, 100.0f, 1.0f), c(Ch("nir_16"), 0.0f, 60.0f, 2.5f), c(Ch("ir_105"), 203.0f, 323.0f, 1.0f)}, true},
    {"cloud_type", "Cloud type: R=NIR1.3, G=VIS0.6, B=NIR1.6 (daytime only)",
     {c(Ch("nir_13"), 0.0f, 10.0f, 1.5f), c(Ch("vis_06"), 0.0f, 80.0f, 0.75f), c(Ch("nir_16"), 0.0f, 80.0f, 1.0f)}, true},
    {"fire_temperature", "Fire temperature: R=IR3.8, G=NIR2.2, B=NIR1.6 (daytime only)",
     {c(Ch("ir_38"), 273.0f, 333.0f, 0.4f), c(Ch("nir_22"), 0.0f, 100.0f, 1.0f), c(Ch("nir_16"), 0.0f, 75.0f, 1.0f)}, true},
    {"snow", "Snow RGB: R=VIS0.8, G=NIR1.6, B=IR3.8 proxy (daytime only)",
     {c(Ch("vis_08"), 0.0f, 100.0f, 1.7f), c(Ch("nir_16"), 0.0f, 70.0f, 1.7f), c(Fn(Func::SnowBlue, "ir_38"), 0.0f, 30.0f, 1.7f)}, true},
    {"true_color", "True colour: R=VIS0.6, G=VIS0.5+15% VIS0.8, B=VIS0.4 (daytime only)",
     {c(Fn(Func::TcRed, "vis_06"), 0.0f, 1.0f, 1.0f), c(Fn(Func::TcGreen, "vis_05"), 0.0f, 1.0f, 1.0f), c(Fn(Func::TcBlue, "vis_04"), 0.0f, 1.0f, 1.0f)}, true},
};

static const Recipe* find_recipe(std::string_view name) {
    string n = norm_name(name);
    for (auto& r : RECIPES)
        if (n == r.name) return &r;
    return nullptr;
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-8.0f * (x - 0.5f))); }
static inline float tc_gamma(float refl) { return std::pow(clampv(refl / 110.0f, 0.0f, 1.0f), 1.0f / 2.3f); }
static inline float eval_func(Func f, float v0, float v1) {
    switch (f) {
        case Func::SnowBlue: return clampv((v0 - 270.0f) * 0.5f, 0.0f, 30.0f);
        case Func::TcRed:
        case Func::TcBlue: return sigmoid(tc_gamma(v0));
        case Func::TcGreen: {
            float g = 0.85f * clampv(v0 / 110.0f, 0.0f, 1.0f) + 0.15f * clampv(v1 / 110.0f, 0.0f, 1.0f);
            return sigmoid(std::pow(g, 1.0f / 2.3f));
        }
        default: return v0;
    }
}
static inline uint8_t stretch_u8(float v, float min, float max, float inv_gamma) {
    float t = clampv((v - min) / (max - min), 0.0f, 1.0f);
    if (inv_gamma != 1.0f) t = std::pow(t, inv_gamma);
    return uint8_t(clampv(t * 255.0f + 0.5f, 0.0f, 255.0f));
}

// ---------------------------------------------------------------------------
// Input discovery & slot grouping
// ---------------------------------------------------------------------------
struct Slot {
    string key;
    std::optional<string> start;
    std::vector<fs::path> files;
};

static bool is_digits(std::string_view s, size_t n) {
    if (s.size() != n) return false;
    for (char ch : s)
        if (ch < '0' || ch > '9') return false;
    return true;
}

static std::pair<std::optional<string>, std::optional<string>> parse_fci_name(const fs::path& p) {
    string fname = p.filename().string();
    std::string_view stem = fname;
    if (ends_with(stem, ".nc")) stem.remove_suffix(3);
    auto toks = split(stem, '_');
    std::vector<string> stamps;
    for (auto& t : toks)
        if (is_digits(t, 14)) stamps.push_back(t);
    std::optional<string> start;
    if (stamps.size() == 1) start = stamps[0];
    if (stamps.size() > 1) start = stamps[1];
    size_t n = toks.size();
    std::optional<string> cycle;
    if (n >= 2 && is_digits(toks[n - 1], 4) && is_digits(toks[n - 2], 4)) cycle = toks[n - 2];
    return {start, cycle};
}

static void collect_inputs(const fs::path& p, bool explicit_, std::vector<fs::path>& out) {
    std::error_code ec;
    if (fs::is_directory(p, ec)) {
        std::vector<fs::path> entries;
        fs::directory_iterator it(p, ec), end;
        if (ec) throw Error(p.string() + ": " + ec.message());
        for (; it != end; it.increment(ec)) {
            if (ec) break;
            entries.push_back(it->path());
        }
        std::sort(entries.begin(), entries.end());
        for (auto& e : entries) collect_inputs(e, false, out);
    } else if (fs::is_regular_file(p, ec)) {
        if (explicit_ || to_lower(p.extension().string()) == ".nc") out.push_back(p);
    } else if (explicit_) {
        throw Error("input not found: " + p.string());
    }
}

static std::vector<Slot> discover_slots(const std::vector<fs::path>& inputs) {
    std::vector<fs::path> files;
    for (auto& p : inputs) collect_inputs(p, true, files);
    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());
    if (files.empty()) throw Error("no .nc files found in the given inputs");
    std::map<string, Slot> groups;
    for (auto& f : files) {
        auto [start, cycle] = parse_fci_name(f);
        string key;
        if (start && cycle && start->size() >= 8)
            key = start->substr(0, 8) + "_" + *cycle;
        else if (start)
            key = *start;
        else
            key = "unknown";
        auto it = groups.find(key);
        if (it == groups.end()) it = groups.emplace(key, Slot{key, std::nullopt, {}}).first;
        Slot& slot = it->second;
        if (start && (!slot.start || *start < *slot.start)) slot.start = start;
        slot.files.push_back(f);
    }
    std::vector<Slot> slots;
    for (auto& kv : groups) slots.push_back(std::move(kv.second));
    std::stable_sort(slots.begin(), slots.end(), [](const Slot& a, const Slot& b) {
        if (a.start != b.start) return a.start < b.start;  // None sorts first, as in Rust
        return a.key < b.key;
    });
    return slots;
}

// ---------------------------------------------------------------------------
// libhdf5 access (only what the reader needs)
// ---------------------------------------------------------------------------
#if defined(H5_VERSION_GE)
#if H5_VERSION_GE(2, 0, 0)
#define FCIRGB_HDF5_2 1
#define FCIRGB_HDF5_DIRECT 1
#elif H5_VERSION_GE(1, 10, 3)
#define FCIRGB_HDF5_DIRECT 1
#endif
#endif

#if defined(H5_VERSION_GE)
#if H5_VERSION_GE(1, 10, 5)
#define FCIRGB_HDF5_CHUNK_INFO 1
#endif
#endif

/// True when this build can fetch raw chunks (HDF5 >= 1.10.3).
#ifdef FCIRGB_HDF5_DIRECT
static constexpr bool HAVE_DIRECT_CHUNK = true;
#else
static constexpr bool HAVE_DIRECT_CHUNK = false;
#endif

/// Reads one raw chunk into `buf` (which must hold the chunk's stored size). Call under H5_LOCK.
static herr_t read_raw_chunk(hid_t ds, const hsize_t off[2], uint32_t* mask, uint8_t* buf, size_t len) {
#if defined(FCIRGB_HDF5_2)
    size_t sz = len;
    return H5Dread_chunk2(ds, H5P_DEFAULT, off, mask, buf, &sz);
#elif defined(FCIRGB_HDF5_DIRECT)
    (void)len;
    return H5Dread_chunk(ds, H5P_DEFAULT, off, mask, buf);
#else
    (void)ds, (void)off, (void)mask, (void)buf, (void)len;
    return -1;
#endif
}

/// Every libhdf5 call made while worker threads run goes through this lock.
static std::mutex H5_LOCK;

static void h5_init() {
    thread_local bool done = false;
    if (!done) {
        // Error stacks are per-thread in thread-safe builds.
        H5open();
        H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
        done = true;
    }
}

/// Owned HDF5 identifier closed with the matching H5*close on destruction.
class Hid {
   public:
    using Closer = herr_t (*)(hid_t);
    Hid() = default;
    Hid(hid_t id, Closer close, const string& what) : id_(id), close_(close) {
        if (id < 0) {
            id_ = -1;
            throw Error("HDF5: cannot open " + what);
        }
    }
    Hid(const Hid&) = delete;
    Hid& operator=(const Hid&) = delete;
    Hid(Hid&& o) noexcept : id_(o.id_), close_(o.close_) { o.id_ = -1; }
    Hid& operator=(Hid&& o) noexcept {
        if (this != &o) {
            reset();
            id_ = o.id_;
            close_ = o.close_;
            o.id_ = -1;
        }
        return *this;
    }
    ~Hid() { reset(); }
    void reset() {
        if (id_ >= 0 && close_) close_(id_);
        id_ = -1;
    }
    hid_t id() const { return id_; }

   private:
    hid_t id_ = -1;
    Closer close_ = nullptr;
};

static bool h5_exists(hid_t loc, const string& path) {
    size_t end = 0;
    for (;;) {
        size_t next = path.find('/', end);
        string prefix = path.substr(0, next == string::npos ? path.size() : next);
        if (H5Lexists(loc, prefix.c_str(), H5P_DEFAULT) <= 0) return false;
        if (next == string::npos) return true;
        end = next + 1;
    }
}

static Hid open_ds(hid_t file, const string& path) { return Hid(H5Dopen2(file, path.c_str(), H5P_DEFAULT), H5Dclose, path); }

static std::vector<double> attr_f64_vec(hid_t obj, const string& name) {
    if (H5Aexists(obj, name.c_str()) <= 0) return {};
    hid_t a = H5Aopen(obj, name.c_str(), H5P_DEFAULT);
    if (a < 0) return {};
    Hid ah(a, H5Aclose, name);
    hid_t sp = H5Aget_space(a);
    if (sp < 0) return {};
    Hid sph(sp, H5Sclose, name);
    hssize_t npts = H5Sget_simple_extent_npoints(sp);
    if (npts <= 0) return {};
    std::vector<double> buf(size_t(npts), 0.0);
    if (H5Aread(a, H5T_NATIVE_DOUBLE, buf.data()) < 0) return {};
    return buf;
}
static std::optional<double> attr_f64(hid_t obj, const string& name) {
    auto v = attr_f64_vec(obj, name);
    if (v.empty()) return std::nullopt;
    return v[0];
}

/// Transfer property list for the small metadata reads. HDF5's default type-conversion buffer is
/// 1 MiB, allocated and zeroed for every converting read (each scalar coefficient, each x/y axis:
/// ~2000 per slot); a 64 KiB buffer gives the same values without that cost (larger reads are
/// simply converted in pieces).
static hid_t small_read_dxpl() {
    static hid_t dxpl = [] {
        hid_t p = H5Pcreate(H5P_DATASET_XFER);
        if (p >= 0 && H5Pset_buffer(p, size_t(64) << 10, nullptr, nullptr) < 0) {
            H5Pclose(p);
            p = H5P_DEFAULT;
        }
        return p < 0 ? hid_t(H5P_DEFAULT) : p;
    }();
    return dxpl;
}

static std::optional<std::vector<double>> read_ds_f64(hid_t file, const string& path) {
    if (!h5_exists(file, path)) return std::nullopt;
    hid_t d = H5Dopen2(file, path.c_str(), H5P_DEFAULT);
    if (d < 0) return std::nullopt;
    Hid ds(d, H5Dclose, path);
    hid_t s = H5Dget_space(d);
    if (s < 0) return std::nullopt;
    Hid sp(s, H5Sclose, path);
    hssize_t n = H5Sget_simple_extent_npoints(s);
    if (n <= 0) return std::nullopt;
    std::vector<double> v(size_t(n), 0.0);
    if (H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, small_read_dxpl(), v.data()) < 0) return std::nullopt;
    return v;
}
static std::optional<double> scalar_f64(hid_t file, const string& path) {
    auto v = read_ds_f64(file, path);
    if (!v || v->empty()) return std::nullopt;
    return (*v)[0];
}

/// A 1-D coordinate dataset with scale_factor / add_offset applied (fill / out of range -> NaN).
/// `name` is relative to `loc`; `shown` is the full path used in messages.
static std::vector<double> read_1d_scaled(hid_t loc, const string& name, const string& shown) {
    if (!h5_exists(loc, name)) throw Error("missing dataset: " + shown);
    hid_t d = H5Dopen2(loc, name.c_str(), H5P_DEFAULT);
    if (d < 0) throw Error("failed reading dataset: " + shown);
    Hid ds(d, H5Dclose, shown);
    std::vector<double> raw;
    {
        hid_t s = H5Dget_space(d);
        if (s < 0) throw Error("failed reading dataset: " + shown);
        Hid sp(s, H5Sclose, shown);
        hssize_t n = H5Sget_simple_extent_npoints(s);
        if (n <= 0) throw Error("failed reading dataset: " + shown);
        raw.assign(size_t(n), 0.0);
        if (H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, small_read_dxpl(), raw.data()) < 0)
            throw Error("failed reading dataset: " + shown);
    }
    double scale = attr_f64(d, "scale_factor").value_or(1.0);
    double off = attr_f64(d, "add_offset").value_or(0.0);
    auto fill = attr_f64(d, "_FillValue");
    auto vr = attr_f64_vec(d, "valid_range");
    for (auto& v : raw) {
        bool bad = !std::isfinite(v) || (fill && *fill == v) || (vr.size() == 2 && (v < vr[0] || v > vr[1]));
        v = bad ? NaN : v * scale + off;
    }
    return raw;
}

static Geos read_projection(hid_t file) {
    Geos d = Geos::mtg();
    const string p = "data/mtg_geos_projection";
    if (!h5_exists(file, p)) return d;
    hid_t id = H5Dopen2(file, p.c_str(), H5P_DEFAULT);
    if (id < 0) return d;
    Hid ds(id, H5Dclose, p);
    double h = attr_f64(id, "perspective_point_height").value_or(d.h);
    double a = attr_f64(id, "semi_major_axis").value_or(d.a);
    double lon0 = attr_f64(id, "longitude_of_projection_origin").value_or(d.lon0);
    if (auto b = attr_f64(id, "semi_minor_axis")) return Geos{h, a, *b, lon0};
    double rf = attr_f64(id, "inverse_flattening").value_or(Geos::MTG_RF);
    return Geos::from_rf(h, a, rf, lon0);
}

static double earth_sun_au(hid_t file) {
    auto v = read_ds_f64(file, "state/celestial/earth_sun_distance");
    if (!v || v->empty()) return 1.0;
    double s = 0.0;
    for (double x : *v) s += x;
    double au = s / double(v->size()) / AU_KM;
    return std::isfinite(au) && au > 0.5 ? au : 1.0;
}

// ---- stored data type -------------------------------------------------------
enum class Kind { U8, I8, U16, I16, U32, I32, F32, F64 };
static size_t kind_size(Kind k) {
    switch (k) {
        case Kind::U8:
        case Kind::I8: return 1;
        case Kind::U16:
        case Kind::I16: return 2;
        case Kind::F64: return 8;
        default: return 4;
    }
}
static hid_t kind_native(Kind k) {
    switch (k) {
        case Kind::U8: return H5T_NATIVE_UINT8;
        case Kind::I8: return H5T_NATIVE_INT8;
        case Kind::U16: return H5T_NATIVE_UINT16;
        case Kind::I16: return H5T_NATIVE_INT16;
        case Kind::U32: return H5T_NATIVE_UINT32;
        case Kind::I32: return H5T_NATIVE_INT32;
        case Kind::F32: return H5T_NATIVE_FLOAT;
        default: return H5T_NATIVE_DOUBLE;
    }
}
static const char* kind_name(Kind k) {
    static const char* n[] = {"uint8", "int8", "uint16", "int16", "uint32", "int32", "float32", "float64"};
    return n[int(k)];
}
static bool kind_has_lut(Kind k) { return k == Kind::U8 || k == Kind::I8 || k == Kind::U16 || k == Kind::I16; }

/// (kind, byte-swap needed) for plain ints/IEEE floats, none otherwise.
static std::optional<std::pair<Kind, bool>> classify_type(hid_t t) {
    H5T_class_t cls = H5Tget_class(t);
    size_t sz = H5Tget_size(t);
    H5T_order_t ord = H5Tget_order(t);
    H5T_order_t native_ord = H5Tget_order(H5T_NATIVE_INT);
    if (sz != 1 && ord != H5T_ORDER_LE && ord != H5T_ORDER_BE) return std::nullopt;
    bool swap = sz > 1 && ord != native_ord;
    if (cls == H5T_INTEGER) {
        if (H5Tget_precision(t) != 8 * sz || H5Tget_offset(t) != 0) return std::nullopt;
        bool sgn = H5Tget_sign(t) == H5T_SGN_2;
        Kind k;
        if (sz == 1) k = sgn ? Kind::I8 : Kind::U8;
        else if (sz == 2) k = sgn ? Kind::I16 : Kind::U16;
        else if (sz == 4) k = sgn ? Kind::I32 : Kind::U32;
        else return std::nullopt;
        return std::make_pair(k, swap);
    }
    if (cls == H5T_FLOAT) {
        auto eq = [&](hid_t g) { return H5Tequal(t, g) > 0; };
        if (sz == 4 && (eq(H5T_IEEE_F32LE) || eq(H5T_IEEE_F32BE))) return std::make_pair(Kind::F32, swap);
        if (sz == 8 && (eq(H5T_IEEE_F64LE) || eq(H5T_IEEE_F64BE))) return std::make_pair(Kind::F64, swap);
    }
    return std::nullopt;
}

// ---- calibration ------------------------------------------------------------
struct Calib {
    double scale = 0, off = 0;
    std::optional<double> fill;
    std::optional<std::pair<double, double>> vr;
    bool refl = false;
    double cesi = 0, sed = 0, vc = 0, a = 0, b = 0, c1 = 0, c2 = 0;

    inline float apply(double v) const {
        bool bad = !std::isfinite(v) || (fill && *fill == v) || (vr && (v < vr->first || v > vr->second));
        if (bad) return NaNf;
        double r = v * scale + off;
        return refl ? float(rad_to_refl(r, cesi, sed)) : float(rad_to_bt(r, vc, a, b, c1, c2));
    }
    bool operator==(const Calib& o) const {
        return scale == o.scale && off == o.off && fill == o.fill && vr == o.vr && refl == o.refl && cesi == o.cesi &&
               sed == o.sed && vc == o.vc && a == o.a && b == o.b && c1 == o.c1 && c2 == o.c2;
    }
};

static std::vector<float> build_lut(Kind k, const Calib& cal) {
    int lo, n;
    switch (k) {
        case Kind::U8: lo = 0, n = 256; break;
        case Kind::I8: lo = -128, n = 256; break;
        case Kind::U16: lo = 0, n = 65536; break;
        case Kind::I16: lo = -32768, n = 65536; break;
        default: return {};
    }
    std::vector<float> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[size_t(i)] = cal.apply(double(lo + i));
    return v;
}

// ---- per (file, channel) dataset metadata -----------------------------------
struct DsMeta {
    size_t ch_idx = 0;
    Hid ds, fspace;
    int64_t start_row = 0;
    size_t nrows = 0, ncols = 0;
    std::vector<double> x, y;
    Calib cal;
    Kind kind = Kind::F64;
    bool swap = false, chunked = false;
    hsize_t cdims[2] = {0, 0};
    std::vector<int> filters;
    bool direct = false;
    std::optional<size_t> lut;
    size_t grid_row0 = 0;
    /// Read from an HRFI group (`data/<ch>_hr/...`).
    bool hr = false;
    /// Index of the file in load_slot's list.
    size_t file_idx = 0;
    /// "data/<ch>/measured"; `x` is read only for the chunk file that defines the grid.
    string base;
};

struct Layout {
    Kind kind;
    bool swap, chunked;
    hsize_t cdims[2];
    std::vector<std::pair<int, string>> filters;
    bool direct;
    string why_not;
};

static Layout inspect_layout(hid_t ds) {
    Hid t(H5Dget_type(ds), H5Tclose, "dtype");
    auto typed = classify_type(t.id());
    Layout l{};
    l.kind = typed ? typed->first : Kind::F64;  // let HDF5 convert to double
    l.swap = typed ? typed->second : false;
    Hid dcpl(H5Dget_create_plist(ds), H5Pclose, "dcpl");
    l.cdims[0] = l.cdims[1] = 0;
    l.chunked = H5Pget_layout(dcpl.id()) == H5D_CHUNKED && H5Pget_chunk(dcpl.id(), 2, l.cdims) == 2;
    int nf = std::max(0, H5Pget_nfilters(dcpl.id()));
    for (int i = 0; i < nf; ++i) {
        unsigned flags = 0, cfg = 0;
        size_t ncd = 0;
        char name[64] = {0};
        H5Z_filter_t f = H5Pget_filter2(dcpl.id(), unsigned(i), &flags, &ncd, nullptr, sizeof name, name, &cfg);
        string nm(name);
        if (f != H5Z_FILTER_DEFLATE && f != H5Z_FILTER_SHUFFLE && f != H5Z_FILTER_FLETCHER32)
            l.why_not = fmt("filter %d (%s)", int(f), nm.c_str());
        l.filters.emplace_back(int(f), nm);
    }
    l.direct = l.chunked && typed.has_value() && l.why_not.empty();
    if (!l.chunked)
        l.why_not = "not chunked";
    else if (!typed)
        l.why_not = "unsupported dtype";
    if (l.direct && !HAVE_DIRECT_CHUNK) {
        l.direct = false;
        l.why_not = "HDF5 < 1.10.3 (no H5Dread_chunk)";
    }
    return l;
}

static std::optional<DsMeta> read_meta(hid_t file, const string& ch, size_t ch_idx, double sed) {
    string base = "data/" + ch + "/measured";
    string rad_path = base + "/effective_radiance";
    if (!h5_exists(file, rad_path)) return std::nullopt;
    DsMeta m;
    m.base = base;
    // Everything else is looked up relative to the channel group (one path walk, not one per name).
    Hid grp(H5Gopen2(file, base.c_str(), H5P_DEFAULT), H5Gclose, base);
    hid_t g = grp.id();
    m.ds = Hid(H5Dopen2(g, "effective_radiance", H5P_DEFAULT), H5Dclose, rad_path);
    m.fspace = Hid(H5Dget_space(m.ds.id()), H5Sclose, rad_path);
    hsize_t dims[2] = {0, 0};
    if (H5Sget_simple_extent_ndims(m.fspace.id()) != 2) throw Error(rad_path + ": expected 2-D dataset");
    H5Sget_simple_extent_dims(m.fspace.id(), dims, nullptr);
    m.nrows = size_t(dims[0]);
    m.ncols = size_t(dims[1]);

    hid_t d = m.ds.id();
    auto vr = attr_f64_vec(d, "valid_range");
    m.cal.scale = attr_f64(d, "scale_factor").value_or(1.0);
    m.cal.off = attr_f64(d, "add_offset").value_or(0.0);
    m.cal.fill = attr_f64(d, "_FillValue");
    if (vr.size() == 2) m.cal.vr = std::make_pair(vr[0], vr[1]);
    m.cal.refl = is_reflective(ch);
    m.cal.sed = 1.0;
    // x: only its length here (load_slot reads the values from the one file that defines the grid).
    size_t nx = 0;
    {
        if (!h5_exists(g, "x")) throw Error("missing dataset: " + base + "/x");
        hid_t d = H5Dopen2(g, "x", H5P_DEFAULT);
        if (d < 0) throw Error("failed reading dataset: " + base + "/x");
        Hid xd(d, H5Dclose, base + "/x");
        Hid sp(H5Dget_space(d), H5Sclose, base + "/x");
        hssize_t n = H5Sget_simple_extent_npoints(sp.id());
        if (n <= 0) throw Error("failed reading dataset: " + base + "/x");
        nx = size_t(n);
    }
    m.y = read_1d_scaled(g, "y", base + "/y");
    if (nx != m.ncols || m.y.size() != m.nrows) throw Error(base + ": x/y coordinate lengths mismatch");
    string sr_path = base + "/start_position_row";
    auto sr = scalar_f64(g, "start_position_row");
    if (!sr) throw Error(sr_path + " missing");
    m.start_row = int64_t(*sr);
    auto req = [&](const char* suffix) {
        auto v = scalar_f64(g, suffix);
        if (!v) throw Error("missing " + base + "/" + suffix);
        return *v;
    };
    if (m.cal.refl) {
        m.cal.cesi = req("channel_effective_solar_irradiance");
        m.cal.sed = sed;
    } else {
        m.cal.vc = req("radiance_to_bt_conversion_coefficient_wavenumber");
        m.cal.a = req("radiance_to_bt_conversion_coefficient_a");
        m.cal.b = req("radiance_to_bt_conversion_coefficient_b");
        m.cal.c1 = req("radiance_to_bt_conversion_constant_c1");
        m.cal.c2 = req("radiance_to_bt_conversion_constant_c2");
    }
    Layout lay = inspect_layout(d);
    m.ch_idx = ch_idx;
    m.kind = lay.kind;
    m.swap = lay.swap;
    m.chunked = lay.chunked;
    m.cdims[0] = lay.cdims[0];
    m.cdims[1] = lay.cdims[1];
    for (auto& f : lay.filters) m.filters.push_back(f.first);
    m.direct = lay.direct;
    return m;
}

// ---- decoding helpers ---------------------------------------------------------
template <class T>
static inline T load(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
static inline uint16_t bswap16(uint16_t v) { return __builtin_bswap16(v); }
static inline uint32_t bswap32(uint32_t v) { return __builtin_bswap32(v); }
static inline uint64_t bswap64(uint64_t v) { return __builtin_bswap64(v); }

static void convert_span(Kind k, const uint8_t* src, size_t n, bool swap, const float* lut, const Calib& cal,
                         float* dst) {
    switch (k) {
        case Kind::U8:
            for (size_t i = 0; i < n; ++i) dst[i] = lut[src[i]];
            break;
        case Kind::I8:
            for (size_t i = 0; i < n; ++i) dst[i] = lut[size_t(int(int8_t(src[i])) + 128)];
            break;
        case Kind::U16:
            if (swap)
                for (size_t i = 0; i < n; ++i) dst[i] = lut[bswap16(load<uint16_t>(src + 2 * i))];
            else
                for (size_t i = 0; i < n; ++i) dst[i] = lut[load<uint16_t>(src + 2 * i)];
            break;
        case Kind::I16:
            for (size_t i = 0; i < n; ++i) {
                uint16_t u = load<uint16_t>(src + 2 * i);
                if (swap) u = bswap16(u);
                dst[i] = lut[size_t(int(int16_t(u)) + 32768)];
            }
            break;
        case Kind::U32:
        case Kind::I32:
        case Kind::F32:
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = load<uint32_t>(src + 4 * i);
                if (swap) u = bswap32(u);
                double v;
                if (k == Kind::U32) v = double(u);
                else if (k == Kind::I32) v = double(int32_t(u));
                else {
                    float f;
                    std::memcpy(&f, &u, 4);
                    v = double(f);
                }
                dst[i] = cal.apply(v);
            }
            break;
        case Kind::F64:
            for (size_t i = 0; i < n; ++i) {
                uint64_t u = load<uint64_t>(src + 8 * i);
                if (swap) u = bswap64(u);
                double v;
                std::memcpy(&v, &u, 8);
                dst[i] = cal.apply(v);
            }
            break;
    }
}

static void unshuffle(const uint8_t* src, size_t n, size_t esz, uint8_t* dst) {
    if (esz <= 1) {
        std::memcpy(dst, src, n);
        return;
    }
    size_t nel = n / esz;
    if (esz == 2) {
        const uint8_t* s0 = src;
        const uint8_t* s1 = src + nel;
        for (size_t i = 0; i < nel; ++i) {
            dst[2 * i] = s0[i];
            dst[2 * i + 1] = s1[i];
        }
    } else {
        for (size_t b = 0; b < esz; ++b) {
            const uint8_t* s = src + b * nel;
            for (size_t i = 0; i < nel; ++i) dst[i * esz + b] = s[i];
        }
    }
    std::memcpy(dst + nel * esz, src + nel * esz, n - nel * esz);  // trailing partial element
}

/// One HDF5 chunk (or row block) to read. `rs..re` x `cs..ce` is the part of it (relative to
/// r0/c0) that falls inside the channel's cropped grid and is written there.
struct Task {
    size_t meta, r0, c0, nr, nc, rs, re, cs, ce;
    /// Where the chunk's stored bytes are in the file (direct path with HDF5 >= 1.10.5):
    /// located = looked up; addr == UINT64_MAX means never written (fill value).
    bool located = false;
    uint64_t addr = 0, size = 0;
    unsigned mask = 0;
};

struct LoadStats {
    /// Channels taken from HRFI files.
    std::vector<string> hrfi;
    double meta_s = 0, data_s = 0;
    size_t tasks = 0, skipped = 0, direct = 0, fallback = 0;
    uint64_t raw_bytes = 0;
};

/// Scan-angle rectangle (CGMS convention: east and north positive) plus a safety margin.
struct ScanWindow {
    bool any;
    double xmin, xmax, ymin, ymax, margin;
};

/// Scan-angle extent sampled by the renderer for a Merc / LatLon grid, estimated on a lattice and
/// padded by the largest jump between neighbouring lattice samples. For a Geos grid it is the
/// grid's own extent.
static ScanWindow compute_scan_window(const Geos& p, const OutGrid& out) {
    if (out.proj == Proj::Geos) {
        auto e = out.extent_native();
        return ScanWindow{true, e[0], e[2], e[1], e[3], 0.0};
    }
    size_t w = out.width, h = out.height;
    size_t step = std::max<size_t>(std::max(w, h) / 1024, 1);
    std::vector<size_t> ci, rj;
    for (size_t i = 0; i < w; i += step) ci.push_back(i);
    if (ci.back() != w - 1) ci.push_back(w - 1);
    for (size_t j = 0; j < h; j += step) rj.push_back(j);
    if (rj.back() != h - 1) rj.push_back(h - 1);
    std::vector<ColTrig> cols;
    cols.reserve(ci.size());
    for (size_t i : ci) cols.push_back(p.col_trig(out.lon_of_col(i)));
    std::vector<double> px(ci.size(), NaN), py(ci.size(), NaN);
    ScanWindow win{false, 1e9, -1e9, 1e9, -1e9, 0.0};
    for (size_t j : rj) {
        RowTrig rt = p.row_trig(out.lat_of_row(j));
        double lx = NaN, ly = NaN;
        for (size_t k = 0; k < ci.size(); ++k) {
            double x = NaN, y = NaN, sx, sy;
            if (p.scan_from(rt, cols[k], sx, sy)) {
                x = sx;
                y = sy;
                win.any = true;
                win.xmin = fmin_(win.xmin, x);
                win.xmax = fmax_(win.xmax, x);
                win.ymin = fmin_(win.ymin, y);
                win.ymax = fmax_(win.ymax, y);
                if (std::isfinite(lx)) win.margin = fmax_(fmax_(win.margin, std::fabs(x - lx)), std::fabs(y - ly));
                if (std::isfinite(px[k]))
                    win.margin = fmax_(fmax_(win.margin, std::fabs(x - px[k])), std::fabs(y - py[k]));
            }
            px[k] = x;
            py[k] = y;
            lx = x;
            ly = y;
        }
    }
    return win;
}

using CullFn = std::function<ScanWindow(const Geos&)>;

struct Loaded {
    Geos params;
    GridMap grids;
    LoadStats st;
};

static Loaded load_slot(const std::vector<fs::path>& files, const std::vector<string>& channels, bool flip_x,
                        const CullFn* cull, bool hrfi) {
    auto t0 = Clock::now();
    h5_init();
    LoadStats st;

    Hid fapl(H5Pcreate(H5P_FILE_ACCESS), H5Pclose, "fapl");
    H5Pset_cache(fapl.id(), 0, 12421, size_t(64) << 20, 1.0);

    // ---------- phase 1: serial metadata pass ----------
    std::vector<Hid> open_files;
    open_files.reserve(files.size());
    std::vector<DsMeta> metas;
    Geos params = Geos::mtg();
    bool have_proj = false;
    for (auto& f : files) {
        hid_t fid = H5Fopen(f.c_str(), H5F_ACC_RDONLY, fapl.id());
        if (fid < 0) throw Error("failed opening HDF5/NetCDF file: " + f.string());
        Hid file(fid, H5Fclose, "file");
        try {
            if (!have_proj && h5_exists(fid, "data/mtg_geos_projection")) {
                params = read_projection(fid);
                have_proj = true;
            }
            double sed = earth_sun_au(fid);
            for (size_t k = 0; k < channels.size(); ++k) {
                const string& ch = channels[k];
                if (hrfi) {
                    if (auto m = read_meta(fid, ch + "_hr", k, sed)) {
                        m->hr = true;
                        m->file_idx = open_files.size();
                        metas.push_back(std::move(*m));
                    }
                }
                if (auto m = read_meta(fid, ch, k, sed)) {
                    m->file_idx = open_files.size();
                    metas.push_back(std::move(*m));
                }
            }
        } catch (const Error& e) {
            throw Error(f.string() + ": " + e.what());
        }
        open_files.push_back(std::move(file));
    }

    // A channel present in HRFI files is taken from HRFI only (never mixed with FDHSI chunks).
    std::vector<bool> use_hr(channels.size(), false);
    for (auto& m : metas)
        if (m.hr) use_hr[m.ch_idx] = true;
    metas.erase(std::remove_if(metas.begin(), metas.end(), [&](const DsMeta& m) { return m.hr != use_hr[m.ch_idx]; }),
                metas.end());
    for (size_t k = 0; k < channels.size(); ++k)
        if (use_hr[k]) st.hrfi.push_back(channels[k]);

    // Needed scan-angle window, converted to the file's x convention.
    std::optional<ScanWindow> win;
    if (cull) {
        ScanWindow w = (*cull)(params);
        if (flip_x) {
            double a = -w.xmax, b = -w.xmin;
            w.xmin = a;
            w.xmax = b;
        }
        win = w;
    }

    // Lookup tables, de-duplicated (IR coefficients are usually identical across chunk files).
    std::vector<std::pair<Kind, Calib>> lut_keys;
    for (auto& m : metas) {
        if (!kind_has_lut(m.kind)) continue;
        size_t idx = lut_keys.size();
        for (size_t i = 0; i < lut_keys.size(); ++i)
            if (lut_keys[i].first == m.kind && lut_keys[i].second == m.cal) {
                idx = i;
                break;
            }
        if (idx == lut_keys.size()) lut_keys.emplace_back(m.kind, m.cal);
        m.lut = idx;
    }
    std::vector<std::vector<float>> luts(lut_keys.size());
    par_for(lut_keys.size(), [&](size_t i, size_t) { luts[i] = build_lut(lut_keys[i].first, lut_keys[i].second); });

    // Channel grids (geometry from the first chunk file by start row).
    std::vector<Grid> grids(channels.size());
    std::vector<std::array<size_t, 4>> crops(channels.size());
    for (size_t k = 0; k < channels.size(); ++k) {
        const string& ch = channels[k];
        std::vector<size_t> idx;
        for (size_t i = 0; i < metas.size(); ++i)
            if (metas[i].ch_idx == k) idx.push_back(i);
        if (idx.empty()) throw Error(fmt("channel %s not found in any of the %zu input files", ch.c_str(), files.size()));
        std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return metas[a].start_row < metas[b].start_row; });
        DsMeta& m0 = metas[idx[0]];
        try {
            m0.x = read_1d_scaled(open_files[m0.file_idx].id(), m0.base + "/x", m0.base + "/x");
        } catch (const Error& e) {
            throw Error(files[m0.file_idx].string() + ": " + e.what());
        }
        size_t ncols = m0.ncols;
        if (ncols < 2 || m0.nrows < 2) throw Error(ch + ": chunk too small");
        double dx = (m0.x[ncols - 1] - m0.x[0]) / double(ncols - 1);
        double dy = (m0.y[m0.nrows - 1] - m0.y[0]) / double(m0.nrows - 1);
        double x0 = m0.x[0];
        double y0 = m0.y[0];
        if (flip_x) {
            x0 = -x0;
            dx = -dx;
        }
        int64_t min_start = m0.start_row;
        std::vector<double> x_cols = m0.x;  // column coordinates (file convention), shared by all chunk files
        size_t total = 0;
        for (size_t i : idx) {
            DsMeta& m = metas[i];
            if (m.ncols != ncols) throw Error(ch + ": mismatched chunk widths");
            m.grid_row0 = size_t(m.start_row - min_start);
            total = std::max(total, m.grid_row0 + m.nrows);
            double expect_y = y0 + double(m.grid_row0) * dy;
            if (std::fabs(m.y[0] - expect_y) > 0.05 * std::fabs(dy))
                std::fprintf(stderr, "warning: %s: chunk at row %lld offset from expected y\n", ch.c_str(),
                             (long long)m.start_row);
        }
        // Crop to the rows/columns the output can sample (window + margin); full grid without a window.
        size_t r_lo = 0, r_hi = total, c_lo = 0, c_hi = ncols;  // half-open
        if (win) {
            const ScanWindow& w = *win;
            double pad = w.margin + 3.0 * fmax_(std::fabs(dx), std::fabs(dy));
            auto inside = [&](double v, double lo, double hi) { return !std::isfinite(v) || (v >= lo - pad && v <= hi + pad); };
            std::vector<size_t> cols;
            if (w.any)
                for (size_t cc = 0; cc < ncols; ++cc)
                    if (inside(x_cols[cc], w.xmin, w.xmax)) cols.push_back(cc);
            size_t rlo = SIZE_MAX, rhi = 0;
            if (w.any) {
                for (size_t i : idx) {
                    const DsMeta& m = metas[i];
                    for (size_t r = 0; r < m.nrows; ++r)
                        if (inside(m.y[r], w.ymin, w.ymax)) {
                            rlo = std::min(rlo, m.grid_row0 + r);
                            rhi = std::max(rhi, m.grid_row0 + r + 1);
                        }
                }
            }
            if (cols.empty() || rlo == SIZE_MAX) {
                r_lo = r_hi = c_lo = c_hi = 0;
            } else {
                r_lo = rlo;
                r_hi = rhi;
                c_lo = cols.front();
                c_hi = cols.back() + 1;
            }
        }
        size_t nr_c = r_hi - r_lo, nc_c = c_hi - c_lo;
        // Uninitialised allocation: every cell is written below (NaN for gaps between chunk files).
        Grid& g = grids[k];
        g.data.resize(nr_c * nc_c);
        std::vector<bool> covered(total, false);
        for (size_t i : idx)
            for (size_t r = metas[i].grid_row0; r < metas[i].grid_row0 + metas[i].nrows; ++r) covered[r] = true;
        for (size_t r = r_lo; r < r_hi; ++r)
            if (!covered[r]) std::fill_n(g.data.data() + (r - r_lo) * nc_c, nc_c, NaNf);
        g.ncols = nc_c;
        g.nrows = nr_c;
        g.x0 = x0 + double(c_lo) * dx;
        g.dx = dx;
        g.y0 = y0 + double(r_lo) * dy;
        g.dy = dy;
        crops[k] = {r_lo, r_hi, c_lo, c_hi};
    }

    // Work items: one per HDF5 chunk (or per row block for contiguous datasets) that overlaps the
    // channel's cropped grid; chunks outside it are never read.
    std::vector<Task> tasks;
    size_t n_outside = 0;
    for (size_t i = 0; i < metas.size(); ++i) {
        const DsMeta& m = metas[i];
        size_t tr = m.chunked ? size_t(m.cdims[0]) : std::max<size_t>((size_t(4) << 20) / std::max<size_t>(m.ncols, 1), 1);
        size_t tc = m.chunked ? size_t(m.cdims[1]) : m.ncols;
        auto [r_lo, r_hi, c_lo, c_hi] = crops[m.ch_idx];
        for (size_t r0 = 0; r0 < m.nrows; r0 += tr) {
            for (size_t c0 = 0; c0 < m.ncols; c0 += tc) {
                size_t nr = std::min(tr, m.nrows - r0), nc = std::min(tc, m.ncols - c0);
                size_t g0 = m.grid_row0 + r0;  // first global row of this chunk
                auto sat = [](size_t a, size_t b) { return a > b ? a - b : 0; };
                size_t rs = sat(std::max(r_lo, g0), g0), re = sat(std::min(r_hi, g0 + nr), g0);
                size_t cs = sat(std::max(c_lo, c0), c0), ce = sat(std::min(c_hi, c0 + nc), c0);
                if (rs >= re || cs >= ce) {
                    ++n_outside;
                    continue;
                }
                tasks.push_back(Task{i, r0, c0, nr, nc, rs, re, cs, ce, false, 0, 0, 0});
            }
        }
    }
    std::stable_sort(tasks.begin(), tasks.end(), [](const Task& a, const Task& b) { return b.nr * b.nc < a.nr * a.nc; });  // big first
    auto t1 = Clock::now();
    st.meta_s = std::chrono::duration<double>(t1 - t0).count();

    // ---------- phase 2: parallel fetch + decode ----------
    // Where possible, look up each needed chunk's file offset, size and filter mask once (cheap
    // index lookups), so the workers can read the stored bytes with pread(), without libhdf5 and
    // without the lock: reading, inflating and calibrating then all run in parallel.
    // (Without it, e.g. HDF5 < 1.10.5, each chunk is fetched with H5Dread_chunk under the lock.)
    struct Fd {
        int fd = -1;
        uint64_t base = 0;  // HDF5 addresses are relative to the base address (= user block size)
        ~Fd() {
            if (fd >= 0) ::close(fd);
        }
    };
    std::vector<Fd> fds(files.size());
#ifdef FCIRGB_HDF5_CHUNK_INFO
    {
        std::vector<char> want(files.size(), 0);
        for (auto& t : tasks)
            if (metas[t.meta].direct) want[metas[t.meta].file_idx] = 1;
        for (size_t f = 0; f < files.size(); ++f) {
            if (!want[f]) continue;
            hid_t fcpl = H5Fget_create_plist(open_files[f].id());
            hsize_t ub = 0;
            bool ok = fcpl >= 0 && H5Pget_userblock(fcpl, &ub) >= 0;
            if (fcpl >= 0) H5Pclose(fcpl);
            if (!ok) continue;
            fds[f].base = ub;
            fds[f].fd = ::open(files[f].c_str(), O_RDONLY | O_CLOEXEC);
        }
        for (auto& t : tasks) {
            const DsMeta& m = metas[t.meta];
            if (!m.direct || fds[m.file_idx].fd < 0) continue;
            hsize_t off[2] = {hsize_t(t.r0), hsize_t(t.c0)};
            unsigned mask = 0;
            haddr_t addr = HADDR_UNDEF;
            hsize_t size = 0;
            if (H5Dget_chunk_info_by_coord(m.ds.id(), off, &mask, &addr, &size) < 0) continue;  // -> H5Dread_chunk
            t.located = true;
            t.mask = mask;
            t.size = size;
            t.addr = (addr == HADDR_UNDEF || size == 0) ? UINT64_MAX : uint64_t(addr) + fds[m.file_idx].base;
        }
    }
#endif
    std::atomic<size_t> n_direct{0}, n_fallback{0};
    std::atomic<uint64_t> n_bytes{0};
    struct Scratch {
        BVec a, b;
        libdeflate_decompressor* inf = nullptr;
        ~Scratch() {
            if (inf) libdeflate_free_decompressor(inf);
        }
    };
    std::vector<Scratch> scratch(pool().size());

    par_for(tasks.size(), [&](size_t ti, size_t wid) {
        const Task& t = tasks[ti];
        Scratch& sc = scratch[wid];
        const DsMeta& m = metas[t.meta];
        Grid& g = grids[m.ch_idx];
        size_t gnc = g.ncols;
        float* base = g.data.data();
        size_t r_lo = crops[m.ch_idx][0], c_lo = crops[m.ch_idx][2];
        const float* lut = m.lut ? luts[*m.lut].data() : nullptr;
        size_t wn = t.ce - t.cs;
        // Tasks write disjoint rectangles of the grid. `r` is a row of the chunk (rs..re).
        auto out_row = [&](size_t r) { return base + (m.grid_row0 + t.r0 + r - r_lo) * gnc + t.c0 + t.cs - c_lo; };
        auto fill_nan = [&] {
            for (size_t r = t.rs; r < t.re; ++r) std::fill_n(out_row(r), wn, NaNf);
        };
        const string& chname = channels[m.ch_idx];
        size_t esz = kind_size(m.kind);

        if (m.direct) {
            size_t full = size_t(m.cdims[0] * m.cdims[1]) * esz;
            hsize_t off[2] = {hsize_t(t.r0), hsize_t(t.c0)};
            hsize_t nbytes = 0;
            uint32_t mask = 0;
            if (t.located) {
                if (t.addr == UINT64_MAX) {
                    fill_nan();  // never written -> fill value
                    n_direct.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                nbytes = t.size;
                mask = t.mask;
                if (sc.a.size() < nbytes) sc.a.resize(size_t(nbytes));
                int fd = fds[m.file_idx].fd;
                size_t got = 0;
                while (got < nbytes) {
                    ssize_t k = ::pread(fd, sc.a.data() + got, size_t(nbytes) - got, off_t(t.addr + got));
                    if (k < 0 && errno == EINTR) continue;
                    if (k <= 0) throw Error(chname + ": reading chunk failed: " + (k < 0 ? std::strerror(errno) : "unexpected end of file"));
                    got += size_t(k);
                }
            } else {
                std::unique_lock<std::mutex> lk(H5_LOCK);
                h5_init();
                bool ok = H5Dget_chunk_storage_size(m.ds.id(), off, &nbytes) >= 0;
                if (!ok || nbytes == 0) {
                    lk.unlock();
                    fill_nan();  // never written -> fill value
                    n_direct.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                if (sc.a.size() < nbytes) sc.a.resize(size_t(nbytes));
                if (read_raw_chunk(m.ds.id(), off, &mask, sc.a.data(), size_t(nbytes)) < 0)
                    throw Error(chname + ": H5Dread_chunk failed");
            }
            n_bytes.fetch_add(nbytes, std::memory_order_relaxed);

            // Undo the filter pipeline in reverse order.
            size_t n = size_t(nbytes);
            bool in_a = true;
            for (size_t fi = m.filters.size(); fi-- > 0;) {
                if (mask & (1u << fi)) continue;  // filter skipped for this chunk
                BVec& src = in_a ? sc.a : sc.b;
                BVec& dst = in_a ? sc.b : sc.a;
                switch (m.filters[fi]) {
                    case H5Z_FILTER_FLETCHER32:
                        if (n < 4) throw Error(chname + ": fletcher32: short chunk");
                        n -= 4;
                        break;
                    case H5Z_FILTER_DEFLATE: {
                        if (dst.size() < full) dst.resize(full);
                        if (!sc.inf) sc.inf = libdeflate_alloc_decompressor();
                        size_t got = 0;
                        auto rc = libdeflate_zlib_decompress(sc.inf, src.data(), n, dst.data(), full, &got);
                        if (rc != LIBDEFLATE_SUCCESS) throw Error(fmt("%s: inflate: error %d", chname.c_str(), int(rc)));
                        n = got;
                        in_a = !in_a;
                        break;
                    }
                    case H5Z_FILTER_SHUFFLE:
                        if (dst.size() < n) dst.resize(n);
                        unshuffle(src.data(), n, esz, dst.data());
                        in_a = !in_a;
                        break;
                    default: throw Error(chname + ": unexpected filter");
                }
            }
            if (n < full) throw Error(chname + ": decoded chunk is smaller than expected");
            const uint8_t* cur = in_a ? sc.a.data() : sc.b.data();
            size_t stride = size_t(m.cdims[1]) * esz;
            for (size_t r = t.rs; r < t.re; ++r) {
                size_t o = r * stride + t.cs * esz;
                convert_span(m.kind, cur + o, wn, m.swap, lut, m.cal, out_row(r));
            }
            n_direct.fetch_add(1, std::memory_order_relaxed);
            return;
        }

        // Fallback: HDF5 decodes the needed part of this block into the native stored type.
        size_t hn = t.re - t.rs;
        size_t need = hn * wn * esz;
        if (sc.a.size() < need) sc.a.resize(need);
        {
            std::lock_guard<std::mutex> lk(H5_LOCK);
            h5_init();
            hsize_t start[2] = {hsize_t(t.r0 + t.rs), hsize_t(t.c0 + t.cs)};
            hsize_t count[2] = {hsize_t(hn), hsize_t(wn)};
            H5Sselect_hyperslab(m.fspace.id(), H5S_SELECT_SET, start, nullptr, count, nullptr);
            Hid ms(H5Screate_simple(2, count, nullptr), H5Sclose, "memspace");
            if (H5Dread(m.ds.id(), kind_native(m.kind), ms.id(), m.fspace.id(), H5P_DEFAULT, sc.a.data()) < 0)
                throw Error(chname + ": H5Dread failed");
        }
        size_t row = wn * esz;
        for (size_t k = 0; k < hn; ++k) convert_span(m.kind, sc.a.data() + k * row, wn, false, lut, m.cal, out_row(t.rs + k));
        n_fallback.fetch_add(1, std::memory_order_relaxed);
    });

    {
        std::lock_guard<std::mutex> lk(H5_LOCK);
        metas.clear();  // close datasets before files
        open_files.clear();
    }

    st.data_s = secs_since(t1);
    st.tasks = tasks.size() + n_outside;
    st.skipped = n_outside;
    st.direct = n_direct.load();
    st.fallback = n_fallback.load();
    st.raw_bytes = n_bytes.load();
    Loaded out{params, {}, std::move(st)};
    for (size_t k = 0; k < channels.size(); ++k) out.grids.emplace(channels[k], std::move(grids[k]));
    return out;
}

static string describe_file(const fs::path& p) {
    h5_init();
    hid_t fid = H5Fopen(p.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (fid < 0) throw Error("failed opening file: " + p.string());
    Hid file(fid, H5Fclose, "file");
    Geos pr = read_projection(fid);
    string s = "projection: h=" + fmt_f64(pr.h) + " a=" + fmt_f64(pr.a) + fmt(" b=%.4f lon0=%.4f\n", pr.b, pr.lon0);
    bool any = false;
    std::vector<string> names;
    for (auto c : ALL_CHANNELS) {
        names.emplace_back(c);
        names.push_back(string(c) + "_hr");
    }
    for (auto& ch : names) {
        string path = "data/" + ch + "/measured/effective_radiance";
        if (!h5_exists(fid, path)) continue;
        any = true;
        Hid ds = open_ds(fid, path);
        hsize_t dims[2] = {0, 0};
        {
            Hid sp(H5Dget_space(ds.id()), H5Sclose, path);
            H5Sget_simple_extent_dims(sp.id(), dims, nullptr);
        }
        s += fmt("  %-7s shape=[%llu, %llu]", ch.c_str(), (unsigned long long)dims[0], (unsigned long long)dims[1]);
        if (auto sr = scalar_f64(fid, "data/" + ch + "/measured/start_position_row"))
            s += fmt(" start_position_row=%lld", (long long)int64_t(*sr));
        Layout l = inspect_layout(ds.id());
        s += string(" dtype=") + kind_name(l.kind);
        s += l.chunked ? fmt(" chunks=[%llu, %llu]", (unsigned long long)l.cdims[0], (unsigned long long)l.cdims[1])
                       : string(" contiguous");
        std::vector<string> fl;
        for (auto& [f, n] : l.filters) {
            if (f == H5Z_FILTER_DEFLATE) fl.push_back("deflate");
            else if (f == H5Z_FILTER_SHUFFLE) fl.push_back("shuffle");
            else if (f == H5Z_FILTER_FLETCHER32) fl.push_back("fletcher32");
            else fl.push_back(fmt("%d:%s", f, n.c_str()));
        }
        s += " filters=[" + join(fl, ",") + "] path=" + (l.direct ? string("direct") : "fallback (" + l.why_not + ")") + "\n";
    }
    if (!any) s += "  (no /data/<channel>/measured/effective_radiance found)\n";
    return s;
}

// ---------------------------------------------------------------------------
// Sun position, solar-zenith correction, day/night weight
// ---------------------------------------------------------------------------
/// Days since 1970-01-01 for a proleptic Gregorian date.
static int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}
static int64_t days_from_civil(int64_t y, int64_t m, int64_t d) {
    y = m <= 2 ? y - 1 : y;
    int64_t era = floor_div(y, 400);
    int64_t yoe = y - era * 400;
    int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

/// Sun geometry for one instant (NOAA general solar position formulas, ~0.1 degree accuracy).
struct Sun {
    double sin_decl, cos_decl;
    /// UTC minutes after midnight plus the equation of time.
    double t_min;

    /// `stamp` = "YYYYMMDDhhmmss" (UTC), shifted by `offset_s` seconds.
    static std::optional<Sun> at(std::string_view stamp, double offset_s) {
        if (!is_digits(stamp, 14)) return std::nullopt;
        auto n = [&](size_t a, size_t b) { return int64_t(std::stoll(string(stamp.substr(a, b - a)))); };
        int64_t y = n(0, 4), mo = n(4, 6), d = n(6, 8), hh = n(8, 10), mi = n(10, 12), ss = n(12, 14);
        double secs = double(days_from_civil(y, mo, d)) * 86400.0 + double(hh * 3600 + mi * 60 + ss) + offset_s;
        double days = std::floor(secs / 86400.0);
        double sod = secs - days * 86400.0;  // seconds of day
        // Day of year (0-based) of the shifted instant.
        int64_t yy = y + 1;
        while (double(days_from_civil(yy, 1, 1)) > days) --yy;
        double doy0 = days - double(days_from_civil(yy, 1, 1));
        double ylen = double(days_from_civil(yy + 1, 1, 1) - days_from_civil(yy, 1, 1));
        double hour = sod / 3600.0;
        double g = 2.0 * PI / ylen * (doy0 + (hour - 12.0) / 24.0);
        double eqtime = 229.18 * (0.000075 + 0.001868 * std::cos(g) - 0.032077 * std::sin(g) -
                                  0.014615 * std::cos(2.0 * g) - 0.040849 * std::sin(2.0 * g));
        double decl = 0.006918 - 0.399912 * std::cos(g) + 0.070257 * std::sin(g) - 0.006758 * std::cos(2.0 * g) +
                      0.000907 * std::sin(2.0 * g) - 0.002697 * std::cos(3.0 * g) + 0.00148 * std::sin(3.0 * g);
        return Sun{std::sin(decl), std::cos(decl), sod / 60.0 + eqtime};
    }
    /// cos(hour angle) at a longitude.
    inline double cos_ha(double lon) const { return std::cos(deg2rad((t_min + 4.0 * lon) / 4.0 - 180.0)); }
    inline double cos_sza(double lon, double lat) const {
        double r = deg2rad(lat);
        double s = std::sin(r), c = std::cos(r);
        return s * sin_decl + c * cos_decl * cos_ha(lon);
    }
};

/// Reflectance multiplier 1/cos(SZA), as satpy's `sunz_corrected`: full correction up to 88 degrees,
/// then fading out to 0 at 95 degrees (night).
static inline float sunz_factor(double cos_z) {
    const double LIMIT = 88.0, MAX_SZA = 95.0;
    if (!std::isfinite(cos_z)) return 0.0f;
    double limit_cos = std::cos(deg2rad(LIMIT));
    if (cos_z > limit_cos) return float(1.0 / cos_z);
    double sza = std::acos(clampv(cos_z, -1.0, 1.0));
    double grad = (sza - deg2rad(LIMIT)) / (deg2rad(MAX_SZA) - deg2rad(LIMIT));
    grad = fmax_(1.0 - std::log(grad + 1.0) / std::log(2.0), 0.0);
    return float(grad / limit_cos);
}

/// Weight of the day composite: 1 for SZA <= lo, 0 for SZA >= hi, linear in cos(SZA) between.
static inline double day_weight(double cos_z, double cos_lo, double cos_hi) {
    return clampv((cos_z - cos_hi) / (cos_lo - cos_hi), 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Parallel renderer
// ---------------------------------------------------------------------------
/// One output product: an RGB composite, a day composite blended into a night composite across
/// the terminator, or one calibrated channel as float32 (K or %).
struct Job {
    enum Type { Rgb, Blend, Channel } type;
    const Recipe* day = nullptr;
    const Recipe* night = nullptr;
    string chan;

    string name() const {
        switch (type) {
            case Rgb: return day->name;
            case Blend: return string(day->name) + "+" + night->name;
            default: return chan;
        }
    }
    std::vector<string> channels() const {
        switch (type) {
            case Rgb: return day->channels();
            case Blend: {
                auto v = day->channels();
                auto dc = day->channels();
                for (auto& c : night->channels())
                    if (std::find(dc.begin(), dc.end(), c) == dc.end()) v.push_back(c);
                return v;
            }
            default: return {chan};
        }
    }
};

struct RenderOpts {
    Resample mode;
    /// Apply the solar-zenith correction to VIS/NIR reflectances.
    bool sunz;
    /// Day/night transition, SZA in degrees (fully day below .first, fully night above .second).
    std::pair<double, double> twilight;
};

struct Image {
    bool rgba = true;
    BVec px;    // RGBA
    FVec gray;  // one float band
};

enum class TermKind { Ch, Diff, Fn1, Green };
/// One colour component of a composite, its channels given as indices into the plan's channel list.
struct Term {
    TermKind kind;
    int a = -1, b = -1;
    Func func;
    float min, max, ig;
};
using Terms = std::array<Term, 3>;

/// Evaluates one pixel of a composite from the per-channel values of the row; false = transparent.
/// The same arithmetic, in the same order, as the Rust renderer.
static inline bool eval_terms(const Terms& t, const float* const* v, size_t i, uint8_t rgb[3]) {
    for (size_t k = 0; k < 3; ++k) {
        const Term& tt = t[k];
        float x;
        switch (tt.kind) {
            case TermKind::Ch: x = v[tt.a][i]; break;
            case TermKind::Diff: x = v[tt.a][i] - v[tt.b][i]; break;
            case TermKind::Green: {
                float va = v[tt.a][i], vb = v[tt.b][i];
                x = (std::isfinite(va) && std::isfinite(vb)) ? eval_func(Func::TcGreen, va, vb) : NaNf;
                break;
            }
            default: {
                float va = v[tt.a][i];
                x = std::isfinite(va) ? eval_func(tt.func, va, 0.0f) : NaNf;
                break;
            }
        }
        if (!std::isfinite(x)) return false;
        rgb[k] = stretch_u8(x, tt.min, tt.max, tt.ig);
    }
    return true;
}

/// Geometry of one output row: scan angle (gx, gy), cos(SZA) (gc; NaN without sun) and
/// visibility per pixel; then the source-grid index (nearest) or 4 indices + weights (bilinear)
/// per distinct channel geometry, and finally every channel's value. All composites of the call
/// are made from these row buffers, so projection and sampling happen once per pixel, not once
/// per composite and channel use as in the straightforward renderer.
struct RowScratch {
    std::vector<double> gx, gy, gc;
    std::vector<uint8_t> vis;
    std::vector<float> fac;
    std::vector<std::vector<int64_t>> idx;  // per geometry: nearest -> w, bilinear -> 4w
    std::vector<std::vector<double>> wts;   // per geometry (bilinear): 4w
    std::vector<std::vector<float>> val;    // per channel: w
};

/// Renders several products of one slot on the same output grid in one pass. Results are
/// identical to rendering them one by one.
static std::vector<Image> render_many(const Geos& p, const OutGrid& out, const std::vector<Job>& jobs, const GridMap& chans,
                                      const RenderOpts& o, const Sun* sun_in) {
    // ---- plan: distinct channels, their geometry groups, and each job's terms as channel indices
    std::vector<string> names;
    std::vector<const Grid*> grid_of;
    auto chan_index = [&](const string& n) -> int {
        for (size_t k = 0; k < names.size(); ++k)
            if (names[k] == n) return int(k);
        auto it = chans.find(n);
        if (it == chans.end()) throw Error("channel not loaded: " + n);
        names.push_back(n);
        grid_of.push_back(&it->second);
        return int(names.size() - 1);
    };
    auto resolve = [&](const Recipe& r) {
        Terms t{};
        for (size_t k = 0; k < 3; ++k) {
            const Comp& cp = r.comps[k];
            Term& tt = t[k];
            tt.func = cp.e.func;
            switch (cp.e.kind) {
                case ExprKind::Ch:
                    tt.kind = TermKind::Ch;
                    tt.a = chan_index(cp.e.a);
                    break;
                case ExprKind::Diff:
                    tt.kind = TermKind::Diff;
                    tt.a = chan_index(cp.e.a);
                    tt.b = chan_index(cp.e.b);
                    break;
                case ExprKind::Func:
                    if (cp.e.func == Func::TcGreen) {
                        tt.kind = TermKind::Green;
                        tt.a = chan_index("vis_05");
                        tt.b = chan_index("vis_08");
                    } else {
                        tt.kind = TermKind::Fn1;
                        tt.a = chan_index(cp.e.a);
                    }
                    break;
            }
            tt.min = cp.min;
            tt.max = cp.max;
            tt.ig = 1.0f / cp.gamma;
        }
        return t;
    };
    struct JobPlan {
        Job::Type type;
        Terms d{}, n{};
        int chan = -1;
    };
    std::vector<JobPlan> plans;
    bool need_sun = o.sunz;
    for (auto& job : jobs) {
        JobPlan jp{job.type, {}, {}, -1};
        if (job.type == Job::Channel) jp.chan = chan_index(job.chan);
        if (job.type != Job::Channel) jp.d = resolve(*job.day);
        if (job.type == Job::Blend) {
            jp.n = resolve(*job.night);
            need_sun = true;
        }
        plans.push_back(jp);
    }
    const Sun* sun = nullptr;
    if (need_sun) {
        if (!sun_in) throw Error("--sunz / --night need the slot time, which is read from the EUMETSAT file names");
        sun = sun_in;
    }
    // Channels with the same pixel grid share one index computation.
    std::vector<size_t> geom_of(names.size());
    std::vector<const Grid*> geoms;
    for (size_t k = 0; k < names.size(); ++k) {
        const Grid* g = grid_of[k];
        size_t gi = geoms.size();
        for (size_t q = 0; q < geoms.size(); ++q) {
            const Grid* h = geoms[q];
            if (h->ncols == g->ncols && h->nrows == g->nrows && h->x0 == g->x0 && h->dx == g->dx && h->y0 == g->y0 && h->dy == g->dy) {
                gi = q;
                break;
            }
        }
        if (gi == geoms.size()) geoms.push_back(g);
        geom_of[k] = gi;
    }
    std::vector<bool> refl(names.size());
    for (size_t k = 0; k < names.size(); ++k) refl[k] = is_reflective(names[k]);

    double cos_lo = std::cos(deg2rad(o.twilight.first)), cos_hi = std::cos(deg2rad(o.twilight.second));
    size_t w = out.width, h = out.height;
    bool geos_out = out.proj == Proj::Geos;
    const bool sunz = o.sunz;
    const bool bilinear = o.mode == Resample::Bilinear;

    // Per-column geometry (Merc / LatLon): trig for the scan angle, cos(hour angle) for the sun.
    std::vector<ColTrig> cols;
    std::vector<double> cos_ha;
    if (!geos_out) {
        cols.resize(w);
        cos_ha.resize(w);
        par_for(w, [&](size_t i, size_t) {
            double lon = out.lon_of_col(i);
            cols[i] = p.col_trig(lon);
            cos_ha[i] = sun ? sun->cos_ha(lon) : 0.0;
        }, 256);
    }

    std::vector<Image> imgs(jobs.size());
    for (size_t k = 0; k < jobs.size(); ++k) {
        if (plans[k].type == Job::Channel) {
            imgs[k].rgba = false;
            imgs[k].gray.assign(w * h, NaNf);
        } else {
            imgs[k].px.assign(w * h * 4, 0);
        }
    }

    std::vector<RowScratch> scratch(pool().size());
    par_for(h, [&](size_t j, size_t wid) {
        RowScratch& s = scratch[wid];
        if (s.gx.size() != w) {
            s.gx.assign(w, 0.0);
            s.gy.assign(w, 0.0);
            s.gc.assign(w, NaN);
            s.vis.assign(w, 0);
            s.fac.assign(w, 1.0f);
            s.idx.assign(geoms.size(), std::vector<int64_t>(bilinear ? 4 * w : w));
            s.wts.assign(bilinear ? geoms.size() : 0, std::vector<double>(4 * w));
            s.val.assign(names.size(), std::vector<float>(w));
        }
        // 1. projection and sun, once per pixel
        if (geos_out) {
            double y = out.y_of_row(j);
            for (size_t i = 0; i < w; ++i) {
                s.gx[i] = out.x_of_col(i);
                s.gy[i] = y;
                s.vis[i] = 1;
            }
            if (sun) {
                for (size_t i = 0; i < w; ++i) {
                    if (auto ll = p.scan_to_lonlat(s.gx[i], y))
                        s.gc[i] = sun->cos_sza(ll->first, ll->second);
                    else
                        s.vis[i] = 0;
                }
            }
        } else {
            double lat = out.lat_of_row(j);
            RowTrig rt = p.row_trig(lat);
            for (size_t i = 0; i < w; ++i) s.vis[i] = p.scan_from(rt, cols[i], s.gx[i], s.gy[i]) ? 1 : 0;
            if (sun) {
                double r = deg2rad(lat);
                double sin_lat = std::sin(r), cos_lat = std::cos(r);
                for (size_t i = 0; i < w; ++i) s.gc[i] = sin_lat * sun->sin_decl + cos_lat * sun->cos_decl * cos_ha[i];
            }
        }
        if (sunz)
            for (size_t i = 0; i < w; ++i)
                if (s.vis[i]) s.fac[i] = sunz_factor(s.gc[i]);
        // 2. source-grid positions, once per distinct channel geometry
        for (size_t q = 0; q < geoms.size(); ++q) {
            const Grid& g = *geoms[q];
            int64_t* ix = s.idx[q].data();
            if (!bilinear) {
                for (size_t i = 0; i < w; ++i) ix[i] = s.vis[i] ? g.nearest_index(s.gx[i], s.gy[i]) : -1;
            } else {
                double* wt = s.wts[q].data();
                for (size_t i = 0; i < w; ++i) {
                    if (s.vis[i]) {
                        g.bilinear_taps(s.gx[i], s.gy[i], ix + 4 * i, wt + 4 * i);
                    } else {
                        ix[4 * i] = ix[4 * i + 1] = ix[4 * i + 2] = ix[4 * i + 3] = -1;
                    }
                }
            }
        }
        // 3. every channel's value (solar-zenith corrected when --sunz), once per pixel
        for (size_t k = 0; k < names.size(); ++k) {
            const float* data = grid_of[k]->data.data();
            const int64_t* ix = s.idx[geom_of[k]].data();
            float* v = s.val[k].data();
            if (!bilinear) {
                for (size_t i = 0; i < w; ++i) v[i] = ix[i] < 0 ? NaNf : data[ix[i]];
            } else {
                const double* wt = s.wts[geom_of[k]].data();
                for (size_t i = 0; i < w; ++i) v[i] = Grid::bilinear_from_taps(data, ix + 4 * i, wt + 4 * i);
            }
            if (sunz && refl[k])
                for (size_t i = 0; i < w; ++i) v[i] = v[i] * s.fac[i];
        }
        // 4. the products
        const float* vals[64];
        float const** vp = vals;
        std::vector<const float*> big;
        if (names.size() > 64) {
            big.resize(names.size());
            vp = big.data();
        }
        for (size_t k = 0; k < names.size(); ++k) vp[k] = s.val[k].data();
        for (size_t jb = 0; jb < plans.size(); ++jb) {
            const JobPlan& jp = plans[jb];
            if (jp.type == Job::Channel) {
                float* row = imgs[jb].gray.data() + j * w;
                const float* v = vp[jp.chan];
                for (size_t i = 0; i < w; ++i)
                    if (s.vis[i]) row[i] = v[i];
                continue;
            }
            uint8_t* row = imgs[jb].px.data() + j * w * 4;
            uint8_t a[3], b[3];
            auto put = [&](size_t i, const uint8_t c[3]) {
                uint8_t* q = row + 4 * i;
                q[0] = c[0];
                q[1] = c[1];
                q[2] = c[2];
                q[3] = 255;
            };
            if (jp.type == Job::Rgb) {
                for (size_t i = 0; i < w; ++i)
                    if (s.vis[i] && eval_terms(jp.d, vp, i, a)) put(i, a);
                continue;
            }
            for (size_t i = 0; i < w; ++i) {  // Blend
                if (!s.vis[i]) continue;
                double wd = day_weight(s.gc[i], cos_lo, cos_hi);
                if (wd >= 1.0) {
                    if (eval_terms(jp.d, vp, i, a)) put(i, a);
                } else if (wd <= 0.0) {
                    if (eval_terms(jp.n, vp, i, b)) put(i, b);
                } else {
                    bool ha = eval_terms(jp.d, vp, i, a), hb = eval_terms(jp.n, vp, i, b);
                    if (ha && hb) {
                        uint8_t m[3];
                        for (int q = 0; q < 3; ++q) m[q] = uint8_t(std::round(wd * double(a[q]) + (1.0 - wd) * double(b[q])));
                        put(i, m);
                    } else if (ha) {
                        put(i, a);
                    } else if (hb) {
                        put(i, b);
                    }
                }
            }
        }
    });
    return imgs;
}

[[maybe_unused]] static Image render(const Geos& p, const OutGrid& out, const Job& job, const GridMap& chans, const RenderOpts& o,
                    const Sun* sun) {
    return std::move(render_many(p, out, {job}, chans, o, sun)[0]);
}

// ---------------------------------------------------------------------------
// Output naming & writers (PNG + world file, GeoTIFF)
// ---------------------------------------------------------------------------
enum class CompressMode { Fast, Default, Best };
enum class Format { Png, Tif };

static string format_timestamp(const std::optional<string>& start, const string& fallback) {
    if (start && start->size() == 14) return start->substr(0, 8) + "T" + start->substr(8);
    return fallback;
}

static string format_name(const string& tpl, size_t seq, size_t seq_width, const string& comp, const string& ts,
                          const std::array<double, 4>& b) {
    string s = replace_all(tpl, "{seq}", fmt("%0*zu", int(seq_width), seq));
    s = replace_all(s, "{composite}", comp);
    s = replace_all(s, "{timestamp}", ts);
    s = replace_all(s, "{west}", fmt("%.4f", b[0]));
    s = replace_all(s, "{south}", fmt("%.4f", b[1]));
    s = replace_all(s, "{east}", fmt("%.4f", b[2]));
    s = replace_all(s, "{north}", fmt("%.4f", b[3]));
    return s;
}

using Meta = std::vector<std::pair<string, string>>;

/// Georeferencing and provenance stored in every output (PNG tEXt / GeoTIFF GDAL metadata).
static Meta metadata(const OutGrid& out, const string& composite, const string& slot, const char* units) {
    Meta v;
    if (out.proj != Proj::Geos) {
        auto b = out.bounds();
        v.emplace_back("fcirgb:bounds", fmt("%.6f,%.6f,%.6f,%.6f", b[0], b[1], b[2], b[3]));
    }
    v.emplace_back("fcirgb:crs", out.crs());
    auto e = out.extent();
    v.emplace_back("fcirgb:extent", fmt("%.6f,%.6f,%.6f,%.6f", e[0], e[1], e[2], e[3]));
    v.emplace_back("fcirgb:version", VERSION);
    v.emplace_back("fcirgb:composite", composite);
    v.emplace_back("fcirgb:slot", slot);
    if (units) v.emplace_back("fcirgb:units", units);
    return v;
}

/// Buffered binary output file; every failure becomes an Error naming the file.
class OutFile {
   public:
    OutFile(const fs::path& p, const string& create_msg) : path_(p) {
        f_ = std::fopen(p.c_str(), "wb");
        if (!f_) throw Error((create_msg.empty() ? "" : create_msg + " ") + p.string() + ": " + std::strerror(errno));
        std::setvbuf(f_, nullptr, _IOFBF, 1 << 20);
    }
    ~OutFile() {
        if (f_) std::fclose(f_);
    }
    void write(const void* d, size_t n) {
        if (n && std::fwrite(d, 1, n, f_) != n) fail();
    }
    void close() {
        FILE* f = f_;
        f_ = nullptr;
        if (std::fclose(f) != 0) fail();
    }

   private:
    [[noreturn]] void fail() { throw Error("error writing " + path_.string() + ": " + std::strerror(errno)); }
    fs::path path_;
    FILE* f_ = nullptr;
};

static void put_be32(uint8_t* p, uint32_t v) {
    p[0] = uint8_t(v >> 24);
    p[1] = uint8_t(v >> 16);
    p[2] = uint8_t(v >> 8);
    p[3] = uint8_t(v);
}

/// Very fast raw-deflate encoder for `--compress fast`: matches only against the previous pixel
/// (distance 4) or byte (distance 1), fixed Huffman codes, one block. Lossless; files are about
/// as large as the Rust version's fdeflate output, but it runs at memory speed and every strip is
/// encoded in parallel. `last` sets BFINAL; otherwise the strip ends with an empty stored block
/// (like Z_SYNC_FLUSH) so strips concatenate into one stream.
struct FastDeflate {
    uint8_t* p;  // output cursor; the caller reserves enough room (see bound())
    uint64_t acc = 0;
    int nb = 0;
    explicit FastDeflate(uint8_t* out) : p(out) {}
    /// Worst case for n input bytes: 9 bits per literal plus block overhead.
    static size_t bound(size_t n) { return n + n / 8 + 64; }
    struct Code {
        uint32_t bits;
        uint32_t len;
    };
    static const std::array<Code, 288>& litlen() {
        static const std::array<Code, 288> t = [] {
            std::array<Code, 288> c{};
            auto rev = [](unsigned v, int n) {
                unsigned r = 0;
                for (int i = 0; i < n; ++i) r |= ((v >> i) & 1u) << (n - 1 - i);
                return r;
            };
            for (unsigned i = 0; i < 288; ++i) {
                unsigned code, n;
                if (i < 144) code = 0x30 + i, n = 8;
                else if (i < 256) code = 0x190 + (i - 144), n = 9;
                else if (i < 280) code = i - 256, n = 7;
                else code = 0xC0 + (i - 280), n = 8;
                c[i] = Code{rev(code, int(n)), n};
            }
            return c;
        }();
        return t;
    }
    /// Length 3..258 plus distance -> one bit pattern: length code, extra bits, 5-bit distance code
    /// (distance 1 = code 0, distance 4 = code 3).
    static const std::array<std::array<Code, 259>, 2>& matches() {
        static const std::array<std::array<Code, 259>, 2> t = [] {
            static const int base[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
            static const int ext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
            std::array<std::array<Code, 259>, 2> c{};
            auto& ll = litlen();
            for (int L = 3; L <= 258; ++L) {
                int k = 28;
                while (base[k] > L) --k;
                Code sym = ll[size_t(257 + k)];
                uint32_t bits = sym.bits | (uint32_t(L - base[k]) << sym.len);
                uint32_t n = sym.len + uint32_t(ext[k]);
                c[0][size_t(L)] = Code{bits, n + 5};                       // distance 1: 00000
                c[1][size_t(L)] = Code{bits | (0x18u << n), n + 5};        // distance 4: 00011 reversed
            }
            return c;
        }();
        return t;
    }
    inline void put(uint32_t bits, uint32_t n) {
        acc |= uint64_t(bits) << nb;
        nb += int(n);
        if (nb >= 32) {
            uint32_t v = uint32_t(acc);
            std::memcpy(p, &v, 4);  // little-endian host
            p += 4;
            acc >>= 32;
            nb -= 32;
        }
    }
    void begin(bool last) { put(last ? 1u : 0u, 1), put(1, 2); }  // BFINAL, BTYPE=01 (fixed)
    /// Encodes d[0, n); matches only within this span.
    void encode(const uint8_t* d, size_t n) {
        const auto& ll = litlen();
        const auto& mt = matches();
        size_t i = 0;
        while (i < n) {
            uint8_t c = d[i];
            bool m4 = i >= 4 && d[i - 4] == c, m1 = i >= 1 && d[i - 1] == c;
            if (m4 || m1) {
                size_t lim = std::min<size_t>(258, n - i), L4 = 0, L1 = 0;
                if (m4)
                    while (L4 < lim && d[i + L4] == d[i + L4 - 4]) ++L4;
                if (m1 && L4 < lim)
                    while (L1 < lim && d[i + L1] == d[i + L1 - 1]) ++L1;
                size_t L = std::max(L4, L1);
                if (L >= 3) {
                    const Code& k = mt[L4 >= L1 ? 1 : 0][L];
                    put(k.bits, k.len);
                    i += L;
                    continue;
                }
            }
            put(ll[c].bits, ll[c].len);
            ++i;
        }
    }
    /// Ends the block; returns the end of the output.
    uint8_t* end(bool last) {
        put(0, 7);  // end of block (code 256)
        if (!last) {  // empty stored block -> byte aligned
            put(0, 3);
            if (nb % 8) put(0, uint32_t(8 - nb % 8));
            put(0x0000, 16);
            put(0xFFFF, 16);
        }
        while (nb > 0) {
            *p++ = uint8_t(acc);
            acc >>= 8;
            nb -= 8;
        }
        return p;
    }
};

/// PNG writer. The image data is one zlib stream, compressed in parallel the way pigz does it:
/// each strip of rows is deflated on its own (primed with the previous 32 KiB as dictionary)
/// and ends on a byte boundary (Z_SYNC_FLUSH), so the pieces concatenate into one valid stream.
/// fast = no row filter + level 1, default = Sub filter + level 6, best = Sub filter + level 9
/// (the filters the Rust png crate uses). Always lossless.
static void write_png(const fs::path& path, const uint8_t* rgba, const OutGrid& out, const Meta& meta, CompressMode cm) {
    size_t w = out.width, h = out.height;
    size_t row_bytes = w * 4, line = row_bytes + 1;
    bool sub = cm != CompressMode::Fast;
    int level = cm == CompressMode::Fast ? 1 : cm == CompressMode::Default ? 6 : 9;

    // Strips of 256 KiB .. 4 MiB of raw data, about 4 per core (filtered inside the workers).
    size_t target = clampv<size_t>(h * line / (pool().size() * 4), size_t(256) << 10, size_t(4) << 20);
    size_t rows_per = std::max<size_t>(1, target / line);
    size_t ns = (h + rows_per - 1) / rows_per;
    const size_t DICT = 32768;
    auto filtered = [&](size_t r0, size_t r1, BVec& dst) {
        dst.resize((r1 - r0) * line);
        for (size_t r = r0; r < r1; ++r) {
            uint8_t* d = dst.data() + (r - r0) * line;
            const uint8_t* s = rgba + r * row_bytes;
            if (!sub) {
                d[0] = 0;
                std::memcpy(d + 1, s, row_bytes);
            } else {
                d[0] = 1;
                std::memcpy(d + 1, s, std::min<size_t>(4, row_bytes));
                for (size_t k = 4; k < row_bytes; ++k) d[1 + k] = uint8_t(s[k] - s[k - 4]);
            }
        }
    };
    struct Piece {
        BVec z;
        uLong adler = 1, len = 0, crc = 0;
    };
    std::vector<Piece> pieces(ns);
    par_for(ns, [&](size_t si, size_t) {
        size_t r0 = si * rows_per, r1 = std::min(h, r0 + rows_per);
        Piece& pc = pieces[si];
        if (!sub) {  // fast: own encoder, rows read straight from the image (filter byte 0 each)
            bool last = si + 1 == ns;
            static const uint8_t zero = 0;
            uLong ad = 1;
            auto& z = pc.z;
            z.resize(4 + FastDeflate::bound((r1 - r0) * line));
            std::memcpy(z.data(), "IDAT", 4);
            FastDeflate fd(z.data() + 4);
            fd.begin(last);
            for (size_t r = r0; r < r1; ++r) {
                const uint8_t* row = rgba + r * row_bytes;
                ad = adler32(ad, &zero, 1);
                ad = adler32(ad, row, uInt(row_bytes));
                fd.encode(&zero, 1);
                fd.encode(row, row_bytes);
            }
            z.resize(size_t(fd.end(last) - z.data()));
            pc.len = uLong((r1 - r0) * line);
            pc.adler = ad;
            pc.crc = crc32(0L, z.data(), uInt(z.size()));
            return;
        }
        z_stream zs{};
        // fast: run-length matches only (zlib's RLE strategy) on unfiltered rows: several times
        // quicker than level 1 on stock zlib and good on images (transparent areas, flat colours).
        int strategy = sub ? Z_DEFAULT_STRATEGY : Z_RLE;
        if (deflateInit2(&zs, level, Z_DEFLATED, -15, 9, strategy) != Z_OK) throw Error("zlib init failed");
        BVec raw;
        if (sub) {
            filtered(r0, r1, raw);
            if (si > 0) {  // previous strip's tail as dictionary keeps the ratio of a single stream
                size_t p1 = r0;
                size_t p0 = p1 - std::min(p1, (DICT + line - 1) / line);
                BVec prev;
                filtered(p0, p1, prev);
                size_t take = std::min(prev.size(), DICT);
                deflateSetDictionary(&zs, prev.data() + prev.size() - take, uInt(take));
            }
        }
        size_t len = (r1 - r0) * line;
        pc.len = uLong(len);
        bool last = si + 1 == ns;
        pc.z.resize(4 + deflateBound(&zs, uLong(len)) + 16 + 5 * (r1 - r0));
        zs.next_out = pc.z.data() + 4;  // room for "IDAT"
        zs.avail_out = uInt(pc.z.size() - 4);
        auto feed = [&](const uint8_t* d, size_t n, int flush) {
            zs.next_in = const_cast<Bytef*>(d);
            zs.avail_in = uInt(n);
            int rc = deflate(&zs, flush);
            if (rc < 0 || zs.avail_in != 0) {
                deflateEnd(&zs);
                throw Error("error writing PNG " + path.string() + ": deflate failed");
            }
        };
        int endf = last ? Z_FINISH : Z_SYNC_FLUSH;
        if (sub) {
            pc.adler = adler32(1L, raw.data(), uInt(raw.size()));
            feed(raw.data(), raw.size(), endf);
        } else {  // rows straight from the image, each after its filter byte 0: no copy
            static const uint8_t zero = 0;
            uLong ad = 1;
            for (size_t r = r0; r < r1; ++r) {
                const uint8_t* row = rgba + r * row_bytes;
                ad = adler32(ad, &zero, 1);
                ad = adler32(ad, row, uInt(row_bytes));
                feed(&zero, 1, Z_NO_FLUSH);
                feed(row, row_bytes, r + 1 == r1 ? endf : Z_NO_FLUSH);
            }
            pc.adler = ad;
        }
        pc.z.resize(pc.z.size() - zs.avail_out);
        deflateEnd(&zs);
        std::memcpy(pc.z.data(), "IDAT", 4);
        pc.crc = crc32(0L, pc.z.data(), uInt(pc.z.size()));
    });
    uLong adler = 1;
    for (auto& pc : pieces) adler = adler32_combine(adler, pc.adler, z_off_t(pc.len));

    OutFile f(path, "failed creating output PNG");
    auto chunk = [&](const char* type, const uint8_t* data, size_t n) {
        uint8_t hdr[8];
        put_be32(hdr, uint32_t(n));
        std::memcpy(hdr + 4, type, 4);
        f.write(hdr, 8);
        f.write(data, n);
        uLong crc = crc32(0L, reinterpret_cast<const Bytef*>(type), 4);
        if (n) crc = crc32(crc, data, uInt(n));  // crc32(crc, NULL, 0) would return the initial value
        uint8_t c[4];
        put_be32(c, uint32_t(crc));
        f.write(c, 4);
    };
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    f.write(sig, 8);
    uint8_t ihdr[13];
    put_be32(ihdr, uint32_t(w));
    put_be32(ihdr + 4, uint32_t(h));
    ihdr[8] = 8, ihdr[9] = 6, ihdr[10] = 0, ihdr[11] = 0, ihdr[12] = 0;  // 8-bit RGBA
    chunk("IHDR", ihdr, 13);
    for (auto& [k, v] : meta) {
        string t = k + string(1, '\0') + v;
        chunk("tEXt", reinterpret_cast<const uint8_t*>(t.data()), t.size());
    }
    // zlib header (CMF, FLG with the level hint) as its own small IDAT, then one IDAT per strip
    // (CRC already computed in the workers), then the Adler-32 trailer.
    uint8_t zh[2] = {0x78, uint8_t(level == 1 ? 0x01 : level == 6 ? 0x9C : 0xDA)};
    chunk("IDAT", zh, 2);
    for (auto& pc : pieces) {
        uint8_t hdr[4];
        put_be32(hdr, uint32_t(pc.z.size() - 4));
        f.write(hdr, 4);
        f.write(pc.z.data(), pc.z.size());
        uint8_t c[4];
        put_be32(c, uint32_t(pc.crc));
        f.write(c, 4);
    }
    uint8_t tr[4];
    put_be32(tr, uint32_t(adler));
    chunk("IDAT", tr, 4);
    chunk("IEND", nullptr, 0);
    f.close();
}

static string xml_escape(const string& s) {
    string o;
    o.reserve(s.size());
    for (char ch : s) {
        switch (ch) {
            case '&': o += "&amp;"; break;
            case '<': o += "&lt;"; break;
            case '>': o += "&gt;"; break;
            case '"': o += "&quot;"; break;
            default: o += ch;
        }
    }
    return o;
}

static void write_text(const fs::path& p, const string& s) {
    std::ofstream f(p, std::ios::binary);
    if (!f) throw Error(p.string() + ": " + std::strerror(errno));
    f << s;
    if (!f) throw Error(p.string() + ": " + std::strerror(errno));
}

/// `x.pgw` world file plus `x.png.aux.xml` (GDAL/QGIS read CRS and geotransform from it).
static void write_world_files(const fs::path& path, const OutGrid& out) {
    auto gt = out.geotransform();
    // World file: pixel size x, rotation, rotation, pixel size y (negative), centre of the top-left pixel.
    fs::path wld = path;
    wld.replace_extension("pgw");
    write_text(wld, fmt_f64(gt[1]) + "\n0\n0\n" + fmt_f64(gt[5]) + "\n" + fmt_f64(gt[0] + gt[1] / 2.0) + "\n" +
                        fmt_f64(gt[3] + gt[5] / 2.0) + "\n");
    fs::path aux = path.string() + ".aux.xml";
    const char* mapping = out.proj == Proj::LatLon ? "2,1" : "1,2";
    write_text(aux, string("<PAMDataset>\n  <SRS dataAxisToSRSAxisMapping=\"") + mapping + "\">" + xml_escape(out.crs()) +
                        "</SRS>\n  <GeoTransform>" + fmt_f64(gt[0]) + ", " + fmt_f64(gt[1]) + ", " + fmt_f64(gt[2]) +
                        ", " + fmt_f64(gt[3]) + ", " + fmt_f64(gt[4]) + ", " + fmt_f64(gt[5]) +
                        "</GeoTransform>\n</PAMDataset>\n");
}

/// GeoTIFF keys (directory, double params, ascii params) for the output CRS. The geostationary
/// encoding mirrors what GDAL writes (user-defined CRS + ESRI PE string), so GDAL/QGIS/rasterio
/// read it back as `+proj=geos ... sweep=y`.
struct GeoKeys {
    std::vector<uint16_t> dir;
    std::vector<double> dbl;
    string asc;
};
static GeoKeys geokeys(const OutGrid& out) {
    std::vector<std::array<uint16_t, 4>> keys;
    GeoKeys r;
    auto ascii = [&](uint16_t key, const string& s) {
        keys.push_back({key, 34737, uint16_t(s.size() + 1), uint16_t(r.asc.size())});
        r.asc += s;
        r.asc += '|';
    };
    // GTModelType: projected / geographic / user-defined (GDAL only parses the ESRI PE string then)
    keys.push_back({1024, 0, 1, uint16_t(out.proj == Proj::Merc ? 1 : out.proj == Proj::LatLon ? 2 : 32767)});
    keys.push_back({1025, 0, 1, 1});  // GTRasterType: PixelIsArea
    if (out.proj == Proj::Merc) {
        keys.push_back({3072, 0, 1, 3857});
    } else if (out.proj == Proj::LatLon) {
        keys.push_back({2048, 0, 1, 4326});
    } else {
        const Geos& g = out.geos;
        double rf = g.a != g.b ? g.a / (g.a - g.b) : 0.0;
        ascii(1026, "Geostationary satellite view");
        keys.push_back({2048, 0, 1, 32767});
        ascii(2049, "GCS Name = unknown|Datum = unknown|Ellipsoid = unknown|Primem = Greenwich|");
        keys.push_back({2050, 0, 1, 32767});
        keys.push_back({2054, 0, 1, 9102});
        keys.push_back({2056, 0, 1, 32767});
        for (auto [key, v] : std::array<std::pair<uint16_t, double>, 3>{{{2057, g.a}, {2059, rf}, {2061, 0.0}}}) {
            keys.push_back({key, 34736, 1, uint16_t(r.dbl.size())});
            r.dbl.push_back(v);
        }
        string pe = "ESRI PE String = PROJCS[\"Geostationary\",GEOGCS[\"GCS_unknown\",DATUM[\"D_unknown\",SPHEROID[\"unknown\"," +
                    fmt_f64(g.a) + "," + fmt_f64(rf) +
                    "]],PRIMEM[\"Greenwich\",0.0],UNIT[\"Degree\",0.0174532925199433]],PROJECTION[\"Geostationary_Satellite\"],"
                    "PARAMETER[\"False_Easting\",0.0],PARAMETER[\"False_Northing\",0.0],PARAMETER[\"Longitude_Of_Center\"," +
                    fmt_f64(g.lon0) + "],PARAMETER[\"Height\"," + fmt_f64(g.h) + "],PARAMETER[\"Option\",0.0],UNIT[\"Meter\",1.0]]";
        ascii(3073, pe);
        keys.push_back({3076, 0, 1, 9001});
    }
    std::stable_sort(keys.begin(), keys.end(), [](auto& a, auto& b) { return a[0] < b[0]; });
    r.dir = {1, 1, 0, uint16_t(keys.size())};
    for (auto& k : keys) r.dir.insert(r.dir.end(), k.begin(), k.end());
    return r;
}

/// Minimal little-endian GeoTIFF writer: strips compressed with deflate in parallel,
/// RGBA uint8 (horizontal predictor) or one float32 band (NaN = nodata).
static void write_geotiff(const fs::path& path, const Image& img, const OutGrid& out, const Meta& meta, CompressMode cm) {
    struct Tag {
        uint16_t code, typ;
        uint32_t count;
        std::vector<uint8_t> data;
    };
    auto le = [](std::vector<uint8_t>& d, const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        d.insert(d.end(), b, b + n);
    };
    auto shrt = [&](uint16_t code, std::vector<uint16_t> v) {
        Tag t{code, 3, uint32_t(v.size()), {}};
        for (auto x : v) le(t.data, &x, 2);
        return t;
    };
    auto lng = [&](uint16_t code, const std::vector<uint32_t>& v) {
        Tag t{code, 4, uint32_t(v.size()), {}};
        for (auto x : v) le(t.data, &x, 4);
        return t;
    };
    auto dbl = [&](uint16_t code, const std::vector<double>& v) {
        Tag t{code, 12, uint32_t(v.size()), {}};
        for (auto x : v) le(t.data, &x, 8);
        return t;
    };
    auto ascii = [&](uint16_t code, const string& s) {
        Tag t{code, 2, uint32_t(s.size() + 1), {}};
        le(t.data, s.data(), s.size());
        t.data.push_back(0);
        return t;
    };

    size_t w = out.width, h = out.height;
    bool rgba = img.rgba;
    size_t spp = rgba ? 4 : 1;
    size_t row_bytes = w * 4;  // 4 x u8 or 1 x f32
    size_t rps = clampv<size_t>((256 * 1024) / row_bytes, 1, h);
    size_t nstrips = (h + rps - 1) / rps;
    int level = cm == CompressMode::Fast ? 1 : cm == CompressMode::Default ? 6 : 12;
    std::vector<std::vector<uint8_t>> strips(nstrips);
    par_for(nstrips, [&](size_t s, size_t) {
        size_t r0 = s * rps, r1 = std::min((s + 1) * rps, h);
        std::vector<uint8_t> raw((r1 - r0) * row_bytes);
        if (rgba) {
            std::memcpy(raw.data(), img.px.data() + r0 * row_bytes, raw.size());
            // Predictor 2: per-sample horizontal differences.
            for (size_t r = 0; r < r1 - r0; ++r) {
                uint8_t* row = raw.data() + r * row_bytes;
                for (size_t k = row_bytes; k-- > 4;) row[k] = uint8_t(row[k] - row[k - 4]);
            }
        } else {
            std::memcpy(raw.data(), img.gray.data() + r0 * w, raw.size());  // little-endian host
        }
        libdeflate_compressor* c = libdeflate_alloc_compressor(level);
        if (!c) throw Error("bad compression level");
        std::vector<uint8_t> z(libdeflate_zlib_compress_bound(c, raw.size()));
        size_t n = libdeflate_zlib_compress(c, raw.data(), raw.size(), z.data(), z.size());
        libdeflate_free_compressor(c);
        if (n == 0) throw Error("deflate");
        z.resize(n);
        strips[s] = std::move(z);
    });

    uint64_t data_len = 0;
    for (auto& s : strips) data_len += s.size();
    if (data_len > uint64_t(UINT32_MAX) / 2)
        throw Error("GeoTIFF would exceed 2 GB (BigTIFF not supported); use a larger --res or a smaller --bbox");
    std::vector<uint32_t> offsets, counts;
    uint32_t pos = 8;
    for (auto& s : strips) {
        offsets.push_back(pos);
        counts.push_back(uint32_t(s.size()));
        pos += uint32_t(s.size());
    }

    auto gt = out.geotransform();
    GeoKeys gk = geokeys(out);
    string gdal_md = "<GDALMetadata>\n";
    for (auto& [k, v] : meta)
        // GDAL treats ':' as a key/value separator, so GeoTIFF keys use '_' (fcirgb_bounds, ...).
        gdal_md += "  <Item name=\"" + xml_escape(replace_all(k, ":", "_")) + "\">" + xml_escape(v) + "</Item>\n";
    gdal_md += "</GDALMetadata>";

    std::vector<Tag> tags;
    tags.push_back(lng(256, {uint32_t(w)}));
    tags.push_back(lng(257, {uint32_t(h)}));
    tags.push_back(shrt(258, std::vector<uint16_t>(spp, rgba ? 8 : 32)));
    tags.push_back(shrt(259, {8}));  // deflate
    tags.push_back(shrt(262, {uint16_t(rgba ? 2 : 1)}));  // RGB / BlackIsZero
    tags.push_back(lng(273, offsets));
    tags.push_back(shrt(277, {uint16_t(spp)}));
    tags.push_back(lng(278, {uint32_t(rps)}));
    tags.push_back(lng(279, counts));
    tags.push_back(shrt(284, {1}));
    tags.push_back(ascii(305, string("fcirgb ") + VERSION));
    tags.push_back(shrt(317, {uint16_t(rgba ? 2 : 1)}));
    tags.push_back(shrt(339, std::vector<uint16_t>(spp, rgba ? 1 : 3)));  // uint / IEEE float
    tags.push_back(dbl(33550, {gt[1], -gt[5], 0.0}));
    tags.push_back(dbl(33922, {0.0, 0.0, 0.0, gt[0], gt[3], 0.0}));
    tags.push_back(shrt(34735, gk.dir));
    tags.push_back(ascii(42112, gdal_md));
    if (rgba)
        tags.push_back(shrt(338, {2}));  // ExtraSamples: unassociated alpha
    else
        tags.push_back(ascii(42113, "nan"));
    if (!gk.dbl.empty()) tags.push_back(dbl(34736, gk.dbl));
    if (!gk.asc.empty()) {
        Tag t = ascii(34737, gk.asc);
        t.count = uint32_t(gk.asc.size() + 1);
        tags.push_back(std::move(t));
    }
    std::stable_sort(tags.begin(), tags.end(), [](const Tag& a, const Tag& b) { return a.code < b.code; });

    // Layout: header | strips | IFD | out-of-line tag values.
    uint32_t ifd_off = (pos + 1) & ~1u;
    uint32_t ifd_len = 2 + 12 * uint32_t(tags.size()) + 4;
    std::vector<uint8_t> extra, ifd;
    uint16_t nt = uint16_t(tags.size());
    le(ifd, &nt, 2);
    for (auto& t : tags) {
        le(ifd, &t.code, 2);
        le(ifd, &t.typ, 2);
        le(ifd, &t.count, 4);
        if (t.data.size() <= 4) {
            auto v = t.data;
            v.resize(4, 0);
            le(ifd, v.data(), 4);
        } else {
            uint32_t o = ifd_off + ifd_len + uint32_t(extra.size());
            le(ifd, &o, 4);
            extra.insert(extra.end(), t.data.begin(), t.data.end());
            if (extra.size() % 2 == 1) extra.push_back(0);
        }
    }
    uint32_t zero = 0;
    le(ifd, &zero, 4);

    OutFile f(path, "failed creating");
    f.write("II\x2a\x00", 4);
    f.write(&ifd_off, 4);
    for (auto& s : strips) f.write(s.data(), s.size());
    if (ifd_off > pos) f.write("\0", 1);
    f.write(ifd.data(), ifd.size());
    f.write(extra.data(), extra.size());
    f.close();
}

// ---------------------------------------------------------------------------
// Overlays: coastlines, borders, lat/lon grid, custom lines, text label
// ---------------------------------------------------------------------------
/// A polyline in lon/lat degrees.
using Polyline = std::vector<std::pair<double, double>>;
using Lines = std::shared_ptr<const std::vector<Polyline>>;

// Natural Earth (public domain) 1:50m and 1:10m, see data/README.md. Embedded at build time
// (cmake/embed.cmake generates overlay_data.cpp from data/*.bin).
extern "C" {
extern const unsigned char fcirgb_coastlines_50m[];
extern const size_t fcirgb_coastlines_50m_size;
extern const unsigned char fcirgb_coastlines_10m[];
extern const size_t fcirgb_coastlines_10m_size;
extern const unsigned char fcirgb_borders_50m[];
extern const size_t fcirgb_borders_50m_size;
extern const unsigned char fcirgb_borders_10m[];
extern const size_t fcirgb_borders_10m_size;
}
struct Blob {
    const uint8_t* p;
    size_t n;
};
static Blob COAST_50M() { return {fcirgb_coastlines_50m, fcirgb_coastlines_50m_size}; }
static Blob COAST_10M() { return {fcirgb_coastlines_10m, fcirgb_coastlines_10m_size}; }
static Blob BORDERS_50M() { return {fcirgb_borders_50m, fcirgb_borders_50m_size}; }
static Blob BORDERS_10M() { return {fcirgb_borders_10m, fcirgb_borders_10m_size}; }

static uint32_t le32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }

/// Decodes the compact overlay format written by tools/make_overlay_data.py.
static std::vector<Polyline> decode_fcov(Blob blob) {
    if (blob.n < 8 || std::memcmp(blob.p, "FCOV", 4) != 0) throw Error("bad overlay data");
    size_t n = le32(blob.p + 4);
    std::vector<uint8_t> body(n);
    libdeflate_decompressor* d = libdeflate_alloc_decompressor();
    size_t got = 0;
    auto rc = libdeflate_zlib_decompress(d, blob.p + 8, blob.n - 8, body.data(), n, &got);
    libdeflate_free_decompressor(d);
    if (rc != LIBDEFLATE_SUCCESS) throw Error(fmt("overlay data: error %d", int(rc)));
    body.resize(got);
    if (body.size() < 4) throw Error("overlay data truncated");
    size_t nlines = le32(body.data());
    size_t p = 4;
    auto varint = [&]() -> uint64_t {
        uint64_t v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (p >= body.size()) throw Error("overlay data truncated");
            uint8_t b = body[p++];
            v |= uint64_t(b & 0x7F) << shift;
            if (!(b & 0x80)) return v;
        }
        throw Error("bad varint in overlay data");
    };
    auto unzz = [](uint64_t v) { return int64_t(v >> 1) ^ -int64_t(v & 1); };
    std::vector<Polyline> lines;
    lines.reserve(nlines);
    for (size_t l = 0; l < nlines; ++l) {
        size_t npts = size_t(varint());
        int64_t x = 0, y = 0;
        Polyline line;
        line.reserve(npts);
        for (size_t k = 0; k < npts; ++k) {
            x += unzz(varint());
            y += unzz(varint());
            line.emplace_back(double(x) * 1e-5, double(y) * 1e-5);
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

// ---- minimal JSON (enough for GeoJSON) ----------------------------------------
struct Json {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    double num = 0;
    bool b = false;
    string str;
    std::vector<Json> arr;
    std::vector<std::pair<string, Json>> obj;

    const Json& operator[](const char* k) const {
        static const Json null;
        if (t == Obj)
            for (auto& kv : obj)
                if (kv.first == k) return kv.second;
        return null;
    }
    const Json& operator[](size_t i) const {
        static const Json null;
        return t == Arr && i < arr.size() ? arr[i] : null;
    }
    std::optional<double> as_f64() const { return t == Num ? std::optional<double>(num) : std::nullopt; }
    const string* as_str() const { return t == Str ? &str : nullptr; }
};

class JsonParser {
   public:
    explicit JsonParser(const string& s) : s_(s) {}
    Json parse() {
        Json v = value(0);
        ws();
        if (i_ != s_.size()) fail("trailing characters");
        return v;
    }

   private:
    [[noreturn]] void fail(const char* what) {
        size_t line = 1, col = 1;
        for (size_t k = 0; k < i_ && k < s_.size(); ++k) {
            if (s_[k] == '\n') ++line, col = 1;
            else ++col;
        }
        throw Error(fmt("%s at line %zu column %zu", what, line, col));
    }
    void ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
    }
    bool lit(const char* w) {
        size_t n = std::strlen(w);
        if (s_.compare(i_, n, w) == 0) {
            i_ += n;
            return true;
        }
        return false;
    }
    static void utf8(string& o, uint32_t cp) {
        if (cp < 0x80) o += char(cp);
        else if (cp < 0x800) o += char(0xC0 | cp >> 6), o += char(0x80 | (cp & 0x3F));
        else if (cp < 0x10000) o += char(0xE0 | cp >> 12), o += char(0x80 | (cp >> 6 & 0x3F)), o += char(0x80 | (cp & 0x3F));
        else
            o += char(0xF0 | cp >> 18), o += char(0x80 | (cp >> 12 & 0x3F)), o += char(0x80 | (cp >> 6 & 0x3F)),
                o += char(0x80 | (cp & 0x3F));
    }
    uint32_t hex4() {
        if (i_ + 4 > s_.size()) fail("invalid escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char ch = s_[i_++];
            v <<= 4;
            if (ch >= '0' && ch <= '9') v |= uint32_t(ch - '0');
            else if (ch >= 'a' && ch <= 'f') v |= uint32_t(ch - 'a' + 10);
            else if (ch >= 'A' && ch <= 'F') v |= uint32_t(ch - 'A' + 10);
            else fail("invalid escape");
        }
        return v;
    }
    string str() {
        ++i_;  // opening quote
        string o;
        for (;;) {
            if (i_ >= s_.size()) fail("EOF while parsing a string");
            char ch = s_[i_++];
            if (ch == '"') return o;
            if (ch != '\\') {
                o += ch;
                continue;
            }
            if (i_ >= s_.size()) fail("EOF while parsing a string");
            char e = s_[i_++];
            switch (e) {
                case '"': o += '"'; break;
                case '\\': o += '\\'; break;
                case '/': o += '/'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && lit("\\u")) {
                        uint32_t lo = hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(o, cp);
                    break;
                }
                default: fail("invalid escape");
            }
        }
    }
    Json value(int depth) {
        if (depth > 512) fail("recursion limit exceeded");
        ws();
        if (i_ >= s_.size()) fail("EOF while parsing a value");
        Json v;
        char ch = s_[i_];
        if (ch == '{') {
            v.t = Json::Obj;
            ++i_;
            ws();
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                return v;
            }
            for (;;) {
                ws();
                if (i_ >= s_.size() || s_[i_] != '"') fail("key must be a string");
                string k = str();
                ws();
                if (i_ >= s_.size() || s_[i_] != ':') fail("expected `:`");
                ++i_;
                v.obj.emplace_back(std::move(k), value(depth + 1));
                ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ < s_.size() && s_[i_] == '}') {
                    ++i_;
                    return v;
                }
                fail("expected `,` or `}`");
            }
        }
        if (ch == '[') {
            v.t = Json::Arr;
            ++i_;
            ws();
            if (i_ < s_.size() && s_[i_] == ']') {
                ++i_;
                return v;
            }
            for (;;) {
                v.arr.push_back(value(depth + 1));
                ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ < s_.size() && s_[i_] == ']') {
                    ++i_;
                    return v;
                }
                fail("expected `,` or `]`");
            }
        }
        if (ch == '"') {
            v.t = Json::Str;
            v.str = str();
            return v;
        }
        if (lit("true")) {
            v.t = Json::Bool;
            v.b = true;
            return v;
        }
        if (lit("false")) {
            v.t = Json::Bool;
            return v;
        }
        if (lit("null")) return v;
        if (ch == '-' || (ch >= '0' && ch <= '9')) {
            const char* b = s_.c_str() + i_;
            char* e = nullptr;
            v.num = std::strtod(b, &e);
            if (e == b) fail("invalid number");
            i_ += size_t(e - b);
            v.t = Json::Num;
            return v;
        }
        fail("expected value");
    }
    const string& s_;
    size_t i_ = 0;
};

/// Lines and polygon rings of a GeoJSON file (FeatureCollection, Feature or bare geometry).
static std::vector<Polyline> load_geojson_lines(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw Error(path.string() + ": " + std::strerror(errno));
    string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Json v;
    try {
        v = JsonParser(txt).parse();
    } catch (const Error& e) {
        throw Error(path.string() + ": " + e.what());
    }
    std::function<Polyline(const Json&)> pts = [](const Json& c) {
        Polyline o;
        if (c.t == Json::Arr)
            for (auto& p : c.arr) {
                auto x = p[size_t(0)].as_f64(), y = p[size_t(1)].as_f64();
                if (x && y) o.emplace_back(*x, *y);
            }
        return o;
    };
    std::vector<Polyline> out;
    std::function<void(const Json&)> geom = [&](const Json& g) {
        const Json& c = g["coordinates"];
        const string* t = g["type"].as_str();
        if (!t) return;
        if (*t == "LineString") {
            out.push_back(pts(c));
        } else if (*t == "MultiLineString" || *t == "Polygon") {
            if (c.t == Json::Arr)
                for (auto& r : c.arr) out.push_back(pts(r));
        } else if (*t == "MultiPolygon") {
            if (c.t == Json::Arr)
                for (auto& poly : c.arr)
                    if (poly.t == Json::Arr)
                        for (auto& r : poly.arr) out.push_back(pts(r));
        } else if (*t == "GeometryCollection") {
            const Json& gs = g["geometries"];
            if (gs.t == Json::Arr)
                for (auto& x : gs.arr) geom(x);
        }
    };
    const string* t = v["type"].as_str();
    if (t && *t == "FeatureCollection") {
        const Json& fsx = v["features"];
        if (fsx.t == Json::Arr)
            for (auto& ft : fsx.arr) geom(ft["geometry"]);
    } else if (t && *t == "Feature") {
        geom(v["geometry"]);
    } else {
        geom(v);
    }
    out.erase(std::remove_if(out.begin(), out.end(), [](const Polyline& l) { return l.size() < 2; }), out.end());
    if (out.empty()) throw Error(path.string() + ": no lines or polygons found");
    return out;
}

/// Meridians and parallels every `step` degrees, densified to 0.5 degree.
static std::vector<Polyline> grid_lines(double step) {
    std::vector<Polyline> v;
    auto dense = [](double a, double b) {
        size_t n = size_t(std::ceil((b - a) / 0.5));
        std::vector<double> o;
        for (size_t k = 0; k <= n; ++k) o.push_back(a + (b - a) * double(k) / double(n));
        return o;
    };
    double lon = -180.0;
    while (lon <= 180.0 + 1e-9) {
        Polyline l;
        for (double lat : dense(-89.0, 89.0)) l.emplace_back(lon, lat);
        v.push_back(std::move(l));
        lon += step;
    }
    double lat = -90.0 + step;
    while (lat < 90.0 - 1e-9) {
        Polyline l;
        for (double lo : dense(-180.0, 180.0)) l.emplace_back(lo, lat);
        v.push_back(std::move(l));
        lat += step;
    }
    return v;
}

using Rgba = std::array<uint8_t, 4>;

static Rgba parse_color(const string& s) {
    string t = to_lower(trim(s));
    static const std::pair<const char*, Rgba> named[] = {
        {"white", {255, 255, 255, 255}}, {"black", {0, 0, 0, 255}},     {"yellow", {255, 255, 0, 255}},
        {"red", {255, 0, 0, 255}},       {"green", {0, 200, 0, 255}},   {"blue", {0, 90, 255, 255}},
        {"cyan", {0, 255, 255, 255}},    {"magenta", {255, 0, 255, 255}}, {"orange", {255, 150, 0, 255}},
        {"gray", {160, 160, 160, 255}},  {"grey", {160, 160, 160, 255}},
    };
    for (auto& [n, c] : named)
        if (t == n) return c;
    std::string_view hx = t;
    if (!hx.empty() && hx[0] == '#') hx.remove_prefix(1);
    bool hexok = (hx.size() == 6 || hx.size() == 8) &&
                 std::all_of(hx.begin(), hx.end(), [](char ch) { return std::isxdigit((unsigned char)ch); });
    if (!hexok) {
        // Rust {s:?}: the input in double quotes.
        throw Error("bad colour \"" + s + "\": use a name (yellow, white, ...) or #RRGGBB / #RRGGBBAA");
    }
    auto byte = [&](size_t i) { return uint8_t(std::stoul(string(hx.substr(i, 2)), nullptr, 16)); };
    return {byte(0), byte(2), byte(4), hx.size() == 8 ? byte(6) : uint8_t(255)};
}

struct LineLayer {
    Lines lines;
    Rgba color;
    double width;
};

/// Everything drawn on top of an RGB image.
struct Overlay {
    std::vector<LineLayer> layers;
    /// Label template ({composite}, {time}, {timestamp}).
    std::optional<string> label;
    Rgba label_color{0, 0, 0, 255};
    bool empty() const { return layers.empty() && !label; }
    void draw(uint8_t* rgba, const OutGrid& out, const string& composite_name, const string& ts, const string& time) const;
};

/// Continuous pixel coordinates (x right, y down; pixel centres at k + 0.5) of a lon/lat point.
static std::optional<std::pair<double, double>> to_pixel(const OutGrid& out, double lon, double lat) {
    double x, y;
    switch (out.proj) {
        case Proj::Merc:
            if (std::fabs(lat) > MAX_MERC_LAT) return std::nullopt;
            x = lon_to_x(lon);
            y = lat_to_y(lat);
            break;
        case Proj::LatLon:
            x = lon;
            y = lat;
            break;
        default: {
            auto s = out.geos.lonlat_to_scan(lon, lat);
            if (!s) return std::nullopt;
            x = s->first;
            y = s->second;
        }
    }
    return std::make_pair((x - out.x_min) / out.res_x, (out.y_max - y) / out.res_y);
}

/// Rasterises polylines into an anti-aliased coverage mask (max-combined, so joints don't darken).
/// Parallel: points are projected per line, segments are bucketed into bands of rows, and each
/// band is drawn by one worker. Coverage is a max over segments, so the result does not depend on
/// the order and is identical to drawing the segments one after another.
static void rasterize(uint8_t* cov, size_t w, size_t h, const OutGrid& out, const std::vector<Polyline>& lines, double width) {
    double hw = width / 2.0;
    double wf = double(w), hf = double(h);
    double pad = hw + 1.0;
    struct P {
        double x, y, lon;
        bool ok;
    };
    std::vector<std::vector<P>> proj(lines.size());
    par_for(lines.size(), [&](size_t l, size_t) {
        auto& v = proj[l];
        v.resize(lines[l].size());
        for (size_t k = 0; k < lines[l].size(); ++k) {
            auto [lon, lat] = lines[l][k];
            auto q = to_pixel(out, lon, lat);
            v[k] = q ? P{q->first, q->second, lon, true} : P{0, 0, lon, false};
        }
    }, 64);
    struct Seg {
        double x0, y0, x1, y1;
        size_t ix0, ix1, iy0, iy1;
    };
    std::vector<Seg> segs;
    auto to_idx = [](double v) { return v > 0.0 ? size_t(v) : size_t(0); };
    for (auto& v : proj) {
        for (size_t k = 1; k < v.size(); ++k) {
            const P& a = v[k - 1];
            const P& b = v[k];
            if (!a.ok || !b.ok || !(std::fabs(b.lon - a.lon) <= 180.0)) continue;
            double x0 = a.x, y0 = a.y, x1 = b.x, y1 = b.y;
            if ((x0 < -pad && x1 < -pad) || (y0 < -pad && y1 < -pad) || (x0 > wf + pad && x1 > wf + pad) ||
                (y0 > hf + pad && y1 > hf + pad))
                continue;
            double dx = x1 - x0, dy = y1 - y0;
            if (dx * dx + dy * dy > (wf + hf) * (wf + hf) * 4.0) continue;  // projection artefact (a jump across the map)
            Seg sg{x0, y0, x1, y1,
                   to_idx(std::floor(std::min(x0, x1) - pad)), std::min(to_idx(std::ceil(std::max(x0, x1) + pad)), w),
                   to_idx(std::floor(std::min(y0, y1) - pad)), std::min(to_idx(std::ceil(std::max(y0, y1) + pad)), h)};
            if (sg.ix0 < sg.ix1 && sg.iy0 < sg.iy1) segs.push_back(sg);
        }
    }
    const size_t BAND = 32;
    size_t nb = (h + BAND - 1) / BAND;
    std::vector<std::vector<uint32_t>> bucket(nb);
    for (size_t k = 0; k < segs.size(); ++k)
        for (size_t bnd = segs[k].iy0 / BAND; bnd <= (segs[k].iy1 - 1) / BAND; ++bnd) bucket[bnd].push_back(uint32_t(k));
    par_for(nb, [&](size_t bnd, size_t) {
        size_t lo = bnd * BAND, hi = std::min(h, lo + BAND);
        for (uint32_t k : bucket[bnd]) {
            const Seg& sg = segs[k];
            double x0 = sg.x0, y0 = sg.y0, dx = sg.x1 - sg.x0, dy = sg.y1 - sg.y0;
            double l2 = dx * dx + dy * dy;
            for (size_t j = std::max(sg.iy0, lo); j < std::min(sg.iy1, hi); ++j) {
                double py = double(j) + 0.5;
                for (size_t i = sg.ix0; i < sg.ix1; ++i) {
                    double px = double(i) + 0.5;
                    double t = l2 > 0.0 ? clampv(((px - x0) * dx + (py - y0) * dy) / l2, 0.0, 1.0) : 0.0;
                    double ex = px - (x0 + t * dx), ey = py - (y0 + t * dy);
                    double d = std::sqrt(ex * ex + ey * ey);
                    double c = clampv(hw + 0.5 - d, 0.0, 1.0);
                    if (c > 0.0) {
                        uint8_t v = uint8_t(std::round(c * 255.0));
                        size_t q = j * w + i;
                        if (v > cov[q]) cov[q] = v;
                    }
                }
            }
        }
    });
}

/// Alpha-composites `color` through the coverage mask onto an RGBA image.
static void composite(uint8_t* rgba, const uint8_t* cov, size_t npx, Rgba color) {
    float ca = float(color[3]) / 255.0f;
    const size_t B = 1 << 16;
    par_for((npx + B - 1) / B, [&](size_t blk, size_t) {
        size_t e = std::min(npx, (blk + 1) * B);
        for (size_t k = blk * B; k < e; ++k) {
            uint8_t c = cov[k];
            if (c == 0) continue;
            uint8_t* px = rgba + 4 * k;
            float a = float(c) / 255.0f * ca;
            for (int q = 0; q < 3; ++q) px[q] = uint8_t(std::round(float(px[q]) * (1.0f - a) + float(color[size_t(q)]) * a));
            px[3] = uint8_t(std::round(a * 255.0f + float(px[3]) * (1.0f - a)));
        }
    });
}

/// Text in an 8x8 bitmap font, bottom-left (lifted a little); '\n' starts a new line.
static void draw_label(uint8_t* rgba, size_t w, size_t h, const string& text_in, Rgba color) {
    size_t s = size_t(std::max(1.0, std::round(double(std::min(w, h)) / 500.0)));  // pixel scale of the font
    size_t pad = 3 * s;
    size_t gap = 2 * s;   // space between lines
    size_t lift = 6 * s;  // extra distance from the bottom edge
    size_t max_chars = std::max<size_t>((w > 4 * pad ? w - 4 * pad : 0) / (8 * s), 1);
    string text = replace_all(text_in, "\\n", "\n");  // also accept a typed \n from the shell
    // Characters (Unicode scalars) per line, truncated to max_chars.
    std::vector<std::vector<uint32_t>> lines;
    for (auto& l : split(text, '\n')) {
        std::vector<uint32_t> cps;
        for (size_t i = 0; i < l.size() && cps.size() < max_chars;) {
            unsigned char ch = (unsigned char)l[i];
            size_t n = ch < 0x80 ? 1 : (ch >> 5) == 6 ? 2 : (ch >> 4) == 14 ? 3 : 4;
            cps.push_back(ch < 0x80 ? ch : 0x80u);  // anything non-ASCII is drawn as '?'
            i += n;
        }
        lines.push_back(std::move(cps));
    }
    size_t n_lines = lines.size();
    size_t bh = n_lines * 8 * s + (n_lines - 1) * gap + 2 * pad;
    if (bh + pad + lift > h) return;
    size_t bx = pad, by = h - pad - lift - bh;
    for (size_t li = 0; li < n_lines; ++li) {
        size_t y0 = by + pad + li * (8 * s + gap);
        for (size_t n = 0; n < lines[li].size(); ++n) {
            uint32_t cp = lines[li][n];
            size_t code = cp < 128 ? cp : size_t('?');
            const uint8_t* glyph = kFont8x8[code];
            for (size_t gy = 0; gy < 8; ++gy) {
                uint8_t row = glyph[gy];
                for (size_t gx = 0; gx < 8; ++gx) {
                    if (!(row & (1u << gx))) continue;
                    for (size_t sy = 0; sy < s; ++sy)
                        for (size_t sx = 0; sx < s; ++sx) {
                            size_t i = bx + pad + (n * 8 + gx) * s + sx, j = y0 + gy * s + sy;
                            if (i < w) std::memcpy(rgba + (j * w + i) * 4, color.data(), 4);
                        }
                }
            }
        }
    }
}

void Overlay::draw(uint8_t* rgba, const OutGrid& out, const string& composite_name, const string& ts, const string& time) const {
    size_t w = out.width, h = out.height;
    std::vector<uint8_t> cov(w * h, 0);
    for (auto& layer : layers) {
        std::fill(cov.begin(), cov.end(), 0);
        rasterize(cov.data(), w, h, out, *layer.lines, layer.width);
        composite(rgba, cov.data(), w * h, layer.color);
    }
    if (label) {
        string text = replace_all(replace_all(replace_all(*label, "{composite}", composite_name), "{time}", time), "{timestamp}", ts);
        draw_label(rgba, w, h, text, label_color);
    }
}

/// "YYYYMMDDhhmmss" -> "YYYY-MM-DD\nhh:mm UTC".
static string pretty_time(const std::optional<string>& stamp) {
    if (stamp && is_digits(*stamp, 14)) {
        const string& s = *stamp;
        return s.substr(0, 4) + "-" + s.substr(4, 2) + "-" + s.substr(6, 2) + "\n" + s.substr(8, 2) + ":" + s.substr(10, 2) + " UTC";
    }
    return "unknown time";
}

// ---------------------------------------------------------------------------
// GIF encoding (what the Rust `gif` crate does with Frame::from_rgba_speed)
// ---------------------------------------------------------------------------
/// NeuQuant neural-net colour quantisation (Anthony Dekker 1994; RGBA variant with the pngnq
/// fixes), a port of the `color_quant` crate so frames get the same palettes as fcirgb (Rust).
class NeuQuant {
   public:
    NeuQuant(int samplefac, size_t colors, const uint8_t* px, size_t len) : netsize_(colors), samplefac_(samplefac) {
        netindex_.assign(256, 0);
        double freq = 1.0 / double(netsize_);
        for (size_t i = 0; i < netsize_; ++i) {
            double tmp = double(i) * 256.0 / double(netsize_);
            double a = i < 16 ? double(i) * 16.0 : 255.0;
            network_.push_back({tmp, tmp, tmp, a});
            colormap_.push_back({0, 0, 0, 255});
            freq_.push_back(freq);
            bias_.push_back(0.0);
        }
        learn(px, len);
        build_colormap();
        build_netindex();
    }
    size_t index_of(const uint8_t* p) const { return search_netindex(p[2], p[1], p[0], p[3]); }
    std::vector<uint8_t> color_map_rgb() const {
        std::vector<uint8_t> m;
        for (auto& c : colormap_) m.insert(m.end(), {uint8_t(c.r), uint8_t(c.g), uint8_t(c.b)});
        return m;
    }

   private:
    struct Neuron {
        double r, g, b, a;
    };
    struct Color {
        int r, g, b, a;
    };
    static constexpr int RADIUS_DEC = 30;
    static constexpr int ALPHA_BIASSHIFT = 10;
    static constexpr int INIT_ALPHA = 1 << ALPHA_BIASSHIFT;
    static constexpr double GAMMA = 1024.0;
    static constexpr double BETA = 1.0 / GAMMA;
    static constexpr double BETAGAMMA = BETA * GAMMA;

    void alter(Neuron& n, double alpha, const Neuron& q) {
        n.b -= alpha * (n.b - q.b);
        n.g -= alpha * (n.g - q.g);
        n.r -= alpha * (n.r - q.r);
        n.a -= alpha * (n.a - q.a);
    }
    void alter_neighbour(double alpha, int rad, int i, const Neuron& q) {
        int lo = std::max(i - rad, 0);
        int hi = std::min(i + rad, int(netsize_));
        int j = i + 1, k = i - 1, qq = 0;
        while (j < hi || k > lo) {
            double rad_sq = double(rad) * double(rad);
            double a = (alpha * (rad_sq - double(qq) * double(qq))) / rad_sq;
            ++qq;
            if (j < hi) alter(network_[size_t(j++)], a, q);
            if (k > lo) alter(network_[size_t(k--)], a, q);
        }
    }
    int contest(double b, double g, double r, double a) {
        double bestd = std::numeric_limits<double>::max(), bestbiasd = bestd;
        int bestpos = -1, bestbiaspos = -1;
        for (size_t i = 0; i < netsize_; ++i) {
            double bestbiasd_biased = bestbiasd + bias_[i];
            const Neuron& n = network_[i];
            double dist = std::fabs(n.b - b);
            dist += std::fabs(n.r - r);
            if (dist < bestd || dist < bestbiasd_biased) {
                dist += std::fabs(n.g - g);
                dist += std::fabs(n.a - a);
                if (dist < bestd) {
                    bestd = dist;
                    bestpos = int(i);
                }
                double biasdist = dist - bias_[i];
                if (biasdist < bestbiasd) {
                    bestbiasd = biasdist;
                    bestbiaspos = int(i);
                }
            }
            freq_[i] -= BETA * freq_[i];
            bias_[i] += BETAGAMMA * freq_[i];
        }
        freq_[size_t(bestpos)] += BETA;
        bias_[size_t(bestpos)] -= BETAGAMMA;
        return bestbiaspos;
    }
    void learn(const uint8_t* px, size_t len) {
        int initrad = int(netsize_) / 8;
        const int radiusbiasshift = 6, radiusbias = 1 << radiusbiasshift;
        int bias_radius = initrad * radiusbias;
        int alphadec = 30 + ((samplefac_ - 1) / 3);
        size_t lengthcount = len / 4;
        size_t samplepixels = lengthcount / size_t(samplefac_);
        size_t n_cycles = (netsize_ >> 1) <= 100 ? 100 : (netsize_ >> 1);
        size_t delta = std::max<size_t>(samplepixels / n_cycles, 1);
        int alpha = INIT_ALPHA;
        int rad = bias_radius >> radiusbiasshift;
        if (rad <= 1) rad = 0;
        static const size_t PRIMES[4] = {499, 491, 478, 503};
        size_t step = PRIMES[3];
        for (size_t p : PRIMES)
            if (lengthcount % p != 0) {
                step = p;
                break;
            }
        size_t pos = 0;
        for (size_t i = 0; i < samplepixels;) {
            const uint8_t* p = px + 4 * pos;
            Neuron q{double(p[0]), double(p[1]), double(p[2]), double(p[3])};
            int j = contest(q.b, q.g, q.r, q.a);
            double a = (1.0 * double(alpha)) / double(INIT_ALPHA);
            alter(network_[size_t(j)], a, q);
            if (rad > 0) alter_neighbour(a, rad, j, q);
            pos += step;
            while (pos >= lengthcount) pos -= lengthcount;
            ++i;
            if (i % delta == 0) {
                alpha -= alpha / alphadec;
                bias_radius -= bias_radius / RADIUS_DEC;
                rad = bias_radius >> radiusbiasshift;
                if (rad <= 1) rad = 0;
            }
        }
    }
    static int clamp255(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }
    void build_colormap() {
        for (size_t i = 0; i < netsize_; ++i) {
            colormap_[i].b = clamp255(int(std::round(network_[i].b)));
            colormap_[i].g = clamp255(int(std::round(network_[i].g)));
            colormap_[i].r = clamp255(int(std::round(network_[i].r)));
            colormap_[i].a = clamp255(int(std::round(network_[i].a)));
        }
    }
    void build_netindex() {
        size_t previouscol = 0, startpos = 0;
        for (size_t i = 0; i < netsize_; ++i) {
            size_t smallpos = i;
            size_t smallval = size_t(colormap_[i].g);  // index on g
            for (size_t j = i + 1; j < netsize_; ++j)
                if (size_t(colormap_[j].g) < smallval) {
                    smallpos = j;
                    smallval = size_t(colormap_[j].g);
                }
            if (i != smallpos) std::swap(colormap_[i], colormap_[smallpos]);
            if (smallval != previouscol) {
                netindex_[previouscol] = (startpos + i) >> 1;
                for (size_t j = previouscol + 1; j < smallval; ++j) netindex_[j] = i;
                previouscol = smallval;
                startpos = i;
            }
        }
        size_t max_netpos = netsize_ - 1;
        netindex_[previouscol] = (startpos + max_netpos) >> 1;
        for (size_t j = previouscol + 1; j < 256; ++j) netindex_[j] = max_netpos;
    }
    size_t search_netindex(uint8_t b, uint8_t g, uint8_t r, uint8_t a) const {
        int bestd = 1 << 30;
        size_t best = 0;
        size_t i = netindex_[g];
        size_t j = i > 0 ? i - 1 : 0;
        while (i < netsize_ || j > 0) {
            if (i < netsize_) {
                const Color& p = colormap_[i];
                int e = p.g - int(g);
                int dist = e * e;
                if (dist >= bestd) break;
                e = p.b - int(b);
                dist += e * e;
                if (dist < bestd) {
                    e = p.r - int(r);
                    dist += e * e;
                    if (dist < bestd) {
                        e = p.a - int(a);
                        dist += e * e;
                        if (dist < bestd) {
                            bestd = dist;
                            best = i;
                        }
                    }
                }
                ++i;
            }
            if (j > 0) {
                const Color& p = colormap_[j];
                int e = p.g - int(g);
                int dist = e * e;
                if (dist >= bestd) break;
                e = p.b - int(b);
                dist += e * e;
                if (dist < bestd) {
                    e = p.r - int(r);
                    dist += e * e;
                    if (dist < bestd) {
                        e = p.a - int(a);
                        dist += e * e;
                        if (dist < bestd) {
                            bestd = dist;
                            best = j;
                        }
                    }
                }
                --j;
            }
        }
        return best;
    }

    size_t netsize_;
    int samplefac_;
    std::vector<Neuron> network_;
    std::vector<Color> colormap_;
    std::vector<size_t> netindex_;
    std::vector<double> bias_, freq_;
};

struct GifFrame {
    std::vector<uint8_t> palette;  // RGB triplets
    std::vector<uint8_t> index;
    std::optional<uint8_t> transparent;
};

/// RGBA -> indexed frame: an exact palette when there are <= 256 colours, NeuQuant otherwise.
/// Alpha becomes on/off; every transparent pixel shares one palette entry.
static GifFrame gif_quantize(std::vector<uint8_t>& px, int speed) {
    size_t n = px.size() / 4;
    std::optional<std::array<uint8_t, 4>> transparent;
    for (size_t k = 0; k < n; ++k) {
        uint8_t* p = px.data() + 4 * k;
        if (p[3] != 0) {
            p[3] = 0xFF;
            continue;
        }
        if (transparent)
            std::memcpy(p, transparent->data(), 4);
        else
            transparent = std::array<uint8_t, 4>{p[0], p[1], p[2], p[3]};
    }
    auto key = [](const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; };
    std::unordered_map<uint32_t, uint8_t> colors;
    bool many = false;
    for (size_t k = 0; k < n && !many; ++k) {
        colors.emplace(key(px.data() + 4 * k), 0);
        many = colors.size() > 256;
    }
    GifFrame f;
    f.index.resize(n);
    if (many) {
        NeuQuant nq(speed, 256, px.data(), px.size());
        for (size_t k = 0; k < n; ++k) f.index[k] = uint8_t(nq.index_of(px.data() + 4 * k));
        f.palette = nq.color_map_rgb();
        if (transparent) f.transparent = uint8_t(nq.index_of(transparent->data()));
        return f;
    }
    // Exact palette, sorted by (r, g, b, a).
    std::vector<uint32_t> sorted;
    for (auto& kv : colors) sorted.push_back(kv.first);
    std::sort(sorted.begin(), sorted.end());
    for (size_t i = 0; i < sorted.size(); ++i) {
        colors[sorted[i]] = uint8_t(i);
        f.palette.insert(f.palette.end(), {uint8_t(sorted[i] >> 24), uint8_t(sorted[i] >> 16), uint8_t(sorted[i] >> 8)});
    }
    for (size_t k = 0; k < n; ++k) f.index[k] = colors[key(px.data() + 4 * k)];
    if (transparent) f.transparent = colors[key(transparent->data())];
    return f;
}

/// GIF LZW compression of an index stream into 255-byte sub-blocks.
static void gif_lzw(const std::vector<uint8_t>& idx, int min_code, std::vector<uint8_t>& out) {
    const uint32_t clear = 1u << min_code, eoi = clear + 1;
    std::vector<uint16_t> child(size_t(4096) * 256, 0);  // child[code*256 + byte] -> code (0 = none)
    std::vector<uint16_t> used;                           // codes whose child row is in use
    std::vector<uint8_t> dirty(4096, 0);
    uint32_t next = eoi + 1;
    int width = min_code + 1;
    uint64_t acc = 0;
    int nbits = 0;
    std::vector<uint8_t> bytes;
    bytes.reserve(idx.size() / 2 + 16);
    auto emit = [&](uint32_t code) {
        acc |= uint64_t(code) << nbits;
        nbits += width;
        while (nbits >= 8) {
            bytes.push_back(uint8_t(acc));
            acc >>= 8;
            nbits -= 8;
        }
    };
    auto reset = [&] {
        for (uint16_t c : used) {
            std::memset(&child[size_t(c) * 256], 0, 256 * sizeof(uint16_t));
            dirty[c] = 0;
        }
        used.clear();
        next = eoi + 1;
        width = min_code + 1;
    };
    emit(clear);
    if (!idx.empty()) {
        uint32_t cur = idx[0];
        for (size_t k = 1; k < idx.size(); ++k) {
            uint8_t b = idx[k];
            uint16_t nx = child[size_t(cur) * 256 + b];
            if (nx) {
                cur = nx;
                continue;
            }
            emit(cur);
            if (next < 4096) {
                if (!dirty[cur]) {
                    dirty[cur] = 1;
                    used.push_back(uint16_t(cur));
                }
                child[size_t(cur) * 256 + b] = uint16_t(next);
                if (next == (1u << width) && width < 12) ++width;
                ++next;
            } else {
                emit(clear);
                reset();
            }
            cur = b;
        }
        emit(cur);
    }
    emit(eoi);
    if (nbits > 0) bytes.push_back(uint8_t(acc));
    for (size_t p = 0; p < bytes.size(); p += 255) {
        size_t m = std::min<size_t>(255, bytes.size() - p);
        out.push_back(uint8_t(m));
        out.insert(out.end(), bytes.begin() + long(p), bytes.begin() + long(p + m));
    }
    out.push_back(0);
}

/// Streaming GIF89a writer: looping, one local palette per frame, disposal "background".
class GifWriter {
   public:
    GifWriter(const fs::path& path, size_t w, size_t h) : path_(path), w_(w), h_(h), f_(path, "") {
        uint8_t hdr[13] = {'G', 'I', 'F', '8', '9', 'a', uint8_t(w), uint8_t(w >> 8), uint8_t(h), uint8_t(h >> 8), 0, 0, 0};
        f_.write(hdr, 13);
        // NETSCAPE2.0 loop forever
        static const uint8_t loop[19] = {0x21, 0xFF, 0x0B, 'N', 'E', 'T', 'S', 'C', 'A', 'P', 'E', '2', '.', '0', 3, 1, 0, 0, 0};
        f_.write(loop, 19);
    }
    void frame(std::vector<uint8_t> rgba, uint16_t delay) {
        GifFrame fr = gif_quantize(rgba, 10);
        size_t ncol = fr.palette.size() / 3;
        int bits = 1;
        while ((size_t(1) << bits) < ncol) ++bits;
        uint8_t gce[8] = {0x21, 0xF9, 4, uint8_t((2 << 2) | (fr.transparent ? 1 : 0)), uint8_t(delay), uint8_t(delay >> 8),
                          fr.transparent.value_or(0), 0};
        f_.write(gce, 8);
        uint8_t desc[10] = {0x2C, 0, 0, 0, 0, uint8_t(w_), uint8_t(w_ >> 8), uint8_t(h_), uint8_t(h_ >> 8), uint8_t(0x80 | (bits - 1))};
        f_.write(desc, 10);
        fr.palette.resize((size_t(1) << bits) * 3, 0);
        f_.write(fr.palette.data(), fr.palette.size());
        int min_code = std::max(2, bits);
        std::vector<uint8_t> data;
        data.push_back(uint8_t(min_code));
        gif_lzw(fr.index, min_code, data);
        f_.write(data.data(), data.size());
    }
    void finish() {
        f_.write("\x3B", 1);
        f_.close();
    }

   private:
    fs::path path_;
    size_t w_, h_;
    OutFile f_;
};

// ---------------------------------------------------------------------------
// Animation (--gif / --mp4): one file per composite, frames streamed slot by slot
// ---------------------------------------------------------------------------
enum class AnimKind { Gif, Mp4 };

/// GIF frames are quantised and written on a background thread while the next slot is read
/// (a one-frame queue, like Rust's sync_channel(1)); MP4 frames are piped to ffmpeg.
class Anim {
   public:
    Anim(AnimKind kind, fs::path path, double fps) : kind_(kind), path_(std::move(path)), fps_(fps) {}
    Anim(const Anim&) = delete;
    ~Anim() { abandon(); }
    const fs::path& path() const { return path_; }
    size_t frames() const { return frames_; }

    void push(const uint8_t* rgba, size_t w, size_t h) {
        if (size_ && *size_ != std::make_pair(w, h))
            throw Error(fmt("%s: frame size changed from %zux%zu to %zux%zu", path_.c_str(), size_->first, size_->second, w, h));
        if (!started_) start(w, h);
        size_t n = w * h * 4;
        if (kind_ == AnimKind::Gif) {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return q_.size() < 1 || failed_; });
            if (failed_) throw Error(path_.string() + ": GIF writer stopped");
            q_.emplace_back(rgba, rgba + n);
            cv_.notify_all();
        } else {
            // Transparent pixels become black in the video.
            std::vector<uint8_t> frame(rgba, rgba + n);
            par_for((w * h + 65535) / 65536, [&](size_t b, size_t) {
                size_t e = std::min(w * h, (b + 1) * 65536);
                for (size_t k = b * 65536; k < e; ++k)
                    if (frame[4 * k + 3] == 0) frame[4 * k] = frame[4 * k + 1] = frame[4 * k + 2] = 0;
            });
            const uint8_t* p = frame.data();
            size_t left = frame.size();
            while (left) {
                ssize_t k = ::write(pipe_fd_, p, left);
                if (k < 0 && errno == EINTR) continue;
                if (k <= 0) throw Error(string("ffmpeg: ") + std::strerror(errno));
                p += k;
                left -= size_t(k);
            }
        }
        ++frames_;
    }

    void finish() {
        if (!started_) return;
        started_ = false;
        if (kind_ == AnimKind::Gif) {
            {
                std::lock_guard<std::mutex> lk(m_);
                closed_ = true;
            }
            cv_.notify_all();
            th_.join();
            if (err_) std::rethrow_exception(err_);
        } else {
            ::close(pipe_fd_);
            pipe_fd_ = -1;
            int st = 0;
            while (waitpid(pid_, &st, 0) < 0 && errno == EINTR) {
            }
            if (!(WIFEXITED(st) && WEXITSTATUS(st) == 0)) {
                string how = WIFEXITED(st) ? fmt("exit status: %d", WEXITSTATUS(st)) : fmt("signal: %d", WTERMSIG(st));
                throw Error("ffmpeg failed (" + how + ") writing " + path_.string());
            }
        }
    }

   private:
    void start(size_t w, size_t h) {
        size_ = std::make_pair(w, h);
        if (kind_ == AnimKind::Gif) {
            if (w > 65535 || h > 65535) throw Error("GIF frames are limited to 65535 px per side");
            auto gw = std::make_shared<GifWriter>(path_, w, h);  // creates the file now: errors surface here
            uint16_t delay = uint16_t(std::max(1.0, std::round(100.0 / fps_)));
            th_ = std::thread([this, gw, delay] {
                try {
                    for (;;) {
                        std::vector<uint8_t> buf;
                        {
                            std::unique_lock<std::mutex> lk(m_);
                            cv_.wait(lk, [&] { return !q_.empty() || closed_; });
                            if (q_.empty()) break;
                            buf = std::move(q_.front());
                            q_.pop_front();
                        }
                        cv_.notify_all();
                        gw->frame(std::move(buf), delay);
                    }
                    gw->finish();
                } catch (...) {
                    std::lock_guard<std::mutex> lk(m_);
                    err_ = std::current_exception();
                    failed_ = true;
                    cv_.notify_all();
                }
            });
        } else {
            int fds[2];
            if (pipe(fds) != 0) throw Error(string("cannot start ffmpeg (needed for --mp4): ") + std::strerror(errno));
            std::vector<string> args = {"ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
                                        "-s", fmt("%zux%zu", w, h), "-r", fmt_f64(fps_), "-i", "-",
                                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", path_.string()};
            std::vector<char*> argv;
            for (auto& a : args) argv.push_back(a.data());
            argv.push_back(nullptr);
            posix_spawn_file_actions_t fa;
            posix_spawn_file_actions_init(&fa);
            posix_spawn_file_actions_adddup2(&fa, fds[0], 0);
            posix_spawn_file_actions_addclose(&fa, fds[1]);
            posix_spawn_file_actions_addclose(&fa, fds[0]);
            int rc = posix_spawnp(&pid_, "ffmpeg", &fa, nullptr, argv.data(), environ);
            posix_spawn_file_actions_destroy(&fa);
            ::close(fds[0]);
            if (rc != 0) {
                ::close(fds[1]);
                throw Error(string("cannot start ffmpeg (needed for --mp4): ") + std::strerror(rc));
            }
            pipe_fd_ = fds[1];
            fcntl(pipe_fd_, F_SETFD, FD_CLOEXEC);
            std::signal(SIGPIPE, SIG_IGN);  // a dying ffmpeg shows up as a write error
        }
        started_ = true;
    }
    void abandon() {
        if (!started_) return;
        try {
            finish();
        } catch (...) {
        }
    }

    AnimKind kind_;
    fs::path path_;
    double fps_;
    std::optional<std::pair<size_t, size_t>> size_;
    size_t frames_ = 0;
    bool started_ = false;
    // GIF
    std::thread th_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::vector<uint8_t>> q_;
    bool closed_ = false, failed_ = false;
    std::exception_ptr err_;
    // MP4
    pid_t pid_ = -1;
    int pipe_fd_ = -1;
};

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
/// Rust `{:?}` of a string: in double quotes, with \" and \\ escaped.
static string debug_str(const string& s) {
    string o = "\"";
    for (char ch : s) {
        if (ch == '"' || ch == '\\') o += '\\';
        o += ch;
    }
    return o + "\"";
}

template <class T>
static T num(const string& s, const string& what) {
    string t = trim(s);
    bool ok = !t.empty();
    T v{};
    if (ok) {
        try {
            size_t used = 0;
            if constexpr (std::is_floating_point_v<T>) {
                // Rust's f64 parser: plain decimal/exponent, inf, infinity, nan (no hex, no leading '+'-only junk).
                v = T(std::stod(t, &used));
                if (t.find_first_of("xXpP") != string::npos) ok = false;
            } else {
                if (t[0] == '-') throw std::invalid_argument("negative");
                unsigned long long u = std::stoull(t, &used, 10);
                if (u > std::numeric_limits<T>::max()) throw std::out_of_range("range");
                v = T(u);
            }
            ok = ok && used == t.size();
        } catch (...) {
            ok = false;
        }
    }
    if (!ok) throw Error("bad value for " + what + ": " + s);
    return v;
}

static std::vector<double> parse_list(const string& s, size_t n, const string& msg) {
    auto parts = split(s, ',');
    if (parts.size() != n) throw Error(msg);
    std::vector<double> v;
    for (auto& p : parts) {
        string t = trim(p);
        double x = 0;
        bool ok = !t.empty() && t.find_first_of("xXpP") == string::npos;
        if (ok) {
            try {
                size_t used = 0;
                x = std::stod(t, &used);
                ok = used == t.size();
            } catch (...) {
                ok = false;
            }
        }
        if (!ok || !std::isfinite(x)) throw Error("bad number " + debug_str(p) + ": " + msg);
        v.push_back(x);
    }
    return v;
}

static std::array<double, 4> parse_bbox(const string& s) {
    auto v = parse_list(s, 4, "--bbox requires 4 comma-separated numbers: west,south,east,north");
    return {v[0], v[1], v[2], v[3]};
}

/// `--res` value: kilometres (default unit), degrees (`0.05deg`) or `native` (geos only).
struct ResSpec {
    enum T { Km, Deg, Native } t;
    double v;
    bool operator==(const ResSpec& o) const { return t == o.t && (t == Native || v == o.v); }
};
static ResSpec parse_res(const string& s) {
    string t = to_lower(trim(s));
    if (t == "native") return {ResSpec::Native, 0};
    bool deg = ends_with(t, "deg");
    string v = deg ? t.substr(0, t.size() - 3) : (ends_with(t, "km") ? t.substr(0, t.size() - 2) : t);
    double x = num<double>(v, "--res");
    if (!(std::isfinite(x) && x > 0.0)) throw Error("--res must be > 0");
    return {deg ? ResSpec::Deg : ResSpec::Km, x};
}

static Proj parse_proj(const string& s) {
    string v = norm_name(s);
    for (auto n : {"merc", "mercator", "webmercator", "web_mercator", "3857", "epsg:3857"})
        if (v == n) return Proj::Merc;
    for (auto n : {"latlon", "lonlat", "plate_carree", "4326", "epsg:4326"})
        if (v == n) return Proj::LatLon;
    for (auto n : {"geos", "geostationary", "native"})
        if (v == n) return Proj::Geos;
    throw Error("bad --proj value " + debug_str(v) + ": use merc, latlon or geos");
}

static void print_help() {
    std::printf(
        "fcirgb (%s) — MTG FCI L1C -> georeferenced RGB composites (PNG / GeoTIFF)\n"
        "\n"
        "Usage:\n"
        "  fcirgb render <WHAT[,WHAT...]> <INPUTS>... [options]\n"
        "        WHAT = a composite (see `fcirgb recipes`) or a channel name (ir_105, vis_06, ...;\n"
        "               written as calibrated float32 GeoTIFF, needs --format tif)\n"
        "  fcirgb recipes\n"
        "  fcirgb info <FILE.nc>\n"
        "  fcirgb project --lon L --lat B [--lon0 LON0]\n"
        "  fcirgb project --x X --y Y [--lon0 LON0]\n"
        "  fcirgb --version\n"
        "\n"
        "Render options:\n"
        "  -o, --out-dir DIR            output directory (default: fcirgb_out)\n"
        "  --proj merc|latlon|geos      output projection (default: merc)\n"
        "                                 merc   = Web-Mercator EPSG:3857\n"
        "                                 latlon = plate carree EPSG:4326\n"
        "                                 geos   = the satellite's own geostationary view, no reprojection\n"
        "  --bbox=W,S,E,N               area in degrees (default: -75,-65,75,65; geos: the full disk)\n"
        "  --res R                      pixel size: km (4, 2.5km), degrees (0.05deg) or `native` (geos)\n"
        "                               (default: 4 km; geos: native = 1 km VIS/NIR, 2 km IR)\n"
        "  --format png|tif             PNG (default) or GeoTIFF\n"
        "  --world-file                 with PNG: also write .pgw + .png.aux.xml (CRS for GDAL/QGIS)\n"
        "  --sunz                       solar-zenith correction of VIS/NIR reflectance (1/cos SZA)\n"
        "  --night NAME                 blend daytime composites into composite NAME on the night side\n"
        "  --twilight LO,HI             day/night transition, solar zenith angle in degrees (default: 85,88)\n"
        "  --coastlines[=COLOR]         draw coastlines (Natural Earth; default yellow)\n"
        "  --borders[=COLOR]            draw country borders (default white)\n"
        "  --grid[=STEP]                lat/lon grid every STEP degrees (default 10); --grid-color COLOR\n"
        "  --lines FILE.geojson         draw your own lines/polygons (repeatable); --lines-color COLOR\n"
        "  --line-width PX              line width in pixels (default: 1)\n"
        "  --overlay-detail 50m|10m     Natural Earth scale (default: auto, 10m below 3 km pixels)\n"
        "  --label[=TEXT]               text box bottom-left (default \"MTG FCI  {composite}  {time}\")\n"
        "  --label-color COLOR          label text color (default: black)\n"
        "  --gif | --mp4                animate each composite across all slots (mp4 needs ffmpeg)\n"
        "  --fps N                      animation frames per second (default: 4)\n"
        "  --no-frames                  with --gif/--mp4: don't keep the single images\n"
        "  --no-hrfi                    ignore HRFI files (default: HRFI channels replace FDHSI ones)\n"
        "  --resample nearest|bilinear  (default: nearest)\n"
        "  --name-template T            default: {seq}_{composite}_{timestamp}_{west}_{south}_{east}_{north}.png\n"
        "  --max-pixels N               pixel guard (default: 150000000)\n"
        "  --compress fast|default|best (default: fast)\n"
        "  --seq-start N                first sequence number (default: 1)\n"
        "  --seq-width N                zero-padding width (default: 3)\n"
        "  --threads N                  worker threads (default: all cores)\n"
        "  --no-flip-x                  do not mirror scan angle x\n"
        "  --no-crop                    read the full disk even if --bbox covers less\n"
        "  --overwrite                  overwrite existing outputs\n",
        VERSION);
}

/// Pulls the value of `--flag value` or `--flag=value`.
static string take_val(const string& arg, const std::vector<string>& args, size_t& i) {
    size_t eq = arg.find('=');
    if (eq != string::npos) return arg.substr(eq + 1);
    ++i;
    if (i >= args.size()) throw Error("missing value for " + arg);
    return args[i];
}
/// `--name` -> {true, none}, `--name=value` -> {true, value}, else {false, none}.
static std::pair<bool, std::optional<string>> opt_flag(const string& arg, const string& name) {
    if (arg == name) return {true, std::nullopt};
    if (starts_with(arg, name) && arg.size() > name.size() && arg[name.size()] == '=')
        return {true, arg.substr(name.size() + 1)};
    return {false, std::nullopt};
}
static bool is_flag(const string& arg, const string& name) { return arg == name || starts_with(arg, name + "="); }

/// File name with the extension of the output format.
static string with_ext(const string& name, Format f) {
    string lower = to_lower(name);
    size_t stem_len = name.size();
    for (auto e : {".png", ".tiff", ".tif"})
        if (ends_with(lower, e)) {
            stem_len = name.size() - std::strlen(e);
            break;
        }
    return name.substr(0, stem_len) + (f == Format::Png ? ".png" : ".tif");
}

static bool ffmpeg_available() {
    pid_t pid;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    char a0[] = "ffmpeg", a1[] = "-version";
    char* argv[] = {a0, a1, nullptr};
    int rc = posix_spawnp(&pid, "ffmpeg", &fa, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    if (rc != 0) return false;
    int st;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    return true;
}

static void run_render(const std::vector<string>& args) {
    if (args.empty()) throw Error("render requires <COMPOSITE>");
    const string& comp_arg = args[0];
    fs::path out_dir = "fcirgb_out";
    std::optional<string> bbox_s, res_s;
    Proj proj = Proj::Merc;
    Format fmt_ = Format::Png;
    bool world = false, sunz = false;
    std::optional<string> night;
    std::pair<double, double> twilight{85.0, 88.0};
    Resample resample = Resample::Nearest;
    string tpl = "{seq}_{composite}_{timestamp}_{west}_{south}_{east}_{north}.png";
    size_t max_pixels = 150000000;
    CompressMode cm = CompressMode::Fast;
    size_t seq_start = 1, seq_width = 3;
    bool flip_x = true, crop = true, overwrite = false;
    size_t threads = 0;
    std::vector<fs::path> inputs;
    // overlays
    std::optional<Rgba> coast, borders;
    std::optional<double> grid;
    Rgba grid_color{255, 255, 255, 110};
    std::vector<fs::path> line_files;
    Rgba lines_color{0, 255, 255, 255};
    double line_width = 1.0;
    std::optional<string> label_tpl;
    Rgba label_color{0, 0, 0, 255};
    std::optional<string> detail;
    // animation
    std::optional<AnimKind> anim_kind;
    double fps = 4.0;
    bool no_frames = false, hrfi = true;

    for (size_t i = 1; i < args.size(); ++i) {
        const string& a = args[i];
        if (a == "-o" || is_flag(a, "--out-dir")) {
            out_dir = take_val(a, args, i);
        } else if (is_flag(a, "--bbox")) {
            bbox_s = take_val(a, args, i);
        } else if (is_flag(a, "--res")) {
            res_s = take_val(a, args, i);
        } else if (is_flag(a, "--proj")) {
            proj = parse_proj(take_val(a, args, i));
        } else if (is_flag(a, "--format")) {
            string v = norm_name(take_val(a, args, i));
            if (v == "png") fmt_ = Format::Png;
            else if (v == "tif" || v == "tiff" || v == "geotiff") fmt_ = Format::Tif;
            else throw Error("bad --format value: " + v + " (use png or tif)");
        } else if (a == "--world-file") {
            world = true;
        } else if (a == "--sunz") {
            sunz = true;
        } else if (is_flag(a, "--night")) {
            night = take_val(a, args, i);
        } else if (is_flag(a, "--twilight")) {
            auto v = parse_list(take_val(a, args, i), 2, "--twilight needs LO,HI solar zenith angles in degrees");
            if (!(v[0] < v[1])) throw Error("--twilight: LO must be smaller than HI");
            twilight = {v[0], v[1]};
        } else if (is_flag(a, "--resample")) {
            string v = norm_name(take_val(a, args, i));
            if (v == "nearest") resample = Resample::Nearest;
            else if (v == "bilinear") resample = Resample::Bilinear;
            else throw Error("bad --resample value: " + v);
        } else if (is_flag(a, "--name-template")) {
            tpl = take_val(a, args, i);
        } else if (is_flag(a, "--max-pixels")) {
            max_pixels = num<size_t>(take_val(a, args, i), "--max-pixels");
        } else if (is_flag(a, "--compress")) {
            string v = norm_name(take_val(a, args, i));
            if (v == "fast") cm = CompressMode::Fast;
            else if (v == "default") cm = CompressMode::Default;
            else if (v == "best") cm = CompressMode::Best;
            else throw Error("bad --compress value: " + v);
        } else if (is_flag(a, "--seq-start")) {
            seq_start = num<size_t>(take_val(a, args, i), "--seq-start");
        } else if (is_flag(a, "--seq-width")) {
            seq_width = num<size_t>(take_val(a, args, i), "--seq-width");
        } else if (is_flag(a, "--threads")) {
            threads = num<size_t>(take_val(a, args, i), "--threads");
        } else if (auto f = opt_flag(a, "--coastlines"); f.first) {
            coast = f.second ? parse_color(*f.second) : Rgba{255, 255, 0, 255};
        } else if (auto f = opt_flag(a, "--borders"); f.first) {
            borders = f.second ? parse_color(*f.second) : Rgba{255, 255, 255, 220};
        } else if (auto f = opt_flag(a, "--grid"); f.first) {
            double st = f.second ? num<double>(*f.second, "--grid") : 10.0;
            if (!(st > 0.0 && st <= 90.0)) throw Error("--grid step must be in (0, 90] degrees");
            grid = st;
        } else if (is_flag(a, "--grid-color")) {
            grid_color = parse_color(take_val(a, args, i));
        } else if (is_flag(a, "--lines-color")) {
            lines_color = parse_color(take_val(a, args, i));
        } else if (is_flag(a, "--label-color")) {
            label_color = parse_color(take_val(a, args, i));
        } else if (is_flag(a, "--lines")) {
            line_files.emplace_back(take_val(a, args, i));
        } else if (is_flag(a, "--line-width")) {
            line_width = num<double>(take_val(a, args, i), "--line-width");
            if (!(line_width > 0.0 && line_width <= 50.0)) throw Error("--line-width must be in (0, 50] pixels");
        } else if (auto f = opt_flag(a, "--label"); f.first) {
            label_tpl = f.second.value_or("MTG FCI\n{composite}\n{time}");
        } else if (is_flag(a, "--overlay-detail")) {
            string d = to_lower(take_val(a, args, i));
            if (d != "50m" && d != "10m" && d != "auto") throw Error("--overlay-detail: use 50m, 10m or auto");
            detail = d != "auto" ? std::optional<string>(d) : std::nullopt;
        } else if (a == "--gif") {
            anim_kind = AnimKind::Gif;
        } else if (a == "--mp4") {
            anim_kind = AnimKind::Mp4;
        } else if (is_flag(a, "--fps")) {
            fps = num<double>(take_val(a, args, i), "--fps");
            if (!(fps > 0.0 && fps <= 100.0)) throw Error("--fps must be in (0, 100]");
        } else if (a == "--no-frames") {
            no_frames = true;
        } else if (a == "--no-hrfi") {
            hrfi = false;
        } else if (a == "--no-flip-x") {
            flip_x = false;
        } else if (a == "--no-crop") {
            crop = false;
        } else if (a == "--overwrite") {
            overwrite = true;
        } else if (starts_with(a, "--")) {
            throw Error("unknown option " + a + " (see fcirgb --help)");
        } else {
            inputs.emplace_back(a);
        }
    }
    if (inputs.empty()) throw Error("no input files or directories provided");
    if (threads > 0) g_threads = threads;
    if (world && fmt_ != Format::Png)
        std::fprintf(stderr, "note: --world-file only applies to PNG (GeoTIFF carries its georeferencing inside).\n");

    // ---- what to make ----
    std::vector<Job> jobs;
    for (auto& raw : split(comp_arg, ',')) {
        string part = trim(raw);
        if (part.empty()) continue;
        if (const Recipe* r = find_recipe(part)) {
            jobs.push_back(Job{Job::Rgb, r, nullptr, {}});
        } else if (auto it = std::find_if(ALL_CHANNELS.begin(), ALL_CHANNELS.end(), [&](const char* c) { return norm_name(part) == c; });
                   it != ALL_CHANNELS.end()) {
            jobs.push_back(Job{Job::Channel, nullptr, nullptr, *it});
        } else {
            std::vector<string> names, chs;
            for (auto& r : RECIPES) names.emplace_back(r.name);
            for (auto c : ALL_CHANNELS) chs.emplace_back(c);
            throw Error("unknown composite " + debug_str(part) + "; available: " + join(names, ", ") + " (or a channel: " +
                        join(chs, ", ") + ")");
        }
    }
    if (jobs.empty()) throw Error("no composite given");
    if (night) {
        const Recipe* nr = find_recipe(*night);
        if (!nr) throw Error("--night: unknown composite " + debug_str(*night));
        bool used = false;
        for (auto& j : jobs)
            if (j.type == Job::Rgb && j.day->daytime) {
                j = Job{Job::Blend, j.day, nr, {}};
                used = true;
            }
        if (!used) std::fprintf(stderr, "note: --night only applies to daytime (☀) composites; nothing to blend.\n");
    }
    bool any_channel = std::any_of(jobs.begin(), jobs.end(), [](const Job& j) { return j.type == Job::Channel; });
    if (fmt_ == Format::Png && any_channel && !no_frames)
        throw Error("single channels are written as calibrated float32 GeoTIFF: add --format tif");
    if (no_frames && !anim_kind) throw Error("--no-frames only makes sense with --gif or --mp4");
    if (anim_kind == AnimKind::Mp4 && !ffmpeg_available()) throw Error("--mp4 needs ffmpeg on the PATH (or use --gif)");

    // ---- overlays (drawn on RGB outputs) ----
    std::vector<Lines> custom_lines;
    for (auto& f : line_files) custom_lines.push_back(std::make_shared<std::vector<Polyline>>(load_geojson_lines(f)));
    Lines grid_data = grid ? std::make_shared<std::vector<Polyline>>(grid_lines(*grid)) : nullptr;
    std::map<string, Lines> ne_cache;
    auto natural_earth = [&](const string& key) -> Lines {
        auto it = ne_cache.find(key);
        if (it != ne_cache.end()) return it->second;
        Blob blob = key == "coast_50m" ? COAST_50M() : key == "coast_10m" ? COAST_10M() : key == "borders_50m" ? BORDERS_50M() : BORDERS_10M();
        Lines v = std::make_shared<std::vector<Polyline>>(decode_fcov(blob));
        ne_cache[key] = v;
        return v;
    };
    bool wants_overlay = coast || borders || grid || !line_files.empty() || label_tpl;
    if (wants_overlay && any_channel)
        std::fprintf(stderr, "note: overlays are drawn on RGB composites only, not on single-channel data.\n");

    // ---- output grid ----
    ResSpec res = res_s ? parse_res(*res_s) : proj == Proj::Geos ? ResSpec{ResSpec::Native, 0} : ResSpec{ResSpec::Km, 4.0};
    std::optional<std::array<double, 4>> bbox;
    if (bbox_s) bbox = parse_bbox(*bbox_s);
    else if (proj != Proj::Geos) bbox = std::array<double, 4>{-75.0, -65.0, 75.0, 65.0};
    // Merc / LatLon grids are known now; the geos grid follows the source pixels and is made after reading.
    std::optional<OutGrid> fixed;
    if (proj == Proj::Geos) {
        if (res.t == ResSpec::Deg) throw Error("--proj geos: give --res in km or `native`");
        if (bbox) OutGrid::check_bbox(*bbox, 90.0);
    } else {
        if (res.t == ResSpec::Native) throw Error("--res native is only for --proj geos");
        if (proj == Proj::Merc)
            fixed = OutGrid::create(*bbox, res.t == ResSpec::Km ? res.v * 1000.0 : res.v * KM_PER_DEG * 1000.0);
        else
            fixed = OutGrid::latlon(*bbox, res.t == ResSpec::Km ? res.v / KM_PER_DEG : res.v);
    }
    auto check_size = [&](const OutGrid& g) {
        size_t n = (g.height && g.width > SIZE_MAX / g.height) ? SIZE_MAX : g.width * g.height;
        if (n > max_pixels)
            throw Error(fmt("output would be %zux%zu = %zu px (> --max-pixels %zu); use a larger --res or a smaller --bbox", g.width,
                            g.height, n, max_pixels));
    };
    if (fixed) check_size(*fixed);
    // Area to read (scan angles) for the bbox; none = whole disk.
    auto bbox_window = [&](const Geos& p) {
        auto b = *bbox;
        double step = fmax_(b[2] - b[0], b[3] - b[1]) / 1024.0;
        return compute_scan_window(p, OutGrid::latlon(b, step));
    };
    // Bounds used in file names: the grid's lon/lat bounds, or (geos) the requested bbox / visible disk.
    std::array<double, 4> label;
    if (fixed) {
        label = fixed->bounds();
    } else if (bbox) {
        label = *bbox;
    } else {
        Geos g = Geos::mtg();
        double r = rad2deg(std::acos(g.a / (g.h + g.a)));
        label = {-r, -r, r, r};
    }

    auto slots = discover_slots(inputs);
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    if (ec) throw Error(out_dir.string() + ": " + ec.message());
    std::vector<string> channels;
    for (auto& j : jobs)
        for (auto& ch : j.channels())
            if (std::find(channels.begin(), channels.end(), ch) == channels.end()) channels.push_back(ch);
    {
        std::vector<string> names, qch;
        for (auto& j : jobs) names.push_back(j.name());
        for (auto& ch : channels) qch.push_back(debug_str(ch));
        string size = fixed ? fmt("%zux%zu px", fixed->width, fixed->height) : string("geostationary grid");
        std::fprintf(stderr, "%s: %zu slot(s), channels [%s], output %s (%s)\n", join(names, ", ").c_str(), slots.size(),
                     join(qch, ", ").c_str(), size.c_str(),
                     proj == Proj::Merc ? "EPSG:3857" : proj == Proj::LatLon ? "EPSG:4326" : "native geos");
    }
    for (auto& j : jobs)
        if (j.type == Job::Rgb && j.day->daytime && !sunz)
            std::fprintf(stderr, "note: %s uses solar channels; the night side will be dark (try --sunz / --night).\n", j.day->name);

    RenderOpts ropts{resample, sunz, twilight};
    // One animation per RGB product, named after the first and last slot.
    std::vector<std::unique_ptr<Anim>> anims;
    for (auto& j : jobs) {
        if (!anim_kind) {
            anims.emplace_back();
            continue;
        }
        if (j.type == Job::Channel) {
            std::fprintf(stderr, "note: %s is a data channel; it is not animated.\n", j.name().c_str());
            anims.emplace_back();
            continue;
        }
        string first = format_timestamp(slots.front().start, slots.front().key);
        string last = format_timestamp(slots.back().start, slots.back().key);
        const char* ext = *anim_kind == AnimKind::Gif ? "gif" : "mp4";
        fs::path path = out_dir / (j.name() + "_" + first + "_" + last + "." + ext);
        if (fs::exists(path) && !overwrite) throw Error(path.string() + " exists (use --overwrite)");
        anims.push_back(std::make_unique<Anim>(*anim_kind, path, fps));
    }
    if (anim_kind && slots.size() == 1) std::fprintf(stderr, "note: only one slot found; the animation will have a single frame.\n");

    for (size_t si = 0; si < slots.size(); ++si) {
        const Slot& slot = slots[si];
        string ts = format_timestamp(slot.start, slot.key);
        std::vector<fs::path> paths;
        for (size_t k = 0; k < jobs.size(); ++k) {
            size_t seq = seq_start + si * jobs.size() + k;
            fs::path path = out_dir / with_ext(format_name(tpl, seq, seq_width, jobs[k].name(), ts, label), fmt_);
            if (fs::exists(path) && !overwrite && !no_frames) throw Error(path.string() + " exists (use --overwrite)");
            paths.push_back(path);
        }

        auto t0 = Clock::now();
        CullFn cull_fixed, cull_bbox;
        const CullFn* cull = nullptr;
        if (crop && fixed) {
            OutGrid g = *fixed;
            cull_fixed = [g](const Geos& p) { return compute_scan_window(p, g); };
            cull = &cull_fixed;
        } else if (crop && bbox) {
            cull_bbox = bbox_window;
            cull = &cull_bbox;
        }
        Loaded ld;
        try {
            ld = load_slot(slot.files, channels, flip_x, cull, hrfi);
        } catch (const Error& e) {
            throw Error(fmt("loading slot %s (%zu files): %s", slot.key.c_str(), slot.files.size(), e.what()));
        }
        const Geos& params = ld.params;
        const GridMap& grids = ld.grids;
        const LoadStats& ls = ld.st;
        double read_s = secs_since(t0);

        OutGrid og;
        if (fixed) {
            og = *fixed;
        } else {
            std::optional<std::array<double, 4>> win;
            if (bbox) {
                ScanWindow w = bbox_window(params);
                if (!w.any) throw Error("the --bbox is not seen by the satellite");
                win = std::array<double, 4>{w.xmin - w.margin, w.xmax + w.margin, w.ymin - w.margin, w.ymax + w.margin};
            }
            std::optional<double> r;
            if (res.t == ResSpec::Km) r = res.v * 1000.0 / params.h;
            og = OutGrid::geostationary(params, win, r, grids);
            check_size(og);
        }
        std::optional<Sun> sun;
        if (slot.start) sun = Sun::at(*slot.start, 300.0);  // mid-slot: start + 5 min

        // Overlay layers for this grid (Natural Earth detail follows the pixel size).
        Overlay overlay;
        overlay.label = label_tpl;
        overlay.label_color = label_color;
        if (wants_overlay) {
            double px_km = og.proj == Proj::Merc ? og.res_x / 1000.0 : og.proj == Proj::LatLon ? og.res_x * KM_PER_DEG : og.res_x * og.geos.h / 1000.0;
            string d = detail.value_or(px_km < 3.0 ? "10m" : "50m");
            bool ten = d == "10m";
            if (grid_data) overlay.layers.push_back({grid_data, grid_color, line_width * 0.8});
            if (borders) overlay.layers.push_back({natural_earth(ten ? "borders_10m" : "borders_50m"), *borders, line_width});
            if (coast) overlay.layers.push_back({natural_earth(ten ? "coast_10m" : "coast_50m"), *coast, line_width});
            for (auto& l : custom_lines) overlay.layers.push_back({l, lines_color, line_width});
        }
        string time_txt = pretty_time(slot.start);

        // Products are rendered together (one projection and one sampling pass for all of them), in
        // groups of at most ~1 GiB of output images. A product that needs the sun when the slot time
        // is unknown starts its own group, so everything before it is still written, as in Rust.
        std::vector<Image> imgs;
        size_t g_lo = 0, g_hi = 0;
        double group_render_s = 0.0;
        const size_t px_bytes = og.width * og.height * 4;
        for (size_t k = 0; k < jobs.size(); ++k) {
            const Job& job = jobs[k];
            const fs::path& path = paths[k];
            if (k == g_hi) {
                auto needs_sun = [&](const Job& j) { return !sun && (sunz || j.type == Job::Blend); };
                g_lo = k;
                g_hi = k + 1;
                size_t bytes = px_bytes;
                while (g_hi < jobs.size() && !needs_sun(jobs[k]) && !needs_sun(jobs[g_hi]) && bytes + px_bytes <= (size_t(1) << 30)) {
                    bytes += px_bytes;
                    ++g_hi;
                }
                auto t = Clock::now();
                imgs = render_many(params, og, std::vector<Job>(jobs.begin() + long(g_lo), jobs.begin() + long(g_hi)), grids, ropts,
                                   sun ? &*sun : nullptr);
                group_render_s = secs_since(t) / double(g_hi - g_lo);
            }
            Image img = std::move(imgs[k - g_lo]);
            auto r0 = Clock::now();
            if (img.rgba) {
                if (!overlay.empty()) overlay.draw(img.px.data(), og, job.name(), ts, time_txt);
                if (anims[k]) anims[k]->push(img.px.data(), og.width, og.height);
            }
            auto r1 = Clock::now();
            const char* units = nullptr;
            if (job.type == Job::Channel) units = is_reflective(job.chan) ? "reflectance %" : "brightness temperature K";
            Meta meta = metadata(og, job.name(), ts, units);
            if (!no_frames) {
                if (fmt_ == Format::Tif) {
                    write_geotiff(path, img, og, meta, cm);
                } else {
                    write_png(path, img.px.data(), og, meta, cm);
                    if (world) write_world_files(path, og);
                }
            }
            auto r2 = Clock::now();
            string line = no_frames ? fmt("[%zu/%zu] %s %s (frame)", si + 1, slots.size(), job.name().c_str(), ts.c_str())
                                    : fmt("[%zu/%zu] %s", si + 1, slots.size(), path.c_str());
            if (k == 0) {
                line += fmt("  read %.2fs (meta %.2fs, data %.2fs, %zu chunks: %zu direct, %zu fallback, %zu outside bbox, %.1f MiB compressed)",
                            read_s, ls.meta_s, ls.data_s, ls.tasks, ls.direct, ls.fallback, ls.skipped, double(ls.raw_bytes) / 1048576.0);
                if (!ls.hrfi.empty()) line += "  HRFI: " + join(ls.hrfi, ",");
                if (!fixed) line += fmt("  %zux%zu px", og.width, og.height);
            }
            std::fprintf(stderr, "%s  render %.2fs  write %.2fs\n", line.c_str(),
                         group_render_s + std::chrono::duration<double>(r1 - r0).count(), std::chrono::duration<double>(r2 - r1).count());
        }
    }
    for (auto& a : anims) {
        if (!a) continue;
        auto t = Clock::now();
        a->finish();
        std::fprintf(stderr, "animation: %s (%zu frames, finished in %.2fs)\n", a->path().c_str(), a->frames(), secs_since(t));
    }
}

static void run_project(const std::vector<string>& args) {
    std::optional<double> lon, lat, x, y;
    double lon0 = 0.0;
    for (size_t i = 0; i < args.size(); ++i) {
        const string a = args[i];
        double v = num<double>(take_val(a, args, i), a);
        string key = a.substr(0, a.find('='));
        if (key == "--lon") lon = v;
        else if (key == "--lat") lat = v;
        else if (key == "--x") x = v;
        else if (key == "--y") y = v;
        else if (key == "--lon0") lon0 = v;
        else throw Error("unknown project flag: " + a);
    }
    Geos p = Geos::from_rf(Geos::MTG_H, Geos::MTG_A, Geos::MTG_RF, lon0);
    if (lon && lat && !x && !y) {
        auto s = p.lonlat_to_scan(*lon, *lat);
        if (!s) std::printf("{\"visible\":false}\n");
        else std::printf("{\"visible\":true,\"x\":%s,\"y\":%s}\n", fmt_f64(s->first).c_str(), fmt_f64(s->second).c_str());
    } else if (!lon && !lat && x && y) {
        auto s = p.scan_to_lonlat(*x, *y);
        if (!s) std::printf("{\"visible\":false}\n");
        else std::printf("{\"visible\":true,\"lon\":%s,\"lat\":%s}\n", fmt_f64(s->first).c_str(), fmt_f64(s->second).c_str());
    } else {
        throw Error("provide either --lon and --lat, or --x and --y");
    }
}

#ifndef FCIRGB_NO_MAIN
int main(int argc, char** argv) {
    std::vector<string> args(argv, argv + argc);
    if (args.size() < 2) {
        print_help();
        return 1;
    }
    try {
        const string& cmd = args[1];
        if (cmd == "-V" || cmd == "--version") {
            std::printf("fcirgb %s\n", VERSION);
        } else if (cmd == "-h" || cmd == "--help") {
            print_help();
        } else if (cmd == "recipes") {
            for (auto& r : RECIPES) std::printf("%-20s%s\n", r.name, r.desc);
        } else if (cmd == "info") {
            if (args.size() < 3) throw Error("info requires <FILE.nc>");
            std::fputs(describe_file(args[2]).c_str(), stdout);
        } else if (cmd == "project") {
            run_project(std::vector<string>(args.begin() + 2, args.end()));
        } else if (cmd == "render") {
            run_render(std::vector<string>(args.begin() + 2, args.end()));
        } else {
            throw Error("unknown command: " + cmd);
        }
    } catch (const std::exception& e) {
        std::fflush(stdout);
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
#endif

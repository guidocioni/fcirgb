// fcirgb_cpp.cpp — Single-file C++17 CLI for MTG FCI L1C -> Web-Mercator RGB PNGs
// Build:
//   g++ -O3 -march=native -std=c++17 -fopenmp fcirgb_cpp.cpp \
//     $(pkg-config --cflags --libs hdf5 libpng) -lz -lm -o fcirgb_cpp
// Faster inflate (recommended, ~2x zlib) with libdeflate:
//   g++ -O3 -march=native -std=c++17 -fopenmp -DFCIRGB_USE_LIBDEFLATE fcirgb_cpp.cpp \
//     $(pkg-config --cflags --libs hdf5 libpng libdeflate) -lz -lm -o fcirgb_cpp

#include <hdf5.h>
#include <png.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

static constexpr const char* kVersion = "0.3.0-cpp-fast";
static constexpr double kPi = 3.141592653589793238462643383279502884;
static constexpr double kAuKm = 149597870.7;
static constexpr double kMercR = 6378137.0;
static constexpr double kMaxMercLat = 85.05112878;

static constexpr std::array<const char*, 16> kAllChannels = {
    "vis_04", "vis_05", "vis_06", "vis_08", "vis_09", "nir_13", "nir_16", "nir_22",
    "ir_38",  "wv_63",  "wv_73",  "ir_87",  "ir_97",  "ir_105", "ir_123", "ir_133"
};

static inline double deg2rad(double d) { return d * (kPi / 180.0); }
static inline double rad2deg(double r) { return r * (180.0 / kPi); }

static std::string to_lower_dashes(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        out.push_back(lc == '-' ? '_' : lc);
    }
    return out;
}

static bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

static bool is_reflective_channel(std::string_view ch) {
    return starts_with(ch, "vis") || starts_with(ch, "nir");
}

// ---------------------------------------------------------------------------
// Radiance calibration (matches calib.rs / EUMETSAT MTG FCI L1C / satpy)
// ---------------------------------------------------------------------------
static inline double rad_to_bt(double rad, double vc, double a, double b, double c1, double c2) {
    if (!(rad > 0.0) || !std::isfinite(rad)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double nom = c2 * vc;
    double denom = a * std::log(1.0 + c1 * std::pow(vc, 3) / rad);
    if (!std::isfinite(denom) || denom == 0.0 || a == 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return nom / denom - b / a;
}

static inline double rad_to_refl(double rad, double cesi, double sun_earth_au) {
    if (!std::isfinite(rad) || !std::isfinite(cesi) || cesi == 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return 100.0 * rad * kPi * sun_earth_au * sun_earth_au / cesi;
}

// ---------------------------------------------------------------------------
// Geostationary (CGMS / CF sweep_angle_axis = y)
// ---------------------------------------------------------------------------
struct GeosParams {
    static constexpr double kMtgA = 6378137.0;
    static constexpr double kMtgRf = 298.257223563;
    static constexpr double kMtgH = 35786400.0;

    double h = kMtgH;
    double a = kMtgA;
    double b = kMtgA * (1.0 - 1.0 / kMtgRf);
    double lon0_deg = 0.0;

    static GeosParams from_inv_flattening(double h_, double a_, double rf_, double lon0_) {
        double b_ = (rf_ != 0.0) ? a_ * (1.0 - 1.0 / rf_) : a_;
        return GeosParams{h_, a_, b_, lon0_};
    }

    static GeosParams mtg() {
        return from_inv_flattening(kMtgH, kMtgA, kMtgRf, 0.0);
    }

    double sat_radius() const { return h + a; }
    double e2() const { return 1.0 - (b * b) / (a * a); }

    struct RowTrig {
        double a_cos;
        double b_sin;
        double cphi;
        double sphi;
    };

    struct ColTrig {
        double s;
        double c;
    };

    RowTrig row_trig(double lat_deg) const {
        double phi = deg2rad(lat_deg);
        double phic = std::atan(((b * b) / (a * a)) * std::tan(phi));
        double sphi = std::sin(phic);
        double cphi = std::cos(phic);
        double rl = b / std::sqrt(std::max(1e-18, 1.0 - e2() * cphi * cphi));
        return RowTrig{rl * cphi, rl * sphi, cphi, sphi};
    }

    ColTrig col_trig(double lon_deg) const {
        double dlon = deg2rad(lon_deg - lon0_deg);
        return ColTrig{std::sin(dlon), std::cos(dlon)};
    }

    std::optional<std::pair<double, double>> scan_from(const RowTrig& r, const ColTrig& c) const {
        double hs = sat_radius();
        double r1 = hs - r.a_cos * c.c;
        double r2 = -r.a_cos * c.s;
        double r3 = -r.b_sin;
        double dot = r1 * r.cphi * c.c + r2 * r.cphi * c.s + r3 * r.sphi;
        if (dot <= 0.0) return std::nullopt;
        double rn = std::sqrt(r1 * r1 + r2 * r2 + r3 * r3);
        double x = std::atan2(-r2, r1);
        double y = std::asin(std::clamp(-r3 / rn, -1.0, 1.0));
        return std::make_pair(x, y);
    }

    std::optional<std::pair<double, double>> lonlat_to_scan(double lon_deg, double lat_deg) const {
        return scan_from(row_trig(lat_deg), col_trig(lon_deg));
    }

    std::optional<std::pair<double, double>> scan_to_lonlat(double x, double y) const {
        double hs = sat_radius();
        double sx = std::sin(x), cx = std::cos(x);
        double sy = std::sin(y), cy = std::cos(y);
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
        double lon = lon0_deg + rad2deg(std::atan2(s2, s1));
        return std::make_pair(lon, rad2deg(lat));
    }
};

// ---------------------------------------------------------------------------
// Web-Mercator (EPSG:3857)
// ---------------------------------------------------------------------------
static inline double lon_to_x(double lon_deg) { return kMercR * deg2rad(lon_deg); }
static inline double lat_to_y(double lat_deg) {
    return kMercR * std::log(std::tan(kPi / 4.0 + deg2rad(lat_deg) / 2.0));
}
static inline double x_to_lon(double x) { return rad2deg(x / kMercR); }
static inline double y_to_lat(double y) {
    return rad2deg(2.0 * std::atan(std::exp(y / kMercR)) - kPi / 2.0);
}

struct OutGrid {
    double x_min = 0.0;
    double y_max = 0.0;
    double res = 4000.0;
    size_t width = 1;
    size_t height = 1;

    static OutGrid create(const std::array<double, 4>& bbox, double res_m) {
        double w = bbox[0], s = bbox[1], e = bbox[2], n = bbox[3];
        if (!(w < e && s < n)) {
            throw std::runtime_error("bbox must satisfy west < east and south < north");
        }
        if (s < -kMaxMercLat || n > kMaxMercLat) {
            throw std::runtime_error("latitudes out of Web-Mercator bounds");
        }
        if (!(std::isfinite(res_m) && res_m > 0.0)) {
            throw std::runtime_error("resolution must be > 0");
        }
        double xmin = lon_to_x(w);
        double ymax = lat_to_y(n);
        size_t width = std::max<size_t>(1, static_cast<size_t>(std::llround((lon_to_x(e) - xmin) / res_m)));
        size_t height = std::max<size_t>(1, static_cast<size_t>(std::llround((ymax - lat_to_y(s)) / res_m)));
        return OutGrid{xmin, ymax, res_m, width, height};
    }

    double lon_of_col(size_t i) const {
        return x_to_lon(x_min + (static_cast<double>(i) + 0.5) * res);
    }

    double lat_of_row(size_t j) const {
        return y_to_lat(y_max - (static_cast<double>(j) + 0.5) * res);
    }

    std::array<double, 4> bounds() const {
        return {
            x_to_lon(x_min),
            y_to_lat(y_max - static_cast<double>(height) * res),
            x_to_lon(x_min + static_cast<double>(width) * res),
            y_to_lat(y_max)
        };
    }
};

// ---------------------------------------------------------------------------
// Native scan-angle Grid & samplers
// ---------------------------------------------------------------------------
enum class ResampleMode { Nearest, Bilinear };

// Allocator that skips value-initialisation on resize(): grids are hundreds of MB and are
// completely overwritten by the (parallel) reader, so zero-filling them first is wasted work.
template <class T>
struct NoInitAlloc : std::allocator<T> {
    template <class U> struct rebind { using other = NoInitAlloc<U>; };
    NoInitAlloc() = default;
    template <class U> NoInitAlloc(const NoInitAlloc<U>&) noexcept {}
    template <class U> void construct(U* p) noexcept(std::is_nothrow_default_constructible<U>::value) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A> void construct(U* p, A&&... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
};

struct Grid {
    size_t ncols = 0;
    size_t nrows = 0;
    double x0 = 0.0;
    double dx = 1.0;
    double y0 = 0.0;
    double dy = -1.0;
    std::vector<float, NoInitAlloc<float>> data;

    inline float nearest(double x, double y) const {
        double c = std::round((x - x0) / dx);
        double r = std::round((y - y0) / dy);
        if (c < 0.0 || r < 0.0 || c >= static_cast<double>(ncols) || r >= static_cast<double>(nrows)) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        return data[static_cast<size_t>(r) * ncols + static_cast<size_t>(c)];
    }

    inline float bilinear(double x, double y) const {
        double fc = (x - x0) / dx;
        double fr = (y - y0) / dy;
        if (fc < -0.5 || fr < -0.5 || fc > static_cast<double>(ncols) - 0.5 || fr > static_cast<double>(nrows) - 0.5) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        double c0 = std::floor(fc);
        double r0 = std::floor(fr);
        double tx = fc - c0;
        double ty = fr - r0;

        double acc = 0.0;
        double wsum = 0.0;
        const double drs[2] = {0.0, 1.0};
        const double wrs[2] = {1.0 - ty, ty};
        const double dcs[2] = {0.0, 1.0};
        const double wcs[2] = {1.0 - tx, tx};

        for (int ir = 0; ir < 2; ++ir) {
            for (int ic = 0; ic < 2; ++ic) {
                double c = c0 + dcs[ic];
                double r = r0 + drs[ir];
                if (c < 0.0 || r < 0.0 || c >= static_cast<double>(ncols) || r >= static_cast<double>(nrows)) {
                    continue;
                }
                float v = data[static_cast<size_t>(r) * ncols + static_cast<size_t>(c)];
                double w = wrs[ir] * wcs[ic];
                if (std::isfinite(v) && w > 0.0) {
                    acc += static_cast<double>(v) * w;
                    wsum += w;
                }
            }
        }
        return (wsum > 0.0) ? static_cast<float>(acc / wsum) : std::numeric_limits<float>::quiet_NaN();
    }

    inline float sample(ResampleMode mode, double x, double y) const {
        return (mode == ResampleMode::Nearest) ? nearest(x, y) : bilinear(x, y);
    }
};

// ---------------------------------------------------------------------------
// Recipes
// ---------------------------------------------------------------------------
enum class ExprKind { Ch, Diff, Func };
enum class FuncId { None, SnowBlue, TcRed, TcGreen, TcBlue };

struct ComponentSpec {
    ExprKind kind;
    const char* ch1;
    const char* ch2;
    FuncId func;
    float min_v;
    float max_v;
    float gamma;
};

struct Recipe {
    const char* name;
    const char* description;
    std::array<ComponentSpec, 3> comps;
    bool daytime_only;

    std::vector<const char*> channels() const {
        std::vector<const char*> out;
        auto add = [&](const char* c) {
            if (!c) return;
            if (std::find(out.begin(), out.end(), c) == out.end()) out.push_back(c);
        };
        for (const auto& comp : comps) {
            add(comp.ch1);
            add(comp.ch2);
            if (comp.func == FuncId::TcGreen) {
                add("vis_05");
                add("vis_08");
            }
        }
        return out;
    }
};

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-8.0f * (x - 0.5f)));
}
static inline float tc_gamma_f(float refl) {
    float t = std::clamp(refl / 110.0f, 0.0f, 1.0f);
    return std::pow(t, 1.0f / 2.3f);
}
static inline float eval_func(FuncId id, float v0, float v1) {
    switch (id) {
        case FuncId::SnowBlue:
            return std::clamp((v0 - 270.0f) * 0.5f, 0.0f, 30.0f);
        case FuncId::TcRed:
            return sigmoid_f(tc_gamma_f(v0));
        case FuncId::TcGreen: {
            float g = 0.85f * std::clamp(v0 / 110.0f, 0.0f, 1.0f) + 0.15f * std::clamp(v1 / 110.0f, 0.0f, 1.0f);
            return sigmoid_f(std::pow(g, 1.0f / 2.3f));
        }
        case FuncId::TcBlue:
            return sigmoid_f(tc_gamma_f(v0));
        default:
            return std::numeric_limits<float>::quiet_NaN();
    }
}

static inline uint8_t stretch_u8(float v, float min_v, float max_v, float inv_gamma) {
    float t = std::clamp((v - min_v) / (max_v - min_v), 0.0f, 1.0f);
    if (inv_gamma != 1.0f) {
        t = std::pow(t, inv_gamma);
    }
    return static_cast<uint8_t>(std::clamp(t * 255.0f + 0.5f, 0.0f, 255.0f));
}

static const std::vector<Recipe>& all_recipes() {
    static const std::vector<Recipe> kRecipes = {
        Recipe{"dust", "Dust RGB: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5",
               {ComponentSpec{ExprKind::Diff, "ir_123", "ir_105", FuncId::None, -7.1f, 2.4f, 1.0f},
                ComponentSpec{ExprKind::Diff, "ir_105", "ir_87",  FuncId::None,  0.2f, 12.7f, 2.5f},
                ComponentSpec{ExprKind::Ch,   "ir_105", nullptr,  FuncId::None, 260.9f, 289.0f, 1.0f}},
               false},
        Recipe{"ash", "Ash RGB: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5",
               {ComponentSpec{ExprKind::Diff, "ir_123", "ir_105", FuncId::None, -7.1f, 2.4f, 1.0f},
                ComponentSpec{ExprKind::Diff, "ir_105", "ir_87",  FuncId::None, -3.2f, 4.4f, 1.0f},
                ComponentSpec{ExprKind::Ch,   "ir_105", nullptr,  FuncId::None, 242.8f, 303.1f, 1.0f}},
               false},
        Recipe{"fog", "Fog RGB: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5",
               {ComponentSpec{ExprKind::Diff, "ir_123", "ir_105", FuncId::None, -4.0f, 2.0f, 1.0f},
                ComponentSpec{ExprKind::Diff, "ir_105", "ir_87",  FuncId::None,  0.0f, 6.0f, 1.0f},
                ComponentSpec{ExprKind::Ch,   "ir_105", nullptr,  FuncId::None, 243.0f, 283.0f, 1.0f}},
               false},
        Recipe{"night_microphysics", "Night microphysics: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5",
               {ComponentSpec{ExprKind::Diff, "ir_123", "ir_105", FuncId::None, -4.0f, 2.0f, 1.0f},
                ComponentSpec{ExprKind::Diff, "ir_105", "ir_87",  FuncId::None, -4.0f, 6.0f, 1.0f},
                ComponentSpec{ExprKind::Ch,   "ir_105", nullptr,  FuncId::None, 243.0f, 293.0f, 1.0f}},
               false},
        Recipe{"24h_microphysics", "24h microphysics: R=IR12.3-IR10.5, G=IR10.5-IR8.7, B=IR10.5",
               {ComponentSpec{ExprKind::Diff, "ir_123", "ir_105", FuncId::None, -7.1f, 2.4f, 1.0f},
                ComponentSpec{ExprKind::Diff, "ir_105", "ir_87",  FuncId::None,  0.2f, 5.2f, 1.2f},
                ComponentSpec{ExprKind::Ch,   "ir_105", nullptr,  FuncId::None, 247.8f, 303.1f, 1.0f}},
               false},
        Recipe{"airmass", "Airmass RGB: R=WV6.3-WV7.3, G=IR9.7-IR10.5, B=WV6.3 (inverted)",
               {ComponentSpec{ExprKind::Diff, "wv_63", "wv_73",  FuncId::None, -23.8f, 1.4f, 1.0f},
                ComponentSpec{ExprKind::Diff, "ir_97", "ir_105", FuncId::None, -39.7f, 4.1f, 1.0f},
                ComponentSpec{ExprKind::Ch,   "wv_63", nullptr,  FuncId::None, 244.5f, 209.4f, 1.0f}},
               false},
        Recipe{"overshooting_tops", "Overshooting tops: R=WV6.3-IR10.5, G=IR9.7-IR10.5, B=WV6.3 (inverted)",
               {ComponentSpec{ExprKind::Diff, "wv_63", "ir_105", FuncId::None, -23.8f, 6.4f, 1.0f},
                ComponentSpec{ExprKind::Diff, "ir_97", "ir_105", FuncId::None, -29.9f, 23.6f, 1.0f},
                ComponentSpec{ExprKind::Ch,   "wv_63", nullptr,  FuncId::None, 244.5f, 191.4f, 1.0f}},
               false},
        Recipe{"natural_color", "Natural colour: R=NIR1.6, G=VIS0.8, B=VIS0.6 (daytime only)",
               {ComponentSpec{ExprKind::Ch, "nir_16", nullptr, FuncId::None, 0.0f, 100.0f, 1.0f},
                ComponentSpec{ExprKind::Ch, "vis_08", nullptr, FuncId::None, 0.0f, 100.0f, 1.0f},
                ComponentSpec{ExprKind::Ch, "vis_06", nullptr, FuncId::None, 0.0f, 100.0f, 1.0f}},
               true},
        Recipe{"cloud_phase", "Cloud phase: R=NIR1.6, G=NIR2.2, B=VIS0.6 (daytime only)",
               {ComponentSpec{ExprKind::Ch, "nir_16", nullptr, FuncId::None, 0.0f, 50.0f, 1.0f},
                ComponentSpec{ExprKind::Ch, "nir_22", nullptr, FuncId::None, 0.0f, 50.0f, 1.0f},
                ComponentSpec{ExprKind::Ch, "vis_06", nullptr, FuncId::None, 0.0f, 100.0f, 1.0f}},
               true},
        Recipe{"day_microphysics", "Day microphysics: R=VIS0.8, G=NIR1.6, B=IR10.5 (daytime only)",
               {ComponentSpec{ExprKind::Ch, "vis_08", nullptr, FuncId::None,   0.0f,  60.0f, 1.0f},
                ComponentSpec{ExprKind::Ch, "nir_16", nullptr, FuncId::None,   0.0f,  60.0f, 2.5f},
                ComponentSpec{ExprKind::Ch, "ir_105", nullptr, FuncId::None, 203.0f, 323.0f, 1.0f}},
               true},
        Recipe{"cloud_type", "Cloud type: R=NIR1.3, G=VIS0.6, B=NIR1.6 (daytime only)",
               {ComponentSpec{ExprKind::Ch, "nir_13", nullptr, FuncId::None, 0.0f, 10.0f, 1.5f},
                ComponentSpec{ExprKind::Ch, "vis_06", nullptr, FuncId::None, 0.0f, 80.0f, 0.75f},
                ComponentSpec{ExprKind::Ch, "nir_16", nullptr, FuncId::None, 0.0f, 80.0f, 1.0f}},
               true},
        Recipe{"fire_temperature", "Fire temperature: R=IR3.8, G=NIR2.2, B=NIR1.6 (daytime only)",
               {ComponentSpec{ExprKind::Ch, "ir_38",  nullptr, FuncId::None, 273.0f, 333.0f, 0.4f},
                ComponentSpec{ExprKind::Ch, "nir_22", nullptr, FuncId::None,   0.0f, 100.0f, 1.0f},
                ComponentSpec{ExprKind::Ch, "nir_16", nullptr, FuncId::None,   0.0f,  75.0f, 1.0f}},
               true},
        Recipe{"snow", "Snow RGB: R=VIS0.8, G=NIR1.6, B=IR3.8 proxy (daytime only)",
               {ComponentSpec{ExprKind::Ch,   "vis_08", nullptr, FuncId::None,     0.0f, 100.0f, 1.7f},
                ComponentSpec{ExprKind::Ch,   "nir_16", nullptr, FuncId::None,     0.0f,  70.0f, 1.7f},
                ComponentSpec{ExprKind::Func, "ir_38",  nullptr, FuncId::SnowBlue, 0.0f,  30.0f, 1.7f}},
               true},
        Recipe{"true_color", "True colour: R=VIS0.6, G=VIS0.5+15% VIS0.8, B=VIS0.4 (daytime only)",
               {ComponentSpec{ExprKind::Func, "vis_06", nullptr, FuncId::TcRed,   0.0f, 1.0f, 1.0f},
                ComponentSpec{ExprKind::Func, "vis_05", nullptr, FuncId::TcGreen, 0.0f, 1.0f, 1.0f},
                ComponentSpec{ExprKind::Func, "vis_04", nullptr, FuncId::TcBlue,  0.0f, 1.0f, 1.0f}},
               true},
    };
    return kRecipes;
}

static const Recipe* find_recipe(std::string_view name) {
    std::string norm = to_lower_dashes(name);
    for (const auto& r : all_recipes()) {
        if (norm == r.name) return &r;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Input discovery & slot grouping
// ---------------------------------------------------------------------------
struct Slot {
    std::string key;
    std::optional<std::string> start;
    std::vector<fs::path> files;
};

static bool is_digits_n(std::string_view s, size_t n) {
    if (s.size() != n) return false;
    for (unsigned char c : s) {
        if (!std::isdigit(c)) return false;
    }
    return true;
}

static std::pair<std::optional<std::string>, std::optional<std::string>> parse_fci_name(const fs::path& p) {
    std::string fname = p.filename().string();
    std::string_view stem = fname;
    if (stem.size() >= 3 && stem.substr(stem.size() - 3) == ".nc") {
        stem.remove_suffix(3);
    }
    std::vector<std::string_view> toks;
    size_t pos = 0;
    while (pos <= stem.size()) {
        size_t next = stem.find('_', pos);
        if (next == std::string_view::npos) {
            toks.push_back(stem.substr(pos));
            break;
        }
        toks.push_back(stem.substr(pos, next - pos));
        pos = next + 1;
    }
    std::vector<std::string_view> stamps;
    for (auto t : toks) {
        if (is_digits_n(t, 14)) stamps.push_back(t);
    }
    std::optional<std::string> start;
    if (stamps.size() == 1) start = std::string(stamps[0]);
    else if (stamps.size() >= 2) start = std::string(stamps[1]);

    std::optional<std::string> cycle;
    if (toks.size() >= 2 && is_digits_n(toks[toks.size() - 1], 4) && is_digits_n(toks[toks.size() - 2], 4)) {
        cycle = std::string(toks[toks.size() - 2]);
    }
    return {start, cycle};
}

static void collect_inputs(const fs::path& p, bool explicit_arg, std::vector<fs::path>& out) {
    std::error_code ec;
    if (fs::is_directory(p, ec)) {
        std::vector<fs::path> entries;
        for (const auto& de : fs::directory_iterator(p, ec)) {
            entries.push_back(de.path());
        }
        std::sort(entries.begin(), entries.end());
        for (const auto& e : entries) {
            collect_inputs(e, false, out);
        }
    } else if (fs::is_regular_file(p, ec)) {
        std::string ext = p.extension().string();
        std::string lc_ext = to_lower_dashes(ext);
        if (explicit_arg || lc_ext == ".nc") {
            out.push_back(p);
        }
    } else if (explicit_arg) {
        throw std::runtime_error("input not found: " + p.string());
    }
}

static std::vector<Slot> discover_slots(const std::vector<fs::path>& inputs) {
    std::vector<fs::path> files;
    for (const auto& p : inputs) {
        collect_inputs(p, true, files);
    }
    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());
    if (files.empty()) {
        throw std::runtime_error("no .nc files found in the given inputs");
    }

    std::map<std::string, Slot> groups;
    for (const auto& f : files) {
        auto [start, cycle] = parse_fci_name(f);
        std::string key;
        if (start && cycle && start->size() >= 8) {
            key = start->substr(0, 8) + "_" + *cycle;
        } else if (start) {
            key = *start;
        } else {
            key = "unknown";
        }
        auto& slot = groups[key];
        if (slot.key.empty()) slot.key = key;
        if (start && (!slot.start || *start < *slot.start)) {
            slot.start = start;
        }
        slot.files.push_back(f);
    }

    std::vector<Slot> slots;
    slots.reserve(groups.size());
    for (auto& [_, s] : groups) {
        slots.push_back(std::move(s));
    }
    std::sort(slots.begin(), slots.end(), [](const Slot& a, const Slot& b) {
        if (a.start != b.start) return a.start < b.start;
        return a.key < b.key;
    });
    return slots;
}

// ---------------------------------------------------------------------------
// Fast HDF5 / NetCDF4 FCI L1C reader
//
// Why this is structured the way it is:
//   * libhdf5 serialises (thread-safe build) or forbids (default build) concurrent
//     calls, so running H5Dread from many OpenMP threads gives no speed-up and the
//     in-library deflate/shuffle + type conversion all run on ONE core.
//   * Here, all HDF5 calls are funnelled through one mutex and kept tiny: metadata
//     is read once (serially), then each HDF5 chunk is fetched *still compressed*
//     with H5Dread_chunk. Inflate (zlib or libdeflate), unshuffle and calibration
//     then run in parallel outside the library, directly into the final grid.
//   * Integer counts (uint16 for FCI) are calibrated through a 65536-entry lookup
//     table, so the per-pixel log()/pow() of the Planck inversion disappears.
//   * Chunks whose scan-angle footprint cannot touch the output bbox are skipped.
//   * Datasets with filters we don't implement fall back to a chunk-aligned
//     H5Dread into the *native stored type* (no double conversion) — still with
//     the calibration done in parallel.
// ---------------------------------------------------------------------------
#ifdef FCIRGB_USE_LIBDEFLATE
#include <libdeflate.h>
#endif

#if defined(H5_VERSION_GE)
#  if H5_VERSION_GE(1, 10, 3)
#    define FCIRGB_HAVE_DIRECT_CHUNK 1
#  endif
#endif

struct ScanWindow {
    bool any = false;       // false => no output pixel sees the disk
    double xmin = 0.0, xmax = 0.0, ymin = 0.0, ymax = 0.0;  // in *file* scan-angle coords
    double margin = 0.0;
};

// Scan-angle extent (file coordinates) actually sampled by the renderer, estimated on a
// lattice with a margin equal to the largest jump between neighbouring lattice samples.
static ScanWindow compute_scan_window(const GeosParams& p, const OutGrid& out, bool flip_x) {
    ScanWindow win;
    const size_t w = out.width, h = out.height;
    const size_t step = std::max<size_t>(1, std::max(w, h) / 1024);
    std::vector<size_t> ci, rj;
    for (size_t i = 0; i < w; i += step) ci.push_back(i);
    if (ci.back() != w - 1) ci.push_back(w - 1);
    for (size_t j = 0; j < h; j += step) rj.push_back(j);
    if (rj.back() != h - 1) rj.push_back(h - 1);

    std::vector<GeosParams::ColTrig> cols(ci.size());
    for (size_t k = 0; k < ci.size(); ++k) cols[k] = p.col_trig(out.lon_of_col(ci[k]));

    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> px(ci.size(), nan), py(ci.size(), nan);
    double xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9, margin = 0.0;
    for (size_t jj = 0; jj < rj.size(); ++jj) {
        auto rt = p.row_trig(out.lat_of_row(rj[jj]));
        double lx = nan, ly = nan;
        for (size_t k = 0; k < ci.size(); ++k) {
            auto xy = p.scan_from(rt, cols[k]);
            double x = nan, y = nan;
            if (xy) {
                x = flip_x ? -xy->first : xy->first;
                y = xy->second;
                xmin = std::min(xmin, x); xmax = std::max(xmax, x);
                ymin = std::min(ymin, y); ymax = std::max(ymax, y);
                win.any = true;
                if (std::isfinite(lx)) margin = std::max({margin, std::abs(x - lx), std::abs(y - ly)});
                if (std::isfinite(px[k])) margin = std::max({margin, std::abs(x - px[k]), std::abs(y - py[k])});
            }
            px[k] = x; py[k] = y; lx = x; ly = y;
        }
    }
    win.xmin = xmin; win.xmax = xmax; win.ymin = ymin; win.ymax = ymax;
    win.margin = margin;
    return win;
}

namespace h5u {

// Every libhdf5 call made while worker threads are alive goes through this lock.
static std::mutex g_h5;

struct HidGuard {
    hid_t id = H5I_INVALID_HID;
    explicit HidGuard(hid_t v = H5I_INVALID_HID) : id(v) {}
    ~HidGuard() { reset(); }
    HidGuard(const HidGuard&) = delete;
    HidGuard& operator=(const HidGuard&) = delete;
    HidGuard(HidGuard&& o) noexcept : id(o.id) { o.id = H5I_INVALID_HID; }
    HidGuard& operator=(HidGuard&& o) noexcept {
        if (this != &o) { reset(); id = o.id; o.id = H5I_INVALID_HID; }
        return *this;
    }
    void reset(hid_t v = H5I_INVALID_HID) {
        if (id > 0) {
            H5I_type_t t = H5Iget_type(id);
            if (t == H5I_FILE) H5Fclose(id);
            else if (t == H5I_DATASET) H5Dclose(id);
            else if (t == H5I_DATASPACE) H5Sclose(id);
            else if (t == H5I_ATTR) H5Aclose(id);
            else if (t == H5I_DATATYPE) H5Tclose(id);
            else if (t == H5I_GENPROP_LST) H5Pclose(id);
        }
        id = v;
    }
};

static inline void silence_h5_errors() {
    // Error stacks are per-thread in thread-safe builds, so do this once per thread.
    thread_local bool done = false;
    if (!done) { H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr); done = true; }
}

// H5Lexists on "a/b/c" fails if "a/b" is missing on some versions; walk it component-wise.
static bool exists(hid_t loc, const char* path) {
    std::string_view p(path);
    size_t pos = 0;
    while (true) {
        size_t slash = p.find('/', pos);
        std::string prefix(p.substr(0, slash));
        if (H5Lexists(loc, prefix.c_str(), H5P_DEFAULT) <= 0) return false;
        if (slash == std::string_view::npos) return true;
        pos = slash + 1;
    }
}

static std::vector<double> attr_f64_vec(hid_t obj, const char* name) {
    if (H5Aexists(obj, name) <= 0) return {};
    HidGuard attr(H5Aopen(obj, name, H5P_DEFAULT));
    if (attr.id < 0) return {};
    HidGuard space(H5Aget_space(attr.id));
    hssize_t n = H5Sget_simple_extent_npoints(space.id);
    if (n <= 0) return {};
    std::vector<double> buf(static_cast<size_t>(n));
    if (H5Aread(attr.id, H5T_NATIVE_DOUBLE, buf.data()) < 0) return {};
    return buf;
}

static inline std::optional<double> attr_f64(hid_t obj, const char* name) {
    auto v = attr_f64_vec(obj, name);
    if (v.empty()) return std::nullopt;
    return v[0];
}

static std::optional<double> scalar_f64(hid_t file, const char* path) {
    if (!exists(file, path)) return std::nullopt;
    HidGuard ds(H5Dopen2(file, path, H5P_DEFAULT));
    if (ds.id < 0) return std::nullopt;
    HidGuard space(H5Dget_space(ds.id));
    hssize_t n = H5Sget_simple_extent_npoints(space.id);
    if (n <= 0) return std::nullopt;
    std::vector<double> v(static_cast<size_t>(n));
    if (H5Dread(ds.id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()) < 0) return std::nullopt;
    return v[0];
}

static std::vector<double> read_1d_scaled(hid_t file, const char* path) {
    if (!exists(file, path)) throw std::runtime_error(std::string("missing dataset: ") + path);
    HidGuard ds(H5Dopen2(file, path, H5P_DEFAULT));
    HidGuard space(H5Dget_space(ds.id));
    hssize_t n = H5Sget_simple_extent_npoints(space.id);
    std::vector<double> raw(static_cast<size_t>(n));
    if (H5Dread(ds.id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()) < 0) {
        throw std::runtime_error(std::string("failed reading dataset: ") + path);
    }
    double scale = attr_f64(ds.id, "scale_factor").value_or(1.0);
    double off = attr_f64(ds.id, "add_offset").value_or(0.0);
    auto fill = attr_f64(ds.id, "_FillValue");
    auto vr = attr_f64_vec(ds.id, "valid_range");
    bool has_vr = (vr.size() == 2);

    for (size_t i = 0; i < raw.size(); ++i) {
        double v = raw[i];
        bool bad = !std::isfinite(v) || (fill && v == *fill) || (has_vr && (v < vr[0] || v > vr[1]));
        raw[i] = bad ? std::numeric_limits<double>::quiet_NaN() : (v * scale + off);
    }
    return raw;
}

static GeosParams read_projection(hid_t file) {
    GeosParams d = GeosParams::mtg();
    if (!exists(file, "data/mtg_geos_projection")) return d;
    HidGuard ds(H5Dopen2(file, "data/mtg_geos_projection", H5P_DEFAULT));
    if (ds.id < 0) return d;
    double h = attr_f64(ds.id, "perspective_point_height").value_or(d.h);
    double a = attr_f64(ds.id, "semi_major_axis").value_or(d.a);
    double lon0 = attr_f64(ds.id, "longitude_of_projection_origin").value_or(d.lon0_deg);
    if (auto b = attr_f64(ds.id, "semi_minor_axis")) {
        return GeosParams{h, a, *b, lon0};
    }
    double rf = attr_f64(ds.id, "inverse_flattening").value_or(GeosParams::kMtgRf);
    return GeosParams::from_inv_flattening(h, a, rf, lon0);
}

static double earth_sun_au(hid_t file) {
    if (!exists(file, "state/celestial/earth_sun_distance")) return 1.0;
    HidGuard ds(H5Dopen2(file, "state/celestial/earth_sun_distance", H5P_DEFAULT));
    if (ds.id < 0) return 1.0;
    HidGuard space(H5Dget_space(ds.id));
    hssize_t n = H5Sget_simple_extent_npoints(space.id);
    if (n <= 0) return 1.0;
    std::vector<double> v(static_cast<size_t>(n));
    if (H5Dread(ds.id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()) < 0) return 1.0;
    double sum = 0.0;
    for (double x : v) sum += x;
    double au = (sum / static_cast<double>(v.size())) / kAuKm;
    return (std::isfinite(au) && au > 0.5) ? au : 1.0;
}

// ---- stored data type -------------------------------------------------------
enum class RawKind { U8, I8, U16, I16, U32, I32, F32, F64 };

static size_t raw_size(RawKind k) {
    switch (k) {
        case RawKind::U8: case RawKind::I8: return 1;
        case RawKind::U16: case RawKind::I16: return 2;
        case RawKind::U32: case RawKind::I32: case RawKind::F32: return 4;
        default: return 8;
    }
}
static hid_t native_type(RawKind k) {
    switch (k) {
        case RawKind::U8: return H5T_NATIVE_UINT8;
        case RawKind::I8: return H5T_NATIVE_INT8;
        case RawKind::U16: return H5T_NATIVE_UINT16;
        case RawKind::I16: return H5T_NATIVE_INT16;
        case RawKind::U32: return H5T_NATIVE_UINT32;
        case RawKind::I32: return H5T_NATIVE_INT32;
        case RawKind::F32: return H5T_NATIVE_FLOAT;
        default: return H5T_NATIVE_DOUBLE;
    }
}
static const char* kind_name(RawKind k) {
    switch (k) {
        case RawKind::U8: return "uint8"; case RawKind::I8: return "int8";
        case RawKind::U16: return "uint16"; case RawKind::I16: return "int16";
        case RawKind::U32: return "uint32"; case RawKind::I32: return "int32";
        case RawKind::F32: return "float32"; default: return "float64";
    }
}
static bool has_lut(RawKind k) {
    return k == RawKind::U8 || k == RawKind::I8 || k == RawKind::U16 || k == RawKind::I16;
}

// Returns false if the file type is not a plain int/float we can decode from raw bytes.
static bool classify_type(hid_t ftype, RawKind& kind, bool& swap) {
    H5T_class_t cls = H5Tget_class(ftype);
    size_t sz = H5Tget_size(ftype);
    H5T_order_t ord = H5Tget_order(ftype);
    H5T_order_t native_ord = H5Tget_order(H5T_NATIVE_INT);
    if (ord != H5T_ORDER_LE && ord != H5T_ORDER_BE && sz != 1) return false;
    swap = (sz > 1) && (ord != native_ord);
    if (cls == H5T_INTEGER) {
        bool sgn = (H5Tget_sign(ftype) == H5T_SGN_2);
        if (H5Tget_precision(ftype) != 8 * sz || H5Tget_offset(ftype) != 0) return false;
        switch (sz) {
            case 1: kind = sgn ? RawKind::I8 : RawKind::U8; return true;
            case 2: kind = sgn ? RawKind::I16 : RawKind::U16; return true;
            case 4: kind = sgn ? RawKind::I32 : RawKind::U32; return true;
            default: return false;
        }
    }
    if (cls == H5T_FLOAT) {
        if (sz == 4 && H5Tequal(ftype, H5T_IEEE_F32LE) + H5Tequal(ftype, H5T_IEEE_F32BE) > 0) { kind = RawKind::F32; return true; }
        if (sz == 8 && H5Tequal(ftype, H5T_IEEE_F64LE) + H5Tequal(ftype, H5T_IEEE_F64BE) > 0) { kind = RawKind::F64; return true; }
    }
    return false;
}

// ---- calibration ------------------------------------------------------------
struct Calib {
    double scale = 1.0, off = 0.0;
    bool has_fill = false; double fill = 0.0;
    bool has_vr = false; double vr0 = 0.0, vr1 = 0.0;
    bool refl = false;
    double cesi = 0.0, sed = 1.0;
    double vc = 0.0, a = 0.0, b = 0.0, c1 = 0.0, c2 = 0.0;

    // Identical arithmetic to the original per-pixel path (bit-exact outputs).
    inline float apply(double v) const {
        bool bad = !std::isfinite(v) || (has_fill && v == fill) || (has_vr && (v < vr0 || v > vr1));
        if (bad) return std::numeric_limits<float>::quiet_NaN();
        double r = v * scale + off;
        return refl ? static_cast<float>(rad_to_refl(r, cesi, sed))
                    : static_cast<float>(rad_to_bt(r, vc, a, b, c1, c2));
    }
    bool same(const Calib& o) const {
        auto eq = [](double x, double y) { return x == y || (std::isnan(x) && std::isnan(y)); };
        if (!(eq(scale, o.scale) && eq(off, o.off) && has_fill == o.has_fill && has_vr == o.has_vr && refl == o.refl)) return false;
        if (has_fill && !eq(fill, o.fill)) return false;
        if (has_vr && !(eq(vr0, o.vr0) && eq(vr1, o.vr1))) return false;
        if (refl) return eq(cesi, o.cesi) && eq(sed, o.sed);
        return eq(vc, o.vc) && eq(a, o.a) && eq(b, o.b) && eq(c1, o.c1) && eq(c2, o.c2);
    }
};

static std::vector<float> build_lut(RawKind k, const Calib& cal) {
    int lo = 0, n = 0;
    switch (k) {
        case RawKind::U8: lo = 0; n = 256; break;
        case RawKind::I8: lo = -128; n = 256; break;
        case RawKind::U16: lo = 0; n = 65536; break;
        case RawKind::I16: lo = -32768; n = 65536; break;
        default: return {};
    }
    std::vector<float> lut(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) lut[static_cast<size_t>(i)] = cal.apply(static_cast<double>(lo + i));
    return lut;
}

// ---- per (file, channel) dataset metadata -----------------------------------
struct DsMeta {
    size_t ch_idx = 0;
    HidGuard ds;
    HidGuard fspace;
    int64_t start_row = 0;
    size_t nrows = 0, ncols = 0;
    std::vector<double> x, y;
    Calib cal;
    RawKind kind = RawKind::F64;
    bool swap = false;
    bool chunked = false;
    hsize_t cdims[2] = {0, 0};
    std::vector<H5Z_filter_t> filters;  // in write order
    bool direct = false;                // raw-chunk path usable
    std::string why_not_direct;
    const std::vector<float>* lut = nullptr;
    size_t grid_row0 = 0;               // row offset inside the assembled channel grid
};

static bool filter_supported(H5Z_filter_t f) {
    return f == H5Z_FILTER_DEFLATE || f == H5Z_FILTER_SHUFFLE || f == H5Z_FILTER_FLETCHER32;
}

static void inspect_layout(hid_t ds, DsMeta& m) {
    HidGuard ftype(H5Dget_type(ds));
    bool typed = classify_type(ftype.id, m.kind, m.swap);
    if (!typed) { m.kind = RawKind::F64; m.swap = false; }   // let HDF5 convert to double

    HidGuard dcpl(H5Dget_create_plist(ds));
    m.chunked = (H5Pget_layout(dcpl.id) == H5D_CHUNKED);
    if (m.chunked) {
        if (H5Pget_chunk(dcpl.id, 2, m.cdims) != 2) m.chunked = false;
    }
    int nf = H5Pget_nfilters(dcpl.id);
    bool all_ok = true;
    for (int i = 0; i < nf; ++i) {
        unsigned flags = 0;
        size_t ncd = 0;
        char name[64] = {0};
        unsigned cfg = 0;
        H5Z_filter_t f = H5Pget_filter2(dcpl.id, static_cast<unsigned>(i), &flags, &ncd, nullptr, sizeof(name), name, &cfg);
        m.filters.push_back(f);
        if (!filter_supported(f)) {
            all_ok = false;
            m.why_not_direct = std::string("filter ") + std::to_string(f) + " (" + name + ")";
        }
    }
#ifdef FCIRGB_HAVE_DIRECT_CHUNK
    m.direct = m.chunked && typed && all_ok;
    if (!m.chunked) m.why_not_direct = "not chunked";
    else if (!typed) m.why_not_direct = "unsupported dtype";
#else
    m.direct = false;
    m.why_not_direct = "HDF5 < 1.10.3 (no H5Dread_chunk)";
#endif
}

static std::optional<DsMeta> read_meta(hid_t file, const char* ch, size_t ch_idx, double sed_au) {
    std::string base = std::string("data/") + ch + "/measured";
    std::string rad_path = base + "/effective_radiance";
    if (!exists(file, rad_path.c_str())) return std::nullopt;

    DsMeta m;
    m.ch_idx = ch_idx;
    m.ds = HidGuard(H5Dopen2(file, rad_path.c_str(), H5P_DEFAULT));
    if (m.ds.id < 0) throw std::runtime_error("cannot open " + rad_path);
    m.fspace = HidGuard(H5Dget_space(m.ds.id));
    if (H5Sget_simple_extent_ndims(m.fspace.id) != 2) throw std::runtime_error(rad_path + ": expected 2-D dataset");
    hsize_t dims[2] = {0, 0};
    H5Sget_simple_extent_dims(m.fspace.id, dims, nullptr);
    m.nrows = static_cast<size_t>(dims[0]);
    m.ncols = static_cast<size_t>(dims[1]);

    Calib& c = m.cal;
    c.scale = attr_f64(m.ds.id, "scale_factor").value_or(1.0);
    c.off = attr_f64(m.ds.id, "add_offset").value_or(0.0);
    if (auto f = attr_f64(m.ds.id, "_FillValue")) { c.has_fill = true; c.fill = *f; }
    auto vr = attr_f64_vec(m.ds.id, "valid_range");
    if (vr.size() == 2) { c.has_vr = true; c.vr0 = vr[0]; c.vr1 = vr[1]; }

    m.x = read_1d_scaled(file, (base + "/x").c_str());
    m.y = read_1d_scaled(file, (base + "/y").c_str());
    if (m.x.size() != m.ncols || m.y.size() != m.nrows) {
        throw std::runtime_error(base + ": x/y coordinate lengths mismatch");
    }
    std::string sr_path = base + "/start_position_row";
    auto sr_opt = scalar_f64(file, sr_path.c_str());
    if (!sr_opt) throw std::runtime_error(sr_path + " missing");
    m.start_row = static_cast<int64_t>(*sr_opt);

    c.refl = is_reflective_channel(ch);
    if (c.refl) {
        std::string cesi_path = base + "/channel_effective_solar_irradiance";
        auto cesi_opt = scalar_f64(file, cesi_path.c_str());
        if (!cesi_opt) throw std::runtime_error(cesi_path + " missing");
        c.cesi = *cesi_opt;
        c.sed = sed_au;
    } else {
        auto req_scalar = [&](const char* suffix) -> double {
            std::string p = base + "/" + suffix;
            auto val = scalar_f64(file, p.c_str());
            if (!val) throw std::runtime_error("missing " + p);
            return *val;
        };
        c.vc = req_scalar("radiance_to_bt_conversion_coefficient_wavenumber");
        c.a = req_scalar("radiance_to_bt_conversion_coefficient_a");
        c.b = req_scalar("radiance_to_bt_conversion_coefficient_b");
        c.c1 = req_scalar("radiance_to_bt_conversion_constant_c1");
        c.c2 = req_scalar("radiance_to_bt_conversion_constant_c2");
    }
    inspect_layout(m.ds.id, m);
    return m;
}

// ---- raw-chunk decoding helpers --------------------------------------------
static inline uint16_t bswap_u(uint16_t v) { return __builtin_bswap16(v); }
static inline uint32_t bswap_u(uint32_t v) { return __builtin_bswap32(v); }
static inline uint64_t bswap_u(uint64_t v) { return __builtin_bswap64(v); }

template <class T, class U>
static inline T load_raw(const uint8_t* p, bool swap) {
    U u;
    std::memcpy(&u, p, sizeof(U));
    if (swap) u = bswap_u(u);
    T v;
    std::memcpy(&v, &u, sizeof(T));
    return v;
}

// Convert `n` stored values at `src` to calibrated floats at `dst`.
static void convert_span(RawKind k, const uint8_t* src, size_t n, bool swap,
                         const std::vector<float>* lut, const Calib& cal, float* dst) {
    switch (k) {
        case RawKind::U8: { const float* L = lut->data(); for (size_t i = 0; i < n; ++i) dst[i] = L[src[i]]; break; }
        case RawKind::I8: { const float* L = lut->data() + 128; for (size_t i = 0; i < n; ++i) dst[i] = L[static_cast<int8_t>(src[i])]; break; }
        case RawKind::U16: {
            const float* L = lut->data();
            if (!swap) {
                for (size_t i = 0; i < n; ++i) { uint16_t v; std::memcpy(&v, src + 2 * i, 2); dst[i] = L[v]; }
            } else {
                for (size_t i = 0; i < n; ++i) { uint16_t v; std::memcpy(&v, src + 2 * i, 2); dst[i] = L[bswap_u(v)]; }
            }
            break;
        }
        case RawKind::I16: {
            const float* L = lut->data() + 32768;
            for (size_t i = 0; i < n; ++i) dst[i] = L[load_raw<int16_t, uint16_t>(src + 2 * i, swap)];
            break;
        }
        case RawKind::U32: for (size_t i = 0; i < n; ++i) dst[i] = cal.apply(static_cast<double>(load_raw<uint32_t, uint32_t>(src + 4 * i, swap))); break;
        case RawKind::I32: for (size_t i = 0; i < n; ++i) dst[i] = cal.apply(static_cast<double>(load_raw<int32_t, uint32_t>(src + 4 * i, swap))); break;
        case RawKind::F32: for (size_t i = 0; i < n; ++i) dst[i] = cal.apply(static_cast<double>(load_raw<float, uint32_t>(src + 4 * i, swap))); break;
        case RawKind::F64: for (size_t i = 0; i < n; ++i) dst[i] = cal.apply(load_raw<double, uint64_t>(src + 8 * i, swap)); break;
    }
}

static void unshuffle(const uint8_t* src, size_t n, size_t esz, uint8_t* dst) {
    if (esz <= 1) { std::memcpy(dst, src, n); return; }
    size_t nel = n / esz;
    if (esz == 2) {
        const uint8_t* s0 = src;
        const uint8_t* s1 = src + nel;
        for (size_t i = 0; i < nel; ++i) { dst[2 * i] = s0[i]; dst[2 * i + 1] = s1[i]; }
    } else {
        for (size_t b = 0; b < esz; ++b) {
            const uint8_t* s = src + b * nel;
            for (size_t i = 0; i < nel; ++i) dst[i * esz + b] = s[i];
        }
    }
    // Trailing bytes that do not form a whole element are left unshuffled (as H5Z does).
    std::memcpy(dst + nel * esz, src + nel * esz, n - nel * esz);
}

struct Inflater {
#ifdef FCIRGB_USE_LIBDEFLATE
    libdeflate_decompressor* d = libdeflate_alloc_decompressor();
    ~Inflater() { libdeflate_free_decompressor(d); }
    size_t run(const uint8_t* in, size_t n, uint8_t* out, size_t cap) {
        size_t got = 0;
        auto rc = libdeflate_zlib_decompress(d, in, n, out, cap, &got);
        if (rc != LIBDEFLATE_SUCCESS) throw std::runtime_error("deflate: corrupt or oversized chunk");
        return got;
    }
#else
    size_t run(const uint8_t* in, size_t n, uint8_t* out, size_t cap) {
        uLongf got = static_cast<uLongf>(cap);
        int rc = uncompress(out, &got, in, static_cast<uLong>(n));
        if (rc != Z_OK) throw std::runtime_error("deflate: zlib error " + std::to_string(rc));
        return static_cast<size_t>(got);
    }
#endif
};

#ifdef FCIRGB_HAVE_DIRECT_CHUNK
static herr_t read_raw_chunk(hid_t ds, const hsize_t* off, uint32_t* mask, void* buf, size_t buf_size) {
#if H5_VERSION_GE(2, 0, 0)
    size_t sz = buf_size;
    return H5Dread_chunk2(ds, H5P_DEFAULT, off, mask, buf, &sz);
#else
    (void)buf_size;
    return H5Dread_chunk(ds, H5P_DEFAULT, off, mask, buf);
#endif
}
#endif

struct Task {
    size_t meta;
    size_t r0, c0, nr, nc;   // region of the dataset (chunk-aligned, clipped to extent)
    bool skip;               // outside the needed scan window -> fill NaN
};

struct LoadStats {
    double meta_s = 0.0, data_s = 0.0;
    size_t tasks = 0, skipped = 0, direct = 0, fallback = 0;
    uint64_t raw_bytes = 0;
};

static std::pair<GeosParams, std::unordered_map<std::string, Grid>> load_slot(
    const std::vector<fs::path>& files,
    const std::vector<const char*>& channels,
    bool flip_x,
    const OutGrid* cull_to,
    LoadStats* stats_out) {
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    LoadStats st;
    silence_h5_errors();

    HidGuard fapl(H5Pcreate(H5P_FILE_ACCESS));
    // Only used by the H5Dread fallback; reads are chunk-aligned so a modest cache suffices.
    H5Pset_cache(fapl.id, 0, 12421, 64 * 1024 * 1024, 1.0);

    // ---------- phase 1: serial metadata pass ----------
    std::vector<HidGuard> open_files;
    open_files.reserve(files.size());
    std::vector<DsMeta> metas;
    GeosParams params = GeosParams::mtg();
    bool have_proj = false;
    for (const auto& f : files) {
        HidGuard file(H5Fopen(f.c_str(), H5F_ACC_RDONLY, fapl.id));
        if (file.id < 0) throw std::runtime_error("failed opening HDF5/NetCDF file: " + f.string());
        try {
            if (!have_proj && exists(file.id, "data/mtg_geos_projection")) {
                params = read_projection(file.id);
                have_proj = true;
            }
            double sed_au = earth_sun_au(file.id);
            for (size_t k = 0; k < channels.size(); ++k) {
                if (auto m = read_meta(file.id, channels[k], k, sed_au)) metas.push_back(std::move(*m));
            }
        } catch (const std::exception& e) {
            throw std::runtime_error(f.string() + ": " + e.what());
        }
        open_files.push_back(std::move(file));
    }

    // Lookup tables, de-duplicated across files (IR coefficients are normally identical).
    std::vector<std::pair<size_t, std::vector<float>>> luts;  // (representative meta, lut)
    std::vector<size_t> lut_of(metas.size(), SIZE_MAX);
    for (size_t i = 0; i < metas.size(); ++i) {
        if (!has_lut(metas[i].kind)) continue;
        for (size_t u = 0; u < luts.size(); ++u) {
            const auto& r = metas[luts[u].first];
            if (r.kind == metas[i].kind && r.cal.same(metas[i].cal)) { lut_of[i] = u; break; }
        }
        if (lut_of[i] == SIZE_MAX) { lut_of[i] = luts.size(); luts.emplace_back(i, std::vector<float>{}); }
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t u = 0; u < static_cast<int64_t>(luts.size()); ++u) {
        auto& L = luts[static_cast<size_t>(u)];
        L.second = build_lut(metas[L.first].kind, metas[L.first].cal);
    }
    for (size_t i = 0; i < metas.size(); ++i) {
        if (lut_of[i] != SIZE_MAX) metas[i].lut = &luts[lut_of[i]].second;
    }

    // Assemble channel grids (geometry from the southern-most / first chunk file).
    std::vector<Grid> grids(channels.size());
    std::vector<std::vector<size_t>> by_ch(channels.size());
    for (size_t i = 0; i < metas.size(); ++i) by_ch[metas[i].ch_idx].push_back(i);
    for (size_t k = 0; k < channels.size(); ++k) {
        const char* ch = channels[k];
        auto& idx = by_ch[k];
        if (idx.empty()) throw std::runtime_error(std::string("channel not found in slot: ") + ch);
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return metas[a].start_row < metas[b].start_row; });
        const DsMeta& m0 = metas[idx[0]];
        size_t ncols = m0.ncols;
        if (ncols < 2 || m0.nrows < 2) throw std::runtime_error(std::string(ch) + ": chunk too small");
        double dx = (m0.x[ncols - 1] - m0.x[0]) / static_cast<double>(ncols - 1);
        double dy = (m0.y[m0.nrows - 1] - m0.y[0]) / static_cast<double>(m0.nrows - 1);
        double x0 = m0.x[0], y0 = m0.y[0];
        if (flip_x) { x0 = -x0; dx = -dx; }
        int64_t min_start = m0.start_row;
        size_t total = 0;
        for (size_t i : idx) {
            auto& m = metas[i];
            if (m.ncols != ncols) throw std::runtime_error(std::string(ch) + ": mismatched chunk widths");
            m.grid_row0 = static_cast<size_t>(m.start_row - min_start);
            total = std::max(total, m.grid_row0 + m.nrows);
            double expect_y = y0 + static_cast<double>(m.grid_row0) * dy;
            if (std::abs(m.y[0] - expect_y) > 0.05 * std::abs(dy)) {
                std::cerr << "warning: " << ch << ": chunk at row " << m.start_row << " offset from expected y\n";
            }
        }
        Grid& g = grids[k];
        g.ncols = ncols; g.nrows = total; g.x0 = x0; g.dx = dx; g.y0 = y0; g.dy = dy;
        g.data.resize(total * ncols);  // uninitialised; every row is written below
        std::vector<char> covered(total, 0);
        for (size_t i : idx) std::fill_n(covered.begin() + static_cast<ptrdiff_t>(metas[i].grid_row0), metas[i].nrows, 1);
        for (size_t r = 0; r < total; ++r) {
            if (!covered[r]) std::fill_n(g.data.begin() + static_cast<ptrdiff_t>(r * ncols), ncols, std::numeric_limits<float>::quiet_NaN());
        }
    }

    // Work items: one per HDF5 chunk (or per row block for contiguous datasets).
    ScanWindow win;
    if (cull_to) win = compute_scan_window(params, *cull_to, flip_x);
    std::vector<Task> tasks;
    for (size_t i = 0; i < metas.size(); ++i) {
        const auto& m = metas[i];
        size_t tr = m.chunked ? static_cast<size_t>(m.cdims[0])
                              : std::max<size_t>(1, (4u << 20) / std::max<size_t>(1, m.ncols));
        size_t tc = m.chunked ? static_cast<size_t>(m.cdims[1]) : m.ncols;
        const Grid& g = grids[m.ch_idx];
        double pad = win.margin + 3.0 * std::max(std::abs(g.dx), std::abs(g.dy));
        for (size_t r0 = 0; r0 < m.nrows; r0 += tr) {
            for (size_t c0 = 0; c0 < m.ncols; c0 += tc) {
                Task t{i, r0, c0, std::min(tr, m.nrows - r0), std::min(tc, m.ncols - c0), false};
                if (cull_to) {
                    if (!win.any) {
                        t.skip = true;
                    } else {
                        double ya = m.y[r0], yb = m.y[r0 + t.nr - 1];
                        double xa = m.x[c0], xb = m.x[c0 + t.nc - 1];
                        if (std::isfinite(ya) && std::isfinite(yb) &&
                            (std::max(ya, yb) < win.ymin - pad || std::min(ya, yb) > win.ymax + pad)) t.skip = true;
                        if (std::isfinite(xa) && std::isfinite(xb) &&
                            (std::max(xa, xb) < win.xmin - pad || std::min(xa, xb) > win.xmax + pad)) t.skip = true;
                    }
                }
                tasks.push_back(t);
            }
        }
    }
    // Biggest first gives better load balance with dynamic scheduling.
    std::stable_sort(tasks.begin(), tasks.end(), [](const Task& a, const Task& b) {
        return a.nr * a.nc > b.nr * b.nc;
    });

    auto t1 = clock::now();
    st.meta_s = std::chrono::duration<double>(t1 - t0).count();

    // ---------- phase 2: parallel fetch + decode ----------
    std::mutex err_mu;
    std::string first_err;
    std::atomic<bool> failed{false};
    std::atomic<size_t> n_skip{0}, n_direct{0}, n_fallback{0};
    std::atomic<uint64_t> n_bytes{0};

    #pragma omp parallel
    {
        std::vector<uint8_t> bufA, bufB;
        Inflater inflater;

        #pragma omp for schedule(dynamic, 1)
        for (int64_t ti = 0; ti < static_cast<int64_t>(tasks.size()); ++ti) {
            if (failed.load(std::memory_order_relaxed)) continue;
            const Task& t = tasks[static_cast<size_t>(ti)];
            DsMeta& m = metas[t.meta];
            Grid& g = grids[m.ch_idx];
            float* out0 = g.data.data() + (m.grid_row0 + t.r0) * g.ncols + t.c0;
            const float nanf = std::numeric_limits<float>::quiet_NaN();
            try {
                if (t.skip) {
                    for (size_t r = 0; r < t.nr; ++r) std::fill_n(out0 + r * g.ncols, t.nc, nanf);
                    n_skip.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                const size_t esz = raw_size(m.kind);
#ifdef FCIRGB_HAVE_DIRECT_CHUNK
                if (m.direct) {
                    const size_t full = static_cast<size_t>(m.cdims[0] * m.cdims[1]) * esz;
                    hsize_t off[2] = {static_cast<hsize_t>(t.r0), static_cast<hsize_t>(t.c0)};
                    hsize_t nbytes = 0;
                    uint32_t mask = 0;
                    bool missing = false;
                    {
                        std::lock_guard<std::mutex> lk(g_h5);
                        silence_h5_errors();
                        if (H5Dget_chunk_storage_size(m.ds.id, off, &nbytes) < 0 || nbytes == 0) {
                            missing = true;
                        } else {
                            if (bufA.size() < nbytes) bufA.resize(static_cast<size_t>(nbytes));
                            if (read_raw_chunk(m.ds.id, off, &mask, bufA.data(), bufA.size()) < 0) {
                                throw std::runtime_error("H5Dread_chunk failed");
                            }
                        }
                    }
                    if (missing) {  // never written -> fill value
                        for (size_t r = 0; r < t.nr; ++r) std::fill_n(out0 + r * g.ncols, t.nc, nanf);
                        n_direct.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    n_bytes.fetch_add(nbytes, std::memory_order_relaxed);

                    // Undo the filter pipeline (reverse of write order).
                    std::vector<uint8_t>* cur = &bufA;
                    std::vector<uint8_t>* oth = &bufB;
                    size_t n = static_cast<size_t>(nbytes);
                    for (int fi = static_cast<int>(m.filters.size()) - 1; fi >= 0; --fi) {
                        if (mask & (1u << fi)) continue;  // filter was skipped for this chunk
                        H5Z_filter_t f = m.filters[static_cast<size_t>(fi)];
                        if (f == H5Z_FILTER_FLETCHER32) {
                            if (n < 4) throw std::runtime_error("fletcher32: short chunk");
                            n -= 4;
                        } else if (f == H5Z_FILTER_DEFLATE) {
                            if (oth->size() < full) oth->resize(full);
                            n = inflater.run(cur->data(), n, oth->data(), full);
                            std::swap(cur, oth);
                        } else if (f == H5Z_FILTER_SHUFFLE) {
                            if (oth->size() < n) oth->resize(n);
                            unshuffle(cur->data(), n, esz, oth->data());
                            std::swap(cur, oth);
                        }
                    }
                    if (n < full) throw std::runtime_error("decoded chunk is smaller than expected");
                    const size_t src_stride = static_cast<size_t>(m.cdims[1]) * esz;
                    for (size_t r = 0; r < t.nr; ++r) {
                        convert_span(m.kind, cur->data() + r * src_stride, t.nc, m.swap, m.lut, m.cal, out0 + r * g.ncols);
                    }
                    n_direct.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
#endif
                // Fallback: let HDF5 decode this chunk-aligned block into the native stored type.
                const size_t need = t.nr * t.nc * esz;
                if (bufA.size() < need) bufA.resize(need);
                {
                    std::lock_guard<std::mutex> lk(g_h5);
                    silence_h5_errors();
                    hsize_t start[2] = {static_cast<hsize_t>(t.r0), static_cast<hsize_t>(t.c0)};
                    hsize_t count[2] = {static_cast<hsize_t>(t.nr), static_cast<hsize_t>(t.nc)};
                    H5Sselect_hyperslab(m.fspace.id, H5S_SELECT_SET, start, nullptr, count, nullptr);
                    HidGuard mspace(H5Screate_simple(2, count, nullptr));
                    if (H5Dread(m.ds.id, native_type(m.kind), mspace.id, m.fspace.id, H5P_DEFAULT, bufA.data()) < 0) {
                        throw std::runtime_error("H5Dread failed");
                    }
                }
                for (size_t r = 0; r < t.nr; ++r) {
                    convert_span(m.kind, bufA.data() + r * t.nc * esz, t.nc, false, m.lut, m.cal, out0 + r * g.ncols);
                }
                n_fallback.fetch_add(1, std::memory_order_relaxed);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.empty()) first_err = std::string(channels[m.ch_idx]) + ": " + e.what();
                failed.store(true);
            }
        }
    }
    if (failed) throw std::runtime_error(first_err);

    // Close datasets before files.
    metas.clear();
    open_files.clear();

    st.data_s = std::chrono::duration<double>(clock::now() - t1).count();
    st.tasks = tasks.size();
    st.skipped = n_skip.load();
    st.direct = n_direct.load();
    st.fallback = n_fallback.load();
    st.raw_bytes = n_bytes.load();
    if (stats_out) *stats_out = st;

    std::unordered_map<std::string, Grid> out;
    out.reserve(channels.size());
    for (size_t k = 0; k < channels.size(); ++k) out.emplace(channels[k], std::move(grids[k]));
    return {params, std::move(out)};
}

static std::string describe_file(const fs::path& p) {
    silence_h5_errors();
    HidGuard file(H5Fopen(p.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
    if (file.id < 0) throw std::runtime_error("failed opening file: " + p.string());
    GeosParams pr = read_projection(file.id);
    std::ostringstream oss;
    oss << "projection: h=" << pr.h << " a=" << pr.a << " b=" << std::fixed << std::setprecision(4)
        << pr.b << " lon0=" << pr.lon0_deg << "\n";
    bool any = false;
    for (const char* ch : kAllChannels) {
        std::string ds_path = std::string("data/") + ch + "/measured/effective_radiance";
        if (exists(file.id, ds_path.c_str())) {
            any = true;
            HidGuard ds(H5Dopen2(file.id, ds_path.c_str(), H5P_DEFAULT));
            HidGuard sp(H5Dget_space(ds.id));
            hsize_t dims[2] = {0, 0};
            H5Sget_simple_extent_dims(sp.id, dims, nullptr);
            auto sr = scalar_f64(file.id, (std::string("data/") + ch + "/measured/start_position_row").c_str());
            oss << "  " << std::left << std::setw(7) << ch << " shape=[" << dims[0] << ", " << dims[1] << "]";
            if (sr) oss << " start_position_row=" << static_cast<int64_t>(*sr);
            DsMeta m;
            inspect_layout(ds.id, m);
            oss << " dtype=" << kind_name(m.kind);
            if (m.chunked) oss << " chunks=[" << m.cdims[0] << ", " << m.cdims[1] << "]";
            else oss << " contiguous";
            oss << " filters=[";
            for (size_t i = 0; i < m.filters.size(); ++i) {
                H5Z_filter_t f = m.filters[i];
                oss << (i ? "," : "")
                    << (f == H5Z_FILTER_DEFLATE ? "deflate" : f == H5Z_FILTER_SHUFFLE ? "shuffle"
                        : f == H5Z_FILTER_FLETCHER32 ? "fletcher32" : std::to_string(f));
            }
            oss << "] path=" << (m.direct ? "direct" : ("fallback (" + m.why_not_direct + ")"));
            oss << "\n";
        }
    }
    if (!any) {
        oss << "  (no /data/<channel>/measured/effective_radiance found)\n";
    }
    return oss.str();
}

} // namespace h5u

// ---------------------------------------------------------------------------
// Parallel renderer
// ---------------------------------------------------------------------------
static std::vector<uint8_t> render_rgba(
    const GeosParams& p,
    const OutGrid& out,
    const Recipe& recipe,
    const std::unordered_map<std::string, Grid>& chans,
    ResampleMode mode) {
    struct ResolvedComp {
        ExprKind kind;
        const Grid* g1 = nullptr;
        const Grid* g2 = nullptr;
        const Grid* g_vis05 = nullptr;
        const Grid* g_vis08 = nullptr;
        FuncId func = FuncId::None;
        float min_v = 0.0f;
        float max_v = 1.0f;
        float inv_gamma = 1.0f;
    };

    auto req_grid = [&](const char* name) -> const Grid& {
        auto it = chans.find(name);
        if (it == chans.end()) throw std::runtime_error(std::string("channel not loaded: ") + name);
        return it->second;
    };

    std::array<ResolvedComp, 3> comps;
    for (size_t k = 0; k < 3; ++k) {
        const auto& c = recipe.comps[k];
        ResolvedComp rc;
        rc.kind = c.kind;
        rc.func = c.func;
        rc.min_v = c.min_v;
        rc.max_v = c.max_v;
        rc.inv_gamma = 1.0f / c.gamma;
        if (c.ch1) rc.g1 = &req_grid(c.ch1);
        if (c.ch2) rc.g2 = &req_grid(c.ch2);
        if (c.func == FuncId::TcGreen) {
            rc.g_vis05 = &req_grid("vis_05");
            rc.g_vis08 = &req_grid("vis_08");
        }
        comps[k] = rc;
    }

    size_t w = out.width;
    size_t h = out.height;
    std::vector<GeosParams::ColTrig> cols(w);
    for (size_t i = 0; i < w; ++i) {
        cols[i] = p.col_trig(out.lon_of_col(i));
    }

    std::vector<uint8_t> buf(w * h * 4, 0);

    #pragma omp parallel for schedule(dynamic, 4)
    for (int64_t j = 0; j < static_cast<int64_t>(h); ++j) {
        auto rt = p.row_trig(out.lat_of_row(static_cast<size_t>(j)));
        uint8_t* row = buf.data() + static_cast<size_t>(j) * w * 4;
        for (size_t i = 0; i < w; ++i) {
            auto xy = p.scan_from(rt, cols[i]);
            if (!xy) continue;
            double sx = xy->first;
            double sy = xy->second;

            uint8_t rgb[3] = {0, 0, 0};
            bool ok = true;
            for (size_t k = 0; k < 3; ++k) {
                const auto& rc = comps[k];
                float v = std::numeric_limits<float>::quiet_NaN();
                if (rc.kind == ExprKind::Ch) {
                    v = rc.g1->sample(mode, sx, sy);
                } else if (rc.kind == ExprKind::Diff) {
                    v = rc.g1->sample(mode, sx, sy) - rc.g2->sample(mode, sx, sy);
                } else {
                    if (rc.func == FuncId::TcGreen) {
                        float a = rc.g_vis05->sample(mode, sx, sy);
                        float b = rc.g_vis08->sample(mode, sx, sy);
                        v = (std::isfinite(a) && std::isfinite(b))
                                ? eval_func(rc.func, a, b)
                                : std::numeric_limits<float>::quiet_NaN();
                    } else {
                        float a = rc.g1->sample(mode, sx, sy);
                        v = std::isfinite(a) ? eval_func(rc.func, a, 0.0f)
                                             : std::numeric_limits<float>::quiet_NaN();
                    }
                }
                if (!std::isfinite(v)) {
                    ok = false;
                    break;
                }
                rgb[k] = stretch_u8(v, rc.min_v, rc.max_v, rc.inv_gamma);
            }
            if (ok) {
                row[4 * i + 0] = rgb[0];
                row[4 * i + 1] = rgb[1];
                row[4 * i + 2] = rgb[2];
                row[4 * i + 3] = 255;
            }
        }
    }
    return buf;
}

// ---------------------------------------------------------------------------
// Output naming & fast PNG writer with fcirgb:* tEXt chunks
// ---------------------------------------------------------------------------
enum class CompressMode { Fast, Default, Best };

static std::string format_timestamp(const std::optional<std::string>& start, const std::string& fallback) {
    if (start && start->size() == 14) {
        return start->substr(0, 8) + "T" + start->substr(8);
    }
    return fallback;
}

static std::string format_name(
    const std::string& tpl,
    size_t seq,
    size_t seq_width,
    const std::string& composite,
    const std::string& ts,
    const std::array<double, 4>& b) {
    std::ostringstream seq_ss;
    seq_ss << std::setw(static_cast<int>(seq_width)) << std::setfill('0') << seq;

    auto fmt_d = [](double v) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4) << v;
        return ss.str();
    };

    auto replace_all = [](std::string s, const std::string& from, const std::string& to) {
        size_t p = 0;
        while ((p = s.find(from, p)) != std::string::npos) {
            s.replace(p, from.size(), to);
            p += to.size();
        }
        return s;
    };

    std::string out = tpl;
    out = replace_all(out, "{seq}", seq_ss.str());
    out = replace_all(out, "{composite}", composite);
    out = replace_all(out, "{timestamp}", ts);
    out = replace_all(out, "{west}", fmt_d(b[0]));
    out = replace_all(out, "{south}", fmt_d(b[1]));
    out = replace_all(out, "{east}", fmt_d(b[2]));
    out = replace_all(out, "{north}", fmt_d(b[3]));
    return out;
}

static void write_png_rgba(
    const fs::path& path,
    const std::vector<uint8_t>& rgba,
    uint32_t width,
    uint32_t height,
    const std::string& composite,
    const std::string& slot_ts,
    const std::array<double, 4>& b,
    CompressMode comp) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("failed creating output PNG: " + path.string());

    // 1 MB write buffer reduces syscalls on large full-disk PNGs
    std::vector<char> io_buf(1024 * 1024);
    std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png_ptr) {
        std::fclose(fp);
        throw std::runtime_error("png_create_write_struct failed");
    }
    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr) {
        png_destroy_write_struct(&png_ptr, nullptr);
        std::fclose(fp);
        throw std::runtime_error("png_create_info_struct failed");
    }
    if (setjmp(png_jmpbuf(png_ptr))) {
        png_destroy_write_struct(&png_ptr, &info_ptr);
        std::fclose(fp);
        throw std::runtime_error("error writing PNG: " + path.string());
    }

    png_init_io(png_ptr, fp);
    if (comp == CompressMode::Fast) {
        png_set_compression_level(png_ptr, 1);
        png_set_compression_strategy(png_ptr, Z_RLE);
        png_set_filter(png_ptr, PNG_FILTER_TYPE_BASE, PNG_FILTER_NONE);
    } else if (comp == CompressMode::Best) {
        png_set_compression_level(png_ptr, 9);
    } else {
        png_set_compression_level(png_ptr, 6);
    }

    png_set_IHDR(
        png_ptr, info_ptr, width, height, 8, PNG_COLOR_TYPE_RGBA,
        PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);

    std::ostringstream bounds_ss;
    bounds_ss << std::fixed << std::setprecision(6) << b[0] << "," << b[1] << "," << b[2] << "," << b[3];
    std::string bounds_str = bounds_ss.str();

    struct TextEntry { std::string key; std::string val; };
    std::vector<TextEntry> texts = {
        {"fcirgb:bounds", bounds_str},
        {"fcirgb:crs", "EPSG:3857"},
        {"fcirgb:version", kVersion},
        {"fcirgb:composite", composite},
        {"fcirgb:slot", slot_ts},
    };
    std::vector<png_text> png_texts(texts.size());
    for (size_t i = 0; i < texts.size(); ++i) {
        png_texts[i].compression = PNG_TEXT_COMPRESSION_NONE;
        png_texts[i].key = const_cast<char*>(texts[i].key.c_str());
        png_texts[i].text = const_cast<char*>(texts[i].val.c_str());
        png_texts[i].text_length = texts[i].val.size();
#ifdef PNG_ITXT_SUPPORTED
        png_texts[i].itxt_length = 0;
        png_texts[i].lang = nullptr;
        png_texts[i].lang_key = nullptr;
#endif
    }
    png_set_text(png_ptr, info_ptr, png_texts.data(), static_cast<int>(png_texts.size()));
    png_write_info(png_ptr, info_ptr);

    std::vector<png_bytep> rows(height);
    for (uint32_t y = 0; y < height; ++y) {
        rows[y] = const_cast<png_bytep>(rgba.data() + static_cast<size_t>(y) * width * 4);
    }
    png_write_image(png_ptr, rows.data());
    png_write_end(png_ptr, info_ptr);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    std::fclose(fp);
}

// ---------------------------------------------------------------------------
// CLI parsing & commands
// ---------------------------------------------------------------------------
static std::array<double, 4> parse_bbox(const std::string& s) {
    std::array<double, 4> out{};
    size_t start = 0;
    for (int i = 0; i < 4; ++i) {
        size_t comma = s.find(',', start);
        if ((i < 3 && comma == std::string::npos) || (i == 3 && comma != std::string::npos)) {
            throw std::runtime_error("--bbox requires 4 comma-separated numbers: west,south,east,north");
        }
        std::string tok = (comma == std::string::npos) ? s.substr(start) : s.substr(start, comma - start);
        char* endp = nullptr;
        double v = std::strtod(tok.c_str(), &endp);
        if (endp == tok.c_str() || !std::isfinite(v)) {
            throw std::runtime_error("bad number in --bbox: " + tok);
        }
        out[i] = v;
        start = (comma == std::string::npos) ? s.size() : comma + 1;
    }
    return out;
}

static void print_help() {
    std::cout <<
        "fcirgb (" << kVersion << ") — MTG FCI L1C -> georeferenced Web-Mercator RGB PNGs\n\n"
        "Usage:\n"
        "  fcirgb render <COMPOSITE[,COMPOSITE...]> <INPUTS>... [options]\n"
        "  fcirgb recipes\n"
        "  fcirgb info <FILE.nc>\n"
        "  fcirgb project --lon L --lat B [--lon0 LON0]\n"
        "  fcirgb project --x X --y Y [--lon0 LON0]\n\n"
        "Render options:\n"
        "  -o, --out-dir DIR            output directory (default: fcirgb_out)\n"
        "  --bbox=W,S,E,N               degrees (default: -75,-65,75,65)\n"
        "  --res KM                     pixel size in km at equator (default: 4.0)\n"
        "  --resample nearest|bilinear   (default: nearest)\n"
        "  --name-template T            default: {seq}_{composite}_{timestamp}_{west}_{south}_{east}_{north}.png\n"
        "  --max-pixels N               pixel guard (default: 150000000)\n"
        "  --compress fast|default|best (default: fast)\n"
        "  --seq-start N                first sequence number (default: 1)\n"
        "  --seq-width N                zero-padding width (default: 3)\n"
        "  --no-flip-x                  do not mirror scan angle x\n"
        "  --no-crop                    read the full disk even if --bbox covers less\n"
        "  --overwrite                  overwrite existing PNGs\n";
}

static int run_render(int argc, char** argv, int idx) {
    if (idx >= argc) throw std::runtime_error("render requires <COMPOSITE>");
    std::string comp_arg = argv[idx++];

    fs::path out_dir = "fcirgb_out";
    std::string bbox_str = "-75,-65,75,65";
    double res_km = 4.0;
    ResampleMode resample = ResampleMode::Nearest;
    std::string name_tpl = "{seq}_{composite}_{timestamp}_{west}_{south}_{east}_{north}.png";
    size_t max_pixels = 150000000ULL;
    CompressMode comp_mode = CompressMode::Fast;
    size_t seq_start = 1;
    size_t seq_width = 3;
    bool flip_x = true;
    bool overwrite = false;
    bool crop = true;
    std::vector<fs::path> inputs;

    auto take_val = [&](const std::string& arg, int& i) -> std::string {
        auto eq = arg.find('=');
        if (eq != std::string::npos) return arg.substr(eq + 1);
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
        return argv[++i];
    };

    for (int i = idx; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-o" || arg == "--out-dir") {
            out_dir = take_val(arg, i);
        } else if (starts_with(arg, "--out-dir=")) {
            out_dir = take_val(arg, i);
        } else if (arg == "--bbox" || starts_with(arg, "--bbox=")) {
            bbox_str = take_val(arg, i);
        } else if (arg == "--res" || starts_with(arg, "--res=")) {
            res_km = std::stod(take_val(arg, i));
        } else if (arg == "--resample" || starts_with(arg, "--resample=")) {
            std::string v = to_lower_dashes(take_val(arg, i));
            if (v == "nearest") resample = ResampleMode::Nearest;
            else if (v == "bilinear") resample = ResampleMode::Bilinear;
            else throw std::runtime_error("bad --resample value: " + v);
        } else if (arg == "--name-template" || starts_with(arg, "--name-template=")) {
            name_tpl = take_val(arg, i);
        } else if (arg == "--max-pixels" || starts_with(arg, "--max-pixels=")) {
            max_pixels = static_cast<size_t>(std::stoull(take_val(arg, i)));
        } else if (arg == "--compress" || starts_with(arg, "--compress=")) {
            std::string v = to_lower_dashes(take_val(arg, i));
            if (v == "fast") comp_mode = CompressMode::Fast;
            else if (v == "default") comp_mode = CompressMode::Default;
            else if (v == "best") comp_mode = CompressMode::Best;
            else throw std::runtime_error("bad --compress value: " + v);
        } else if (arg == "--seq-start" || starts_with(arg, "--seq-start=")) {
            seq_start = static_cast<size_t>(std::stoull(take_val(arg, i)));
        } else if (arg == "--seq-width" || starts_with(arg, "--seq-width=")) {
            seq_width = static_cast<size_t>(std::stoull(take_val(arg, i)));
        } else if (arg == "--no-flip-x") {
            flip_x = false;
        } else if (arg == "--no-crop") {
            crop = false;
        } else if (arg == "--overwrite") {
            overwrite = true;
        } else {
            inputs.emplace_back(arg);
        }
    }

    if (inputs.empty()) throw std::runtime_error("no input files or directories provided");

    std::vector<const Recipe*> recs;
    size_t p = 0;
    while (p <= comp_arg.size()) {
        size_t c = comp_arg.find(',', p);
        std::string_view part = (c == std::string::npos) ? std::string_view(comp_arg).substr(p)
                                                        : std::string_view(comp_arg).substr(p, c - p);
        while (!part.empty() && std::isspace(static_cast<unsigned char>(part.front()))) part.remove_prefix(1);
        while (!part.empty() && std::isspace(static_cast<unsigned char>(part.back()))) part.remove_suffix(1);
        if (!part.empty()) {
            const Recipe* r = find_recipe(part);
            if (!r) throw std::runtime_error("unknown composite: " + std::string(part));
            recs.push_back(r);
        }
        if (c == std::string::npos) break;
        p = c + 1;
    }
    if (recs.empty()) throw std::runtime_error("no composite given");

    auto bbox = parse_bbox(bbox_str);
    OutGrid out = OutGrid::create(bbox, res_km * 1000.0);
    if (out.width > 0 && out.height > max_pixels / out.width) {
        throw std::runtime_error("output exceeds --max-pixels");
    }

    auto slots = discover_slots(inputs);
    fs::create_directories(out_dir);

    std::vector<const char*> channels;
    for (const Recipe* r : recs) {
        for (const char* ch : r->channels()) {
            if (std::find(channels.begin(), channels.end(), ch) == channels.end()) {
                channels.push_back(ch);
            }
        }
        if (r->daytime_only) {
            std::cerr << "note: " << r->name << " uses solar channels; night side will be dark.\n";
        }
    }

    auto bounds = out.bounds();
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto& slot = slots[i];
        std::string ts = format_timestamp(slot.start, slot.key);

        std::vector<std::pair<const Recipe*, fs::path>> jobs;
        jobs.reserve(recs.size());
        for (size_t k = 0; k < recs.size(); ++k) {
            size_t seq = seq_start + i * recs.size() + k;
            std::string fname = format_name(name_tpl, seq, seq_width, recs[k]->name, ts, bounds);
            fs::path out_path = out_dir / fname;
            if (fs::exists(out_path) && !overwrite) {
                throw std::runtime_error(out_path.string() + " exists (use --overwrite)");
            }
            jobs.emplace_back(recs[k], out_path);
        }

        auto t0 = std::chrono::steady_clock::now();
        h5u::LoadStats ls;
        auto [params, grids] = h5u::load_slot(slot.files, channels, flip_x, crop ? &out : nullptr, &ls);
        auto t1 = std::chrono::steady_clock::now();
        double read_s = std::chrono::duration<double>(t1 - t0).count();

        for (size_t k = 0; k < jobs.size(); ++k) {
            auto r0 = std::chrono::steady_clock::now();
            auto rgba = render_rgba(params, out, *jobs[k].first, grids, resample);
            auto r1 = std::chrono::steady_clock::now();
            write_png_rgba(
                jobs[k].second, rgba, static_cast<uint32_t>(out.width), static_cast<uint32_t>(out.height),
                jobs[k].first->name, ts, bounds, comp_mode);
            auto r2 = std::chrono::steady_clock::now();

            double render_s = std::chrono::duration<double>(r1 - r0).count();
            double write_s = std::chrono::duration<double>(r2 - r1).count();
            std::cerr << "[" << (i + 1) << "/" << slots.size() << "] " << jobs[k].second.string();
            if (k == 0) {
                std::cerr << "  read " << std::fixed << std::setprecision(2) << read_s << "s"
                          << " (meta " << ls.meta_s << "s, data " << ls.data_s << "s, "
                          << ls.tasks << " chunks: " << ls.direct << " direct, " << ls.fallback << " fallback, "
                          << ls.skipped << " outside bbox, "
                          << std::setprecision(1) << static_cast<double>(ls.raw_bytes) / (1024.0 * 1024.0) << " MiB compressed)";
            }
            std::cerr << "  render " << std::fixed << std::setprecision(2) << render_s << "s"
                      << "  write " << std::fixed << std::setprecision(2) << write_s << "s\n";
        }
    }
    return 0;
}

static int run_project(int argc, char** argv, int idx) {
    std::optional<double> lon, lat, x, y;
    double lon0 = 0.0;
    for (int i = idx; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&](const std::string& s) -> std::string {
            auto eq = s.find('=');
            if (eq != std::string::npos) return s.substr(eq + 1);
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + s);
            return argv[++i];
        };
        if (a == "--lon" || starts_with(a, "--lon=")) lon = std::stod(val(a));
        else if (a == "--lat" || starts_with(a, "--lat=")) lat = std::stod(val(a));
        else if (a == "--x" || starts_with(a, "--x=")) x = std::stod(val(a));
        else if (a == "--y" || starts_with(a, "--y=")) y = std::stod(val(a));
        else if (a == "--lon0" || starts_with(a, "--lon0=")) lon0 = std::stod(val(a));
        else throw std::runtime_error("unknown project flag: " + a);
    }
    GeosParams p = GeosParams::from_inv_flattening(GeosParams::kMtgH, GeosParams::kMtgA, GeosParams::kMtgRf, lon0);
    if (lon && lat && !x && !y) {
        auto res = p.lonlat_to_scan(*lon, *lat);
        if (!res) std::cout << "{\"visible\":false}\n";
        else std::cout << std::setprecision(15) << "{\"visible\":true,\"x\":" << res->first << ",\"y\":" << res->second << "}\n";
        return 0;
    }
    if (!lon && !lat && x && y) {
        auto res = p.scan_to_lonlat(*x, *y);
        if (!res) std::cout << "{\"visible\":false}\n";
        else std::cout << std::setprecision(12) << "{\"visible\":true,\"lon\":" << res->first << ",\"lat\":" << res->second << "}\n";
        return 0;
    }
    throw std::runtime_error("provide either --lon and --lat, or --x and --y");
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_help();
            return 1;
        }
        std::string cmd = argv[1];
        if (cmd == "-h" || cmd == "--help") {
            print_help();
            return 0;
        } else if (cmd == "recipes") {
            for (const auto& r : all_recipes()) {
                std::cout << std::left << std::setw(20) << r.name << r.description << "\n";
            }
            return 0;
        } else if (cmd == "info") {
            if (argc < 3) throw std::runtime_error("info requires <FILE.nc>");
            std::cout << h5u::describe_file(argv[2]);
            return 0;
        } else if (cmd == "project") {
            return run_project(argc, argv, 2);
        } else if (cmd == "render") {
            return run_render(argc, argv, 2);
        } else {
            throw std::runtime_error("unknown command: " + cmd);
        }
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}

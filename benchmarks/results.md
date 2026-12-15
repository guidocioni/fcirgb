# Benchmark

- data: 1 slot(s) (MTG FCI L1C FDHSI full-disk, 10-min slots)
- output: 8.8 km pixels, bbox `-81,-81,81,81`; 3 timed run(s) per engine and slot, median reported
- total = whole process (start-up + read + render + PNG write), measured by GNU time; read / render / write = what each engine reports in its own log; other = total − read − render − write (start-up, imports, overhead); memory = peak RSS

## A. one composite (dust)

| engine | runs | median total | read | render | write | other | min | max | peak memory | PNG size | speed-up vs satpy kdtree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| numba (nearest) | 3 | 2.04 s | 0.49 s | 0.19 s | 0.21 s | 1.15 s | 1.55 s | 2.06 s | 0.54 GB | 12.3 MB | – |
| numba (bilinear) | 3 | 2.18 s | 0.49 s | 0.30 s | 0.24 s | 1.12 s | 2.09 s | 2.20 s | 0.54 GB | 14.4 MB | – |
| fcirgb Rust (nearest) | 3 | 0.30 s | 0.18 s | 0.07 s | 0.03 s | 0.01 s | 0.30 s | 0.30 s | 0.42 GB | 19.9 MB | – |
| fcirgb Rust (bilinear) | 3 | 0.36 s | 0.19 s | 0.12 s | 0.04 s | 0.01 s | 0.36 s | 0.37 s | 0.43 GB | 21.0 MB | – |
| C++ optimized (nearest) | 3 | 0.28 s | 0.17 s | 0.07 s | 0.03 s | 0.01 s | 0.27 s | 0.29 s | 0.44 GB | 19.9 MB | – |
| C++ optimized (bilinear) | 3 | 0.31 s | 0.17 s | 0.09 s | 0.03 s | 0.02 s | 0.31 s | 0.31 s | 0.44 GB | 21.0 MB | – |
| C++ port (old) | 3 | 1.71 s | 1.34 s | 0.10 s | 0.24 s | 0.03 s | 1.71 s | 1.72 s | 0.80 GB | 14.9 MB | – |

## B. several composites (dust, airmass, ash)

| engine | runs | median total | read | render | write | other | min | max | peak memory | PNG size | speed-up vs satpy kdtree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| numba (nearest) | 3 | 3.34 s | 0.92 s | 0.80 s | 1.03 s | 0.61 s | 3.33 s | 3.38 s | 1.06 GB | 38.0 MB | – |
| numba (bilinear) | 3 | 3.81 s | 0.92 s | 1.20 s | 1.11 s | 0.57 s | 3.77 s | 3.85 s | 1.07 GB | 44.0 MB | – |
| fcirgb Rust (nearest) | 3 | 0.57 s | 0.33 s | 0.12 s | 0.11 s | 0.02 s | 0.57 s | 0.59 s | 0.84 GB | 59.4 MB | – |
| fcirgb Rust (bilinear) | 3 | 0.69 s | 0.34 s | 0.21 s | 0.12 s | 0.03 s | 0.69 s | 0.71 s | 0.84 GB | 62.1 MB | – |
| C++ optimized (nearest) | 3 | 0.50 s | 0.29 s | 0.12 s | 0.09 s | 0.00 s | 0.50 s | 0.50 s | 0.84 GB | 59.4 MB | – |
| C++ optimized (bilinear) | 3 | 0.56 s | 0.28 s | 0.15 s | 0.09 s | 0.03 s | 0.55 s | 0.57 s | 0.84 GB | 62.1 MB | – |
| C++ port (old) | 3 | 3.69 s | 2.69 s | 0.25 s | 0.70 s | 0.04 s | 3.67 s | 3.72 s | 1.49 GB | 47.3 MB | – |

## every run

| scenario | slot | engine | rep | total | read | render | write | other | peak memory | PNGs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1 | numba (nearest) | 1 | 1.55 s | 0.37 s | 0.13 s | 0.13 s | 0.92 s | 0.54 GB | 1 |
| A | 1 | numba (nearest) | 2 | 2.06 s | 0.50 s | 0.20 s | 0.21 s | 1.15 s | 0.54 GB | 1 |
| A | 1 | numba (nearest) | 3 | 2.04 s | 0.49 s | 0.19 s | 0.21 s | 1.15 s | 0.54 GB | 1 |
| A | 1 | numba (bilinear) | 1 | 2.20 s | 0.51 s | 0.32 s | 0.25 s | 1.12 s | 0.54 GB | 1 |
| A | 1 | numba (bilinear) | 2 | 2.18 s | 0.48 s | 0.30 s | 0.24 s | 1.16 s | 0.54 GB | 1 |
| A | 1 | numba (bilinear) | 3 | 2.09 s | 0.49 s | 0.30 s | 0.24 s | 1.06 s | 0.54 GB | 1 |
| A | 1 | fcirgb Rust (nearest) | 1 | 0.30 s | 0.18 s | 0.06 s | 0.03 s | 0.03 s | 0.42 GB | 1 |
| A | 1 | fcirgb Rust (nearest) | 2 | 0.30 s | 0.19 s | 0.07 s | 0.03 s | 0.01 s | 0.42 GB | 1 |
| A | 1 | fcirgb Rust (nearest) | 3 | 0.30 s | 0.18 s | 0.07 s | 0.04 s | 0.01 s | 0.42 GB | 1 |
| A | 1 | fcirgb Rust (bilinear) | 1 | 0.36 s | 0.19 s | 0.12 s | 0.04 s | 0.01 s | 0.43 GB | 1 |
| A | 1 | fcirgb Rust (bilinear) | 2 | 0.37 s | 0.20 s | 0.12 s | 0.03 s | 0.02 s | 0.43 GB | 1 |
| A | 1 | fcirgb Rust (bilinear) | 3 | 0.36 s | 0.19 s | 0.12 s | 0.04 s | 0.01 s | 0.43 GB | 1 |
| A | 1 | C++ optimized (nearest) | 1 | 0.29 s | 0.18 s | 0.07 s | 0.03 s | 0.01 s | 0.44 GB | 1 |
| A | 1 | C++ optimized (nearest) | 2 | 0.27 s | 0.17 s | 0.06 s | 0.03 s | 0.01 s | 0.44 GB | 1 |
| A | 1 | C++ optimized (nearest) | 3 | 0.28 s | 0.17 s | 0.07 s | 0.03 s | 0.01 s | 0.44 GB | 1 |
| A | 1 | C++ optimized (bilinear) | 1 | 0.31 s | 0.17 s | 0.09 s | 0.03 s | 0.02 s | 0.44 GB | 1 |
| A | 1 | C++ optimized (bilinear) | 2 | 0.31 s | 0.18 s | 0.09 s | 0.03 s | 0.01 s | 0.44 GB | 1 |
| A | 1 | C++ optimized (bilinear) | 3 | 0.31 s | 0.17 s | 0.09 s | 0.03 s | 0.02 s | 0.44 GB | 1 |
| A | 1 | C++ port (old) | 1 | 1.71 s | 1.34 s | 0.10 s | 0.24 s | 0.03 s | 0.80 GB | 1 |
| A | 1 | C++ port (old) | 2 | 1.72 s | 1.36 s | 0.10 s | 0.24 s | 0.02 s | 0.80 GB | 1 |
| A | 1 | C++ port (old) | 3 | 1.71 s | 1.34 s | 0.10 s | 0.24 s | 0.03 s | 0.80 GB | 1 |
| B | 1 | numba (nearest) | 1 | 3.34 s | 0.93 s | 0.80 s | 0.96 s | 0.65 s | 1.06 GB | 3 |
| B | 1 | numba (nearest) | 2 | 3.38 s | 0.92 s | 0.83 s | 1.03 s | 0.60 s | 1.06 GB | 3 |
| B | 1 | numba (nearest) | 3 | 3.33 s | 0.89 s | 0.77 s | 1.06 s | 0.61 s | 1.06 GB | 3 |
| B | 1 | numba (bilinear) | 1 | 3.85 s | 0.95 s | 1.22 s | 1.11 s | 0.57 s | 1.07 GB | 3 |
| B | 1 | numba (bilinear) | 2 | 3.81 s | 0.92 s | 1.19 s | 1.06 s | 0.64 s | 1.05 GB | 3 |
| B | 1 | numba (bilinear) | 3 | 3.77 s | 0.92 s | 1.20 s | 1.11 s | 0.54 s | 1.07 GB | 3 |
| B | 1 | fcirgb Rust (nearest) | 1 | 0.57 s | 0.32 s | 0.12 s | 0.11 s | 0.02 s | 0.84 GB | 3 |
| B | 1 | fcirgb Rust (nearest) | 2 | 0.57 s | 0.33 s | 0.12 s | 0.12 s | -0.00 s | 0.84 GB | 3 |
| B | 1 | fcirgb Rust (nearest) | 3 | 0.59 s | 0.33 s | 0.12 s | 0.11 s | 0.03 s | 0.84 GB | 3 |
| B | 1 | fcirgb Rust (bilinear) | 1 | 0.69 s | 0.33 s | 0.21 s | 0.12 s | 0.03 s | 0.84 GB | 3 |
| B | 1 | fcirgb Rust (bilinear) | 2 | 0.69 s | 0.34 s | 0.21 s | 0.11 s | 0.03 s | 0.84 GB | 3 |
| B | 1 | fcirgb Rust (bilinear) | 3 | 0.71 s | 0.34 s | 0.24 s | 0.13 s | -0.00 s | 0.84 GB | 3 |
| B | 1 | C++ optimized (nearest) | 1 | 0.50 s | 0.29 s | 0.12 s | 0.09 s | 0.00 s | 0.84 GB | 3 |
| B | 1 | C++ optimized (nearest) | 2 | 0.50 s | 0.29 s | 0.12 s | 0.09 s | 0.00 s | 0.84 GB | 3 |
| B | 1 | C++ optimized (nearest) | 3 | 0.50 s | 0.28 s | 0.12 s | 0.09 s | 0.01 s | 0.84 GB | 3 |
| B | 1 | C++ optimized (bilinear) | 1 | 0.57 s | 0.29 s | 0.15 s | 0.09 s | 0.04 s | 0.84 GB | 3 |
| B | 1 | C++ optimized (bilinear) | 2 | 0.55 s | 0.28 s | 0.15 s | 0.09 s | 0.03 s | 0.84 GB | 3 |
| B | 1 | C++ optimized (bilinear) | 3 | 0.56 s | 0.28 s | 0.18 s | 0.09 s | 0.01 s | 0.84 GB | 3 |
| B | 1 | C++ port (old) | 1 | 3.72 s | 2.72 s | 0.26 s | 0.70 s | 0.04 s | 1.49 GB | 3 |
| B | 1 | C++ port (old) | 2 | 3.69 s | 2.69 s | 0.25 s | 0.71 s | 0.04 s | 1.49 GB | 3 |
| B | 1 | C++ port (old) | 3 | 3.67 s | 2.69 s | 0.25 s | 0.69 s | 0.04 s | 1.49 GB | 3 |

# Benchmark

- data: 1 slot(s) (MTG FCI L1C FDHSI full-disk, 10-min slots)
- output: 8.8 km pixels, bbox `-81,-81,81,81`; 3 timed run(s) per engine and slot, median reported
- wall time = whole process incl. Python start-up, reading, rendering and PNG writing; memory = peak RSS reported by GNU time

## A. one composite (dust)

| engine | runs | median time | min | max | peak memory | PNG size | speed-up vs satpy kdtree |
|---|---:|---:|---:|---:|---:|---:|---:|
| satpy + pyresample (kdtree) | 3 | 11.90 s | 10.97 s | 12.00 s | 3.19 GB | 6.9 MB | 1.0× |
| satpy (nearest) | 3 | 25.25 s | 24.57 s | 26.79 s | 3.07 GB | 10.9 MB | 0.5× |
| numba (nearest) | 3 | 2.00 s | 2.00 s | 2.01 s | 0.54 GB | 12.1 MB | 6.0× |
| numba (bilinear) | 3 | 2.17 s | 2.15 s | 2.20 s | 0.54 GB | 13.9 MB | 5.5× |
| fcirgb Rust (nearest) | 3 | 0.42 s | 0.41 s | 0.42 s | 0.43 GB | 20.2 MB | 28.3× |
| fcirgb Rust (bilinear) | 3 | 0.56 s | 0.56 s | 0.58 s | 0.43 GB | 20.7 MB | 21.2× |
| C++ port | 3 | 1.70 s | 1.69 s | 1.70 s | 0.80 GB | 14.5 MB | 7.0× |

## B. several composites (dust, airmass, ash)

| engine | runs | median time | min | max | peak memory | PNG size | speed-up vs satpy kdtree |
|---|---:|---:|---:|---:|---:|---:|---:|
| satpy + pyresample (kdtree) | 3 | 25.58 s | 24.96 s | 26.15 s | 3.40 GB | 20.6 MB | 1.0× |
| satpy (nearest) | 3 | 66.46 s | 66.43 s | 67.42 s | 3.23 GB | 31.9 MB | 0.4× |
| numba (nearest) | 3 | 3.32 s | 3.23 s | 3.34 s | 1.07 GB | 37.8 MB | 7.7× |
| numba (bilinear) | 3 | 3.75 s | 3.72 s | 3.76 s | 1.07 GB | 43.3 MB | 6.8× |
| fcirgb Rust (nearest) | 3 | 0.98 s | 0.97 s | 0.99 s | 0.80 GB | 65.9 MB | 26.1× |
| fcirgb Rust (bilinear) | 3 | 1.44 s | 1.43 s | 1.45 s | 0.80 GB | 67.6 MB | 17.8× |
| C++ port | 3 | 3.68 s | 3.66 s | 4.08 s | 1.48 GB | 47.0 MB | 7.0× |

# Contributing
```bash
cargo test --release
pip install -r requirements-dev.txt && cargo build --release && pytest
```
New behaviour needs a test (Rust unit test in `src/main.rs`, or a pytest case against the numpy/pyproj reference in `tests/reference.py`). Recipes must stay in sync with the `fci-export` front-end's `COMPOSITE_RECIPES`.
When reporting a geometry or colour problem on real data include `fcirgb info` output, the command and a screenshot.

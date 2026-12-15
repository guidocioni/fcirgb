# Releasing fcirgb (maintainer guide)

How to put this code on GitHub, check it, and publish **both** products from one tag:

- the `fcirgb` command-line binary (GitHub Releases, `release.yml`)
- the `fcirgb` Python package (PyPI, `python-wheels.yml`)

Both are built from the same Rust code (`src/lib.rs`), so they always have the same engine and the same version number (from `Cargo.toml`).

---

## 1. What is in this repository

```
fcirgb/
├── src/lib.rs                 the engine (all of the former main.rs)
├── src/main.rs                the CLI binary (3 lines: calls fcirgb::cli_main)
├── src/python.rs              Python bindings (PyO3), only built with --features python
├── python/fcirgb/             the Python package (API, type hints)
├── pyproject.toml             how pip / maturin build the Python package
├── examples/bokeh/            Bokeh plots, standalone switcher, live dashboard
├── tests/                     71 CLI tests + tests/test_python.py (17 Python tests)
├── docs/PYTHON.md             Python user guide
├── docs/RELEASING.md          this file
├── .github/workflows/
│   ├── ci.yml                 every push / pull request: Rust + Python tests
│   ├── release.yml            on a tag v*: CLI binaries -> GitHub Release
│   └── python-wheels.yml      on a tag v*: Python wheels -> PyPI (manual runs: build + test only)
└── data/, assets/, benchmarks/, tools/, build.rs, Cargo.toml, ...
```

---

## 2. Put the code on GitHub

Use **git on the command line**. Uploading through the website can silently skip the hidden files and folders `.github/`, `.gitignore` and `.gitattributes`, and without `.github/` there is no CI.

Unzip the package somewhere outside any existing repository, e.g. `~/fcirgb-release/fcirgb/`.

### Option A: update the existing repo `mixstam1821/fcirgb` (recommended)

This keeps the history, the v0.7.0 release, the stars and the links. The README image links already point to this repo.

```bash
# 1. a fresh clone of the existing repo
cd ~
git clone https://github.com/mixstam1821/fcirgb.git fcirgb-repo
cd fcirgb-repo

# 2. copy the package over it (the trailing "/." also copies the hidden .github, .gitignore, ...)
cp -a ~/fcirgb-release/fcirgb/. ./

# 3. look at what changes: you should see the files listed in section 1 as new or modified
git status

# 4. commit and push on a branch
git checkout -b python-bindings
git add -A
git commit -m "Python bindings (PyO3) and Bokeh examples"
git push -u origin python-bindings
```

Then on GitHub: the yellow bar **Compare & pull request** → **Create pull request**. Wait for the **ci** check to turn green, then **Merge pull request**. Back on your machine: `git checkout main && git pull`.

The package removes no files, so copying over is enough. `git status` should list 7 modified files (`.github/workflows/ci.yml`, `.gitignore`, `CHANGELOG.md`, `Cargo.lock`, `Cargo.toml`, `README.md`, `src/main.rs`) plus the new ones, and no deleted files.

### Option B: a brand-new, empty repository

1. On GitHub: **New repository**, name e.g. `fcirgb`. **Don't** tick "Add a README", ".gitignore" or "license"; it must be empty.
2. Then:
   ```bash
   cd ~/fcirgb-release/fcirgb
   git init -b main
   git add -A
   git commit -m "fcirgb 0.7.0: Rust engine, CLI and Python bindings"
   git remote add origin https://github.com/mixstam1821/NEW-NAME.git
   git push -u origin main
   ```
3. If the new repo is **not** `mixstam1821/fcirgb`, replace that address everywhere:
   ```bash
   grep -rl "mixstam1821/fcirgb" --include=*.md --include=*.toml --include=*.yml . | xargs sed -i 's#mixstam1821/fcirgb#mixstam1821/NEW-NAME#g'
   ```
   (README images and install commands, `pyproject.toml` URLs, docs.)

### Check after pushing

- **Actions** tab: the **ci** workflow runs (about 5 min) and must be green ✓.
- README on GitHub: the logo, the two GIFs and the screenshot are visible.

---

## 3. Trial run of the wheel build (publishes nothing)

**Actions → python-wheels → Run workflow → Run workflow.**

A manual run builds the Linux x86_64 and aarch64 wheels, the macOS arm64 wheel and the source package. It then installs the Linux wheel on a clean machine **without HDF5** and runs the Python tests. It **only publishes on a tag**, so this run is safe.

When it is green, the wheels are under **Artifacts** at the bottom of the run page. You can download one and `pip install` it to try it.

If a job is red: open it, copy the log of the failing step, and fix it before tagging. This workflow has been checked locally but this is its first run on GitHub's machines. The macOS job is the most likely to need a tweak.

---

## 4. Set up PyPI once (trusted publishing, no passwords or tokens)

1. Create an account at https://pypi.org and turn on two-factor authentication.
2. **Your account → Publishing → Add a new pending publisher → GitHub**:
   - PyPI project name: `fcirgb`
   - Owner: `mixstam1821`
   - Repository name: `fcirgb` (or the new name)
   - Workflow name: `python-wheels.yml`
   - Environment name: `pypi`
3. On GitHub: **Settings → Environments → New environment** → name `pypi` → **Configure environment**. Optionally tick **Required reviewers** and add yourself; every upload then waits for your click.

The first successful upload creates the project on PyPI and reserves the name.

### Optional: a dry run on TestPyPI

Register the same pending publisher on https://test.pypi.org, with environment `testpypi`. Create that environment on GitHub too, then temporarily change the last job of `python-wheels.yml`:

```yaml
    environment: testpypi
    ...
      - uses: pypa/gh-action-pypi-publish@release/v1
        with:
          packages-dir: dist
          repository-url: https://test.pypi.org/legacy/
```

Tag a test version (e.g. `v0.7.1rc1` after setting `version = "0.7.1-rc.1"` in Cargo.toml). Install it with `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple fcirgb`, then change the job back.

---

## 5. Release a version

```bash
git checkout main && git pull

# 1. version: only in Cargo.toml (the Python package takes it from there)
#    version = "0.8.0"
cargo build --release            # also updates Cargo.lock

# 2. CHANGELOG.md: rename "## Unreleased" to "## 0.8.0 (2026-12-xx)"

# 3. commit, tag, push
git commit -am "Release 0.8.0"
git tag v0.8.0
git push && git push --tags
```

The tag starts two workflows:

| Workflow | Result |
|---|---|
| `release.yml` | GitHub **Releases** page: `fcirgb-v0.8.0-linux-x86_64.tar.gz`, `...-macos-arm64.tar.gz` (static binaries) |
| `python-wheels.yml` | builds and tests the wheels, then uploads them to **PyPI** (waits for your approval if you set a reviewer) |

A version number can be uploaded to PyPI **only once**. If something is wrong, fix it and release `0.8.1`.

---

## 6. Check the release

On a machine (or container) **without** libhdf5 and without Rust:

```bash
python3 -m venv /tmp/t && source /tmp/t/bin/activate
pip install fcirgb
python -c "import fcirgb; print(fcirgb.__version__)"     # 0.8.0
fcirgb --version                                         # the CLI comes with the package
fcirgb recipes
```

And the binary from the Releases page:

```bash
tar xzf fcirgb-v0.8.0-linux-x86_64.tar.gz && ./fcirgb --version
```

---

## 7. Performance: the wheels use the same fast engine

- The Python package compiles exactly the same `src/lib.rs` as the binary: same reader (pread + parallel inflate), same renderer, same allocator.
- It uses the profile `release-python` (Cargo.toml): **identical to `release`** (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`), except `panic = "unwind"`, so a Rust bug raises a Python exception instead of killing Python. Measured: same speed.
- Wheels and release binaries are built for a **generic** CPU (no `-C target-cpu=native`) so they run on every machine. For the last few percent on your own machine, build from source:
  ```bash
  RUSTFLAGS="-C target-cpu=native" pip install --no-binary fcirgb fcirgb     # or: ... pip install .
  ```

---

## 8. Day-to-day development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install maturin numpy pytest -r requirements-dev.txt xarray
maturin develop                 # after each Rust change (no --release!)
cargo build --release           # the CLI binary
cargo test --release            # 43 Rust unit tests
pytest -q                       # 71 CLI + 17 Python tests
```

---

## 9. Known limits

- **Windows** is not supported. The chunk reader uses `std::os::unix::fs::FileExt` (pread), so neither the binary nor the wheels build on Windows. WSL works. The README's "Why Rust" paragraph mentions Windows; adjust it, or add a Windows code path (`std::os::windows::fs::FileExt::seek_read`) later.
- `tools/fci_export.py --use-pyo3` refers to an older, separate binding (`fcirgb_rs`). It has nothing to do with this package and doesn't conflict with it.

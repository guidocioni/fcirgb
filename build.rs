// hdf5-metno-sys reports the version of the HDF5 it links as DEP_HDF5_VERSION_<x>_<y>_<z>
// (one variable for every known release up to and including it). Use that to pick the
// right raw-chunk read call: H5Dread_chunk (1.10.3 - 1.14) or H5Dread_chunk2 (2.x).
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(hdf5_direct)");
    println!("cargo::rustc-check-cfg=cfg(hdf5_2)");
    let has = |v: &str| std::env::var_os(format!("DEP_HDF5_VERSION_{v}")).is_some();
    if has("1_10_3") {
        println!("cargo::rustc-cfg=hdf5_direct");
    }
    if has("2_0_0") {
        println!("cargo::rustc-cfg=hdf5_2");
    }
}

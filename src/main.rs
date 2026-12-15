// The `fcirgb` command line. All the code lives in the library (src/lib.rs), which the Python
// module (src/python.rs, `--features python`) uses as well.
fn main() {
    std::process::exit(fcirgb::cli_main(std::env::args().collect()));
}

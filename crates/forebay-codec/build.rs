//! Builds the Wuffs PNG shim (csrc/wuffs_png.c + the vendored single-file Wuffs release) for the `image` feature.
fn main() {
    println!("cargo::rerun-if-changed=csrc/wuffs_png.c");
    println!("cargo::rerun-if-changed=vendor/wuffs/wuffs-v0.4.c");
    if std::env::var_os("CARGO_FEATURE_IMAGE").is_none() {
        return;
    }
    cc::Build::new()
        .file("csrc/wuffs_png.c")
        .opt_level(3)
        .warnings(false)
        .compile("forebay_wuffs");
}

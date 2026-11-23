//! Builds the Wuffs PNG shim (csrc/wuffs_png.c + the vendored single-file Wuffs release).
fn main() {
    println!("cargo::rerun-if-changed=csrc/wuffs_png.c");
    println!("cargo::rerun-if-changed=vendor/wuffs/wuffs-v0.4.c");
    cc::Build::new()
        .file("csrc/wuffs_png.c")
        .opt_level(3)
        .warnings(false)
        .compile("forebay_wuffs");
}

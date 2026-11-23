//! Builds the NVTX shim (csrc/nvtx.c) against the CUDA toolkit's header-only NVTX3; without the
//! headers, NVTX ranges compile to nothing (cfg forebay_no_nvtx).
fn main() {
    println!("cargo::rustc-check-cfg=cfg(forebay_no_nvtx)");
    println!("cargo::rerun-if-changed=csrc/nvtx.c");
    println!("cargo::rerun-if-env-changed=CUDA_PATH");
    let roots = std::env::var("CUDA_PATH")
        .into_iter()
        .chain(["/opt/cuda".to_string(), "/usr/local/cuda".to_string()]);
    let inc = roots
        .map(|r| std::path::PathBuf::from(r).join("include"))
        .find(|p| p.join("nvtx3/nvToolsExt.h").exists());
    match inc {
        Some(inc) => cc::Build::new()
            .file("csrc/nvtx.c")
            .include(inc)
            .warnings(false)
            .compile("forebay_nvtx"),
        None => {
            println!("cargo::warning=NVTX3 headers not found: NVTX ranges disabled");
            println!("cargo::rustc-cfg=forebay_no_nvtx");
        }
    }
}

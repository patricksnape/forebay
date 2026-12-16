//! Builds the NVTX shim (csrc/nvtx.c) against the CUDA toolkit's header-only NVTX3; without the
//! headers, NVTX ranges compile to nothing (cfg forebay_no_nvtx).
/// The Triton kernels' baseline PTX: embedded from FOREBAY_TRITON_BASELINE (a directory written by
/// `python -m forebay.kernels.aot --baseline DIR`; tools/build_wheel.sh does both passes), else
/// none (kernels then compile when a pipeline is built). Generated files are never checked in.
fn triton_baseline() {
    println!("cargo::rerun-if-env-changed=FOREBAY_TRITON_BASELINE");
    let out =
        std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("triton_baseline.rs");
    let mut rows = String::new();
    if let Ok(dir) = std::env::var("FOREBAY_TRITON_BASELINE") {
        println!("cargo::rerun-if-changed={dir}");
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("FOREBAY_TRITON_BASELINE={dir}: {e}"))
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                e.file_name()
                    .to_str()
                    .and_then(|n| n.strip_suffix(".ptx"))
                    .map(String::from)
            })
            .collect();
        names.sort();
        for n in &names {
            let ptx = std::path::Path::new(&dir).join(format!("{n}.ptx"));
            let json = std::path::Path::new(&dir).join(format!("{n}.json"));
            rows += &format!(
                "    ({n:?}, include_str!({:?}), include_str!({:?})),\n",
                ptx, json
            );
        }
        if names.is_empty() {
            println!("cargo::warning=FOREBAY_TRITON_BASELINE={dir} holds no kernels");
        }
    }
    std::fs::write(
        out,
        format!("pub(crate) const BASELINE: &[(&str, &str, &str)] = &[\n{rows}];\n"),
    )
    .unwrap();
}

fn main() {
    triton_baseline();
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

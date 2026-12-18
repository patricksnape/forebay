//! GPU test: A/V sync conformance corpus (bench/sync/make_corpus.sh) must be sample-accurate
//! against FFmpeg and in sync to within one sample. FOREBAY_GPU_TESTS=1 only (needs ffmpeg with
//! NVENC, libmp3lame and libopus).
#[path = "../examples/sync_check.rs"]
mod sync_check;

#[test]
fn av_sync_corpus() {
    if std::env::var("FOREBAY_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("skipped (set FOREBAY_GPU_TESTS=1)");
        return;
    }
    let dir = std::env::temp_dir().join(format!("forebay-sync-{}", std::process::id()));
    let script = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench/sync/make_corpus.sh"
    );
    assert!(
        std::process::Command::new(script)
            .arg(&dir)
            .status()
            .unwrap()
            .success()
    );
    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path().display().to_string())
        .collect();
    files.sort();
    assert_eq!(files.len(), 8);
    let ok = sync_check::run(&files).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert!(ok, "A/V sync conformance failed (see table above)");
}

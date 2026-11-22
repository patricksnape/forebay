//! Image pack: JPEG bytes back to back (`images.pack`) plus an index (`images.idx`: per image u64
//! offset, u32 length, u32 label, little endian). The same layout as a Lance packed blob column
//! with a label column; v0's image source.
use std::io::Write;
use std::path::Path;

/// One image: byte range in the pack and its label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    pub offset: u64,
    pub len: u32,
    pub label: u32,
}

/// Parse `images.idx` bytes.
pub fn parse_index(b: &[u8]) -> Vec<Entry> {
    b.as_chunks::<16>()
        .0
        .iter()
        .map(|c| Entry {
            offset: u64::from_le_bytes(c[..8].try_into().unwrap()),
            len: u32::from_le_bytes(c[8..12].try_into().unwrap()),
            label: u32::from_le_bytes(c[12..].try_into().unwrap()),
        })
        .collect()
}

/// Pack an ImageFolder tree (one directory per class, sorted; label = class index) into `out`.
/// `shuffle_seed`: write images in a random order (as shard converters do), so runs of adjacent
/// images are not all one class (matters for run-aligned reads from object stores).
pub fn build(root: &Path, out: &Path, shuffle_seed: Option<u64>) -> std::io::Result<usize> {
    let mut classes: Vec<_> = std::fs::read_dir(root)?
        .flatten()
        .filter(|e| e.path().is_dir())
        .map(|e| e.path())
        .collect();
    classes.sort();
    let mut all = Vec::new();
    for (label, c) in classes.iter().enumerate() {
        let mut files: Vec<_> = std::fs::read_dir(c)?.flatten().map(|e| e.path()).collect();
        files.sort();
        all.extend(files.into_iter().map(|f| (label as u32, f)));
    }
    if let Some(seed) = shuffle_seed {
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        for i in (1..all.len()).rev() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            all.swap(i, (x % (i as u64 + 1)) as usize);
        }
    }
    std::fs::create_dir_all(out)?;
    let mut pack = std::io::BufWriter::new(std::fs::File::create(out.join("images.pack"))?);
    let mut idx = Vec::with_capacity(all.len() * 16);
    let mut off = 0u64;
    for (label, f) in &all {
        let b = std::fs::read(f)?;
        pack.write_all(&b)?;
        idx.extend_from_slice(&off.to_le_bytes());
        idx.extend_from_slice(&(b.len() as u32).to_le_bytes());
        idx.extend_from_slice(&label.to_le_bytes());
        off += b.len() as u64;
    }
    pack.flush()?;
    std::fs::write(out.join("images.idx"), idx)?;
    Ok(all.len())
}

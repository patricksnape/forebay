//! forebay's codecs: the crate root is FBZC (below), [`blosc`] the Blosc frames, `image` (feature `image`) crop-aware
//! JPEG and lossless image decoding, [`audio`] audio decode and resampling, [`pack`] JPEG packs, [`npy`] NumPy `.npy`
//! headers, `libav` (feature `libav`) in-process libavcodec decoding (video access units, AVIF still images).
//!
//! FBZC: forebay's blob codec. A reversible filter, then the filtered bytes as independent zstd
//! frames of `chunk` bytes, so a GPU (nvCOMP) or several CPU threads decompress chunks in parallel.
//!
//! Why chunks: a zstd frame decodes strictly front to back, so one frame per blob gives a GPU one
//! unit of work per blob. Sintel optical flow (3.57 MB float32, shuffled), RTX 2060 SUPER + nvCOMP:
//! one frame per flow 0.87 GB/s; 32 KiB chunks 5.6-6.4 GB/s for 6 flows per call, 16 GB/s for 24,
//! at the same compression ratio. Images (filter `Rgb8`): 32 KiB chunks cost 0-1% of size at zstd
//! level 3 and 5-6% at level 19 (Sintel final 3.21x -> 3.02x of raw; PNG 2.87x).
//!
//! Filters (all exact, byte arithmetic mod 256):
//! * `None`.
//! * `Shuffle { elem }`: all elements' byte 0, then byte 1, ... (float32 flow: 1.68x vs 1.17x
//!   unshuffled). Undo: one gather per element.
//! * `Rgb8 { width, height }` (packed 8-bit RGB): R - G and B - G, then each byte minus the byte
//!   one row above. Undo: a running sum down each column (parallel across columns), then add green
//!   back. Predicting from the left compresses ~5-10% better but its undo is serial along a row.
//!
//! Layout (little-endian):
//! ```text
//! 0   "FBZC"
//! 4   version u8 = 2
//! 5   filter u8: 0 none, 1 shuffle, 2 rgb8
//! 6   elem u8 (shuffle: element bytes; rgb8: 3)
//! 7   reserved u8 (0)
//! 8   chunk u32: uncompressed bytes per chunk (the last may be shorter)
//! 12  chunks u32
//! 16  total u64: uncompressed (= filtered) bytes
//! 24  width u32, height u32 (rgb8; else 0)
//! 32  chunks x u32 compressed sizes, then the zstd frames back to back
//! ```
pub mod audio;
pub mod blosc;
mod flac;
mod framing;
#[cfg(feature = "image")]
pub mod image;
#[cfg(feature = "libav")]
pub mod libav;
pub mod npy;
pub mod pack;

use std::ops::Range;

pub const MAGIC: &[u8; 4] = b"FBZC";
pub const VERSION: u8 = 2;
const HEADER: usize = 32;
/// Default chunk size: the best GPU decode rate measured, at no cost in ratio for shuffled floats.
pub const DEFAULT_CHUNK: usize = 32 << 10;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("fbzc: {0}")]
    Format(String),
    #[error("fbzc zstd: {0}")]
    Zstd(String),
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    None,
    Shuffle { elem: usize },
    Rgb8 { width: u32, height: u32 },
}

/// A parsed FBZC blob: its filter, chunk geometry and the byte ranges of its zstd frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    pub filter: Filter,
    pub chunk: usize,
    pub total: usize,
    pub frames: Vec<Range<usize>>,
}

impl Header {
    /// Uncompressed bytes of chunk `i`.
    pub fn chunk_len(&self, i: usize) -> usize {
        self.chunk.min(self.total - i * self.chunk)
    }
}

pub fn is_fbzc(b: &[u8]) -> bool {
    b.len() >= HEADER && b.starts_with(MAGIC)
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// Parse an FBZC blob's header and frame table (no decompression).
pub fn parse(b: &[u8]) -> Result<Header> {
    let bad = |m: &str| Err(Error::Format(m.into()));
    if !is_fbzc(b) {
        return bad("not an FBZC blob");
    }
    if b[4] != VERSION {
        return Err(Error::Format(format!(
            "version {} (expected {VERSION})",
            b[4]
        )));
    }
    let (chunk, n) = (u32_at(b, 8) as usize, u32_at(b, 12) as usize);
    let total = u64::from_le_bytes(b[16..24].try_into().unwrap()) as usize;
    let (w, h) = (u32_at(b, 24), u32_at(b, 28));
    let filter = match (b[5], b[6] as usize) {
        (0, _) => Filter::None,
        (1, e) if e > 0 && total.is_multiple_of(e) => Filter::Shuffle { elem: e },
        (2, 3) if (w as usize) * (h as usize) * 3 == total => Filter::Rgb8 {
            width: w,
            height: h,
        },
        (f, e) => {
            return Err(Error::Format(format!(
                "bad filter {f} / elem {e} for {total} bytes"
            )));
        }
    };
    if chunk == 0 || n != total.div_ceil(chunk) {
        return bad("chunk count does not match total / chunk");
    }
    let mut at = HEADER + 4 * n;
    if b.len() < at {
        return bad("truncated size table");
    }
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        let len = u32_at(b, HEADER + 4 * i) as usize;
        if at + len > b.len() {
            return bad("truncated frames");
        }
        frames.push(at..at + len);
        at += len;
    }
    Ok(Header {
        filter,
        chunk,
        total,
        frames,
    })
}

/// Apply `filter` to `data`, returning the filtered bytes.
pub fn apply_filter(filter: Filter, data: &[u8]) -> Result<Vec<u8>> {
    match filter {
        Filter::None => Ok(data.to_vec()),
        Filter::Shuffle { elem } => {
            if elem == 0 || !data.len().is_multiple_of(elem) {
                return Err(Error::Format("data is not whole elements".into()));
            }
            if elem > u8::MAX as usize {
                // (the header stores the element size in one byte)
                return Err(Error::Format(format!(
                    "shuffle element of {elem} bytes: at most 255"
                )));
            }
            let n = data.len() / elem;
            let mut o = vec![0u8; data.len()];
            for (i, e) in data.chunks_exact(elem).enumerate() {
                for (k, &v) in e.iter().enumerate() {
                    o[k * n + i] = v;
                }
            }
            Ok(o)
        }
        Filter::Rgb8 { width, height } => {
            let s = width as usize * 3;
            if data.len() != s * height as usize {
                return Err(Error::Format(format!(
                    "{} bytes for {width}x{height} RGB",
                    data.len()
                )));
            }
            let mut g = data.to_vec();
            for p in g.as_chunks_mut::<3>().0 {
                p[0] = p[0].wrapping_sub(p[1]);
                p[2] = p[2].wrapping_sub(p[1]);
            }
            let mut o = g.clone();
            for y in 1..height as usize {
                for x in 0..s {
                    o[y * s + x] = g[y * s + x].wrapping_sub(g[(y - 1) * s + x]);
                }
            }
            Ok(o)
        }
    }
}

/// Undo `filter` in place on the decompressed (filtered) bytes; `out` receives the original bytes.
/// For Rgb8 this works in place (`filtered` is overwritten).
pub fn undo_filter(filter: Filter, filtered: &mut [u8], out: &mut [u8]) -> Result<()> {
    match filter {
        Filter::None => out.copy_from_slice(filtered),
        Filter::Shuffle { elem } => {
            let n = filtered.len() / elem;
            // Zipped plane iterators (no per-byte bounds checks: the compiler vectorises these);
            // int16 volumes (elem 2) went through the generic loop at ~14% of the patch lane's CPU.
            if elem == 2 {
                let (p0, p1) = filtered.split_at(n);
                for ((o, a), b) in out.as_chunks_mut::<2>().0.iter_mut().zip(p0).zip(p1) {
                    *o = [*a, *b];
                }
            } else if elem == 4 {
                let (p0, r) = filtered.split_at(n);
                let (p1, r) = r.split_at(n);
                let (p2, p3) = r.split_at(n);
                for ((((o, a), b), c), d) in out
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(p0)
                    .zip(p1)
                    .zip(p2)
                    .zip(p3)
                {
                    *o = [*a, *b, *c, *d];
                }
            } else if elem == 8 {
                let p: [&[u8]; 8] = core::array::from_fn(|k| &filtered[k * n..(k + 1) * n]);
                for (i, o) in out.as_chunks_mut::<8>().0.iter_mut().enumerate().take(n) {
                    *o = [
                        p[0][i], p[1][i], p[2][i], p[3][i], p[4][i], p[5][i], p[6][i], p[7][i],
                    ];
                }
            } else {
                for (i, o) in out.chunks_exact_mut(elem).enumerate() {
                    for (k, v) in o.iter_mut().enumerate() {
                        *v = filtered[k * n + i];
                    }
                }
            }
        }
        Filter::Rgb8 { width, height } => {
            let s = width as usize * 3;
            for y in 1..height as usize {
                let (prev, cur) = filtered.split_at_mut(y * s);
                for (c, p) in cur[..s].iter_mut().zip(&prev[(y - 1) * s..]) {
                    *c = c.wrapping_add(*p);
                }
            }
            for (o, p) in out
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(filtered.as_chunks::<3>().0)
            {
                *o = [p[0].wrapping_add(p[1]), p[1], p[2].wrapping_add(p[1])];
            }
        }
    }
    Ok(())
}

/// Encode `data` as FBZC: `filter`, then independent zstd frames of `chunk` bytes at `level`.
pub fn encode(data: &[u8], filter: Filter, chunk: usize, level: i32) -> Result<Vec<u8>> {
    let chunk = chunk.max(1);
    let f = apply_filter(filter, data)?;
    if f.len() > u64::MAX as usize || chunk > u32::MAX as usize {
        return Err(Error::Format("too large".into()));
    }
    let mut cz = zstd::bulk::Compressor::new(level).map_err(|e| Error::Zstd(e.to_string()))?;
    let frames: Vec<Vec<u8>> = f
        .chunks(chunk)
        .map(|c| cz.compress(c).map_err(|e| Error::Zstd(e.to_string())))
        .collect::<Result<_>>()?;
    let (code, elem, w, h) = match filter {
        Filter::None => (0u8, 0u8, 0, 0),
        Filter::Shuffle { elem } => (1, elem as u8, 0, 0),
        Filter::Rgb8 { width, height } => (2, 3, width, height),
    };
    let body: usize = frames.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(HEADER + 4 * frames.len() + body);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[VERSION, code, elem, 0]);
    out.extend_from_slice(&(chunk as u32).to_le_bytes());
    out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
    out.extend_from_slice(&(f.len() as u64).to_le_bytes());
    out.extend_from_slice(&w.to_le_bytes());
    out.extend_from_slice(&h.to_le_bytes());
    for fr in &frames {
        out.extend_from_slice(&(fr.len() as u32).to_le_bytes());
    }
    for fr in &frames {
        out.extend_from_slice(fr);
    }
    Ok(out)
}

thread_local! {
    /// Each decoding thread's zstd context, made once and reused for every blob it decodes.
    static DECOMPRESSOR: std::cell::RefCell<Option<zstd::bulk::Decompressor<'static>>> =
        const { std::cell::RefCell::new(None) };
}

/// Decode an FBZC blob on the CPU into `out` (exactly `total` bytes): decompress every chunk into
/// `scratch`, then undo the filter (unfiltered blobs decompress straight into `out`). The zstd
/// context is the calling thread's, reused. (The GPU path decompresses with nvCOMP and undoes the filter in
/// a kernel; the bytes are identical.)
pub fn decode_into(b: &[u8], out: &mut [u8], scratch: &mut Vec<u8>) -> Result<Header> {
    let h = parse(b)?;
    if out.len() != h.total {
        return Err(Error::Format(format!(
            "output {} != {} bytes",
            out.len(),
            h.total
        )));
    }
    // Filter::None: chunks decompress straight into `out`; the others into `scratch`, then unfiltered.
    let direct = matches!(h.filter, Filter::None);
    if !direct && scratch.len() < h.total {
        scratch.resize(h.total, 0); // (grown, never shrunk: zeroed once, not per blob)
    }
    DECOMPRESSOR.with(|cell| -> Result<()> {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(zstd::bulk::Decompressor::new().map_err(|e| Error::Zstd(e.to_string()))?);
        }
        let dz = slot.as_mut().expect("set above");
        for (i, r) in h.frames.iter().enumerate() {
            let (a, n) = (i * h.chunk, h.chunk_len(i));
            let dst = if direct {
                &mut out[a..a + n]
            } else {
                &mut scratch[a..a + n]
            };
            let got = dz
                .decompress_to_buffer(&b[r.clone()], dst)
                .map_err(|e| Error::Zstd(format!("chunk {i}: {e}")))?;
            if got != n {
                return Err(Error::Format(format!(
                    "chunk {i}: {got} bytes, expected {n}"
                )));
            }
        }
        Ok(())
    })?;
    if direct {
        return Ok(h);
    }
    undo_filter(h.filter, &mut scratch[..h.total], out)?;
    Ok(h)
}

/// Whether `frame` is one well-formed zstd frame (no dictionary) of `content` decoded bytes: its magic,
/// header (with the content size stated), and a chain of block headers that ends exactly at the frame's end.
/// A cheap structural check that needs no decompression; it cannot see damage inside a compressed block.
/// A GPU decompressor can fault on a malformed frame, so the GPU path checks each frame with this first.
pub fn zstd_frame_ok(frame: &[u8], content: usize) -> bool {
    const MAGIC: u32 = 0xFD2F_B528;
    if frame.len() < 6 || u32::from_le_bytes(frame[..4].try_into().unwrap()) != MAGIC {
        return false;
    }
    let d = frame[4];
    let (fcs_flag, single, reserved, checksum, dict) =
        (d >> 6, d & 0x20 != 0, d & 0x08 != 0, d & 0x04 != 0, d & 3);
    if reserved || dict != 0 {
        return false;
    }
    let mut at = 5 + usize::from(!single);
    let fcs_len = match fcs_flag {
        0 if single => 1,
        0 => return false, // (the size is not stated)
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let Some(fcs) = frame.get(at..at + fcs_len) else {
        return false;
    };
    let mut v = 0u64;
    for (i, b) in fcs.iter().enumerate() {
        v |= u64::from(*b) << (8 * i);
    }
    if fcs_len == 2 {
        v += 256;
    }
    if v != content as u64 {
        return false;
    }
    at += fcs_len;
    let end = frame.len().saturating_sub(if checksum { 4 } else { 0 });
    loop {
        let Some(h) = frame.get(at..at + 3) else {
            return false;
        };
        let h = u32::from(h[0]) | u32::from(h[1]) << 8 | u32::from(h[2]) << 16;
        let (last, kind, size) = (h & 1 != 0, (h >> 1) & 3, (h >> 3) as usize);
        at += 3;
        at += match kind {
            0 | 2 => size,
            1 => 1,
            _ => return false,
        };
        if size > 128 << 10 || at > end {
            return false;
        }
        if last {
            return at == end;
        }
    }
}

/// Decode to a new vector (see [`decode_into`]).
pub fn decode(b: &[u8]) -> Result<Vec<u8>> {
    let total = parse(b)?.total;
    let mut out = vec![0u8; total];
    decode_into(b, &mut out, &mut Vec::new())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zstd_frames_are_checked_structurally() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i / 7) as u8).collect();
        let blob = encode(&data, Filter::Shuffle { elem: 4 }, 1024, 3).unwrap();
        let h = parse(&blob).unwrap();
        for (i, f) in h.frames.iter().enumerate() {
            assert!(zstd_frame_ok(&blob[f.clone()], h.chunk_len(i)));
            assert!(!zstd_frame_ok(&blob[f.clone()], h.chunk_len(i) + 1));
            assert!(!zstd_frame_ok(&blob[f.start..f.end - 1], h.chunk_len(i)));
            let mut bad = blob[f.clone()].to_vec();
            bad[0] ^= 1;
            assert!(!zstd_frame_ok(&bad, h.chunk_len(i)));
        }
        assert!(!zstd_frame_ok(&[], 0));
    }

    #[test]
    fn shuffle_round_trip() {
        for elem in [1usize, 2, 3, 4, 8, 12] {
            let data: Vec<u8> = (0..elem * 1001).map(|i| (i * 31 + i / 7) as u8).collect();
            let mut f = apply_filter(Filter::Shuffle { elem }, &data).unwrap();
            let mut out = vec![0u8; data.len()];
            undo_filter(Filter::Shuffle { elem }, &mut f, &mut out).unwrap();
            assert_eq!(out, data, "elem {elem}");
        }
    }
}

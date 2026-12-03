//! Matroska/WebM fix-up: libavformat reports a packet's `pos` as the start of its (Simple)Block payload,
//! which begins with a block header (track number vint, 16-bit timecode, flags) and, for laced
//! blocks, lace sizes. Rewrite `pos` to the first byte of each frame's data.
use crate::Packets;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

#[derive(Debug, thiserror::Error)]
pub enum BlockError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("malformed Matroska block at byte {0}")]
    Malformed(u64),
    #[error("block at byte {pos}: {got} laced frames but the demuxer reported {want}")]
    LaceCount { pos: u64, got: usize, want: usize },
}

/// Read an EBML variable-length integer; returns (value, length in bytes).
fn vint(b: &[u8]) -> Option<(u64, usize)> {
    let first = *b.first()?;
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || b.len() < len {
        return None;
    }
    let mut v = (first as u64) & (0xff >> len);
    for &x in &b[1..len] {
        v = (v << 8) | x as u64;
    }
    Some((v, len))
}

/// Signed EBML lace delta.
fn svint(b: &[u8]) -> Option<(i64, usize)> {
    let (v, len) = vint(b)?;
    Some((v as i64 - ((1i64 << (7 * len - 1)) - 1), len))
}

/// Frame byte offsets (relative to the block payload start) for one block holding `n` frames.
fn frame_offsets(hdr: &[u8], n: usize, sizes: &[u32], at: u64) -> Result<Vec<u64>, BlockError> {
    let bad = || BlockError::Malformed(at);
    let (_, tl) = vint(hdr).ok_or_else(bad)?;
    let flags = *hdr.get(tl + 2).ok_or_else(bad)?;
    let mut i = tl + 3;
    let lacing = (flags >> 1) & 3;
    if lacing == 0 {
        return if n == 1 {
            Ok(vec![i as u64])
        } else {
            Err(BlockError::LaceCount {
                pos: at,
                got: 1,
                want: n,
            })
        };
    }
    let count = *hdr.get(i).ok_or_else(bad)? as usize + 1;
    i += 1;
    if count != n {
        return Err(BlockError::LaceCount {
            pos: at,
            got: count,
            want: n,
        });
    }
    match lacing {
        1 => {
            // Xiph lacing: each of the first count-1 sizes is a run of 255s plus a final byte.
            for _ in 0..count - 1 {
                loop {
                    let b = *hdr.get(i).ok_or_else(bad)?;
                    i += 1;
                    if b != 255 {
                        break;
                    }
                }
            }
        }
        3 => {
            let (_, l) = vint(&hdr[i..]).ok_or_else(bad)?;
            i += l;
            for _ in 1..count - 1 {
                let (_, l) = svint(&hdr[i..]).ok_or_else(bad)?;
                i += l;
            }
        }
        _ => {} // fixed-size lacing: no size fields
    }
    // Frame sizes come from the demuxer (it already decoded the lace); just lay them out.
    let mut offs = Vec::with_capacity(n);
    let mut o = i as u64;
    for &s in sizes {
        offs.push(o);
        o += s as u64;
    }
    Ok(offs)
}

/// Rewrite every packet's `pos` from block-payload start to frame-data start.
pub fn fix_positions<F: Read + Seek>(f: &mut F, p: &mut Packets) -> Result<(), BlockError> {
    let mut groups: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, &pos) in p.pos.iter().enumerate() {
        groups.entry(pos).or_default().push(i);
    }
    let mut hdr = vec![0u8; 4096];
    for (pos, idx) in groups {
        f.seek(SeekFrom::Start(pos))?;
        let n = f.read(&mut hdr)?;
        let sizes: Vec<u32> = idx.iter().map(|&i| p.size[i]).collect();
        let offs = frame_offsets(&hdr[..n], idx.len(), &sizes, pos)?;
        for (&i, o) in idx.iter().zip(offs) {
            p.pos[i] = pos + o;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unlaced_block() {
        // track 1 (0x81), timecode 0, flags 0x80 (key, no lacing)
        assert_eq!(
            frame_offsets(&[0x81, 0, 0, 0x80, 9, 9], 1, &[2], 0).unwrap(),
            vec![4]
        );
    }

    #[test]
    fn xiph_laced_block() {
        // flags 0x02 = Xiph lacing; 3 frames; sizes 300 (255+45), 10; last implicit 5
        let hdr = [0x81, 0, 0, 0x02, 2, 255, 45, 10];
        assert_eq!(
            frame_offsets(&hdr, 3, &[300, 10, 5], 0).unwrap(),
            vec![8, 308, 318]
        );
    }

    #[test]
    fn ebml_and_fixed_laced_blocks() {
        // EBML lacing (flags 0x06): 3 frames, first size vint 0x81 (=1), one signed delta 0xbf (=0)
        let hdr = [0x81, 0, 0, 0x06, 2, 0x81, 0xbf];
        assert_eq!(
            frame_offsets(&hdr, 3, &[1, 1, 1], 0).unwrap(),
            vec![7, 8, 9]
        );
        // Fixed lacing (flags 0x04): 2 frames
        assert_eq!(
            frame_offsets(&[0x81, 0, 0, 0x04, 1], 2, &[4, 4], 0).unwrap(),
            vec![5, 9]
        );
    }
}

//! Blosc (version 1 format) decompression for the compressors and filters forebay reads: LZ4 (and LZ4HC) and Zstandard
//! blocks, no shuffle or byte shuffle. BloscLZ, Snappy and zlib blocks, and bit shuffle, are refused.
//!
//! Format: a 16-byte header (version, compressor version, flags, type size, then little-endian `u32` uncompressed
//! bytes, block size and compressed bytes), then (unless the buffer is a plain copy) one `i32` start per block and
//! the blocks. A block is split into one stream per byte of the type when the compressor splits (flag `0x10` clear,
//! type size at most 16, at least 128 elements, not the last partial block); each stream is a little-endian `i32`
//! length and its bytes, stored raw when the length equals the stream's size.

const HEADER: usize = 16;
const DOSHUFFLE: u8 = 0x1;
const MEMCPYED: u8 = 0x2;
const DOBITSHUFFLE: u8 = 0x4;
const DONT_SPLIT: u8 = 0x10;
const MAX_SPLITS: usize = 16;
const MIN_BUFFERSIZE: usize = 128;

/// The compressor of a Blosc buffer (header flags bits 5-7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Compressor {
    Lz4,
    Zstd,
}

fn le32(b: &[u8], at: usize) -> Result<usize, String> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()) as usize)
        .ok_or_else(|| "blosc buffer is cut short".to_string())
}

/// The uncompressed size of a Blosc buffer, from its header.
pub fn uncompressed_len(src: &[u8]) -> Result<usize, String> {
    if src.len() < HEADER {
        return Err("blosc buffer is cut short".into());
    }
    le32(src, 4)
}

/// Decompress a Blosc buffer into `dst`, which must be its uncompressed size ([`uncompressed_len`]).
pub fn decompress_into(src: &[u8], dst: &mut [u8]) -> Result<(), String> {
    if src.len() < HEADER {
        return Err("blosc buffer is cut short".into());
    }
    let (version, flags, typesize) = (src[0], src[2], src[3].max(1) as usize);
    if version == 0 || version > 2 {
        return Err(format!(
            "blosc format version {version} (forebay reads 1 and 2)"
        ));
    }
    let (nbytes, blocksize, cbytes) = (le32(src, 4)?, le32(src, 8)?, le32(src, 12)?);
    if dst.len() != nbytes {
        return Err(format!(
            "blosc buffer holds {nbytes} bytes, expected {}",
            dst.len()
        ));
    }
    if cbytes > src.len() {
        return Err("blosc buffer is cut short".into());
    }
    if flags & MEMCPYED != 0 {
        let data = src
            .get(HEADER..HEADER + nbytes)
            .ok_or("blosc buffer is cut short")?;
        dst.copy_from_slice(data);
        return Ok(());
    }
    if flags & DOBITSHUFFLE != 0 {
        return Err("blosc bit shuffle is not supported (byte shuffle and no shuffle are)".into());
    }
    let compressor = match flags >> 5 {
        1 => Compressor::Lz4,
        4 => Compressor::Zstd,
        0 => return Err("blosc BloscLZ blocks are not supported (LZ4 and Zstandard are)".into()),
        2 => return Err("blosc Snappy blocks are not supported (LZ4 and Zstandard are)".into()),
        3 => return Err("blosc zlib blocks are not supported (LZ4 and Zstandard are)".into()),
        c => return Err(format!("blosc compressor {c}")),
    };
    if nbytes == 0 {
        return Ok(());
    }
    if blocksize == 0 {
        return Err("blosc block size 0".into());
    }
    let shuffle = flags & DOSHUFFLE != 0;
    let dont_split = flags & DONT_SPLIT != 0;
    let nblocks = nbytes.div_ceil(blocksize);
    let mut tmp = vec![0u8; if shuffle { blocksize } else { 0 }];
    for b in 0..nblocks {
        let start = le32(src, HEADER + 4 * b)?;
        let bsize = blocksize.min(nbytes - b * blocksize);
        let leftover = bsize < blocksize;
        let out = &mut dst[b * blocksize..b * blocksize + bsize];
        let target: &mut [u8] = if shuffle { &mut tmp[..bsize] } else { out };
        let nsplits = if !dont_split
            && typesize <= MAX_SPLITS
            && blocksize / typesize >= MIN_BUFFERSIZE
            && !leftover
        {
            typesize
        } else {
            1
        };
        let neblock = bsize / nsplits;
        let mut at = start;
        for j in 0..nsplits {
            let n = le32(src, at)?;
            at += 4;
            let stream = src.get(at..at + n).ok_or("blosc block is cut short")?;
            let out = &mut target[j * neblock..(j + 1) * neblock];
            if n == neblock {
                out.copy_from_slice(stream);
            } else {
                let got = match compressor {
                    Compressor::Lz4 => lz4_flex::block::decompress_into(stream, out)
                        .map_err(|e| format!("blosc lz4 block: {e}"))?,
                    Compressor::Zstd => zstd::bulk::decompress_to_buffer(stream, out)
                        .map_err(|e| format!("blosc zstd block: {e}"))?,
                };
                if got != neblock {
                    return Err(format!("blosc block holds {got} bytes, expected {neblock}"));
                }
            }
            at += n;
        }
        if shuffle {
            unshuffle(typesize, &tmp[..bsize], out);
        }
    }
    Ok(())
}

/// Decompress a Blosc buffer.
pub fn decompress(src: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; uncompressed_len(src)?];
    decompress_into(src, &mut out)?;
    Ok(out)
}

/// Undo Blosc's byte shuffle of one block: byte `i` of every element was stored together.
fn unshuffle(typesize: usize, src: &[u8], dst: &mut [u8]) {
    let n = src.len() / typesize;
    for i in 0..typesize {
        let plane = &src[i * n..(i + 1) * n];
        for (j, &v) in plane.iter().enumerate() {
            dst[j * typesize + i] = v;
        }
    }
    let tail = n * typesize;
    dst[tail..].copy_from_slice(&src[tail..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-block Blosc buffer, split into `typesize` streams when `split`, each stream compressed with LZ4.
    fn lz4_buffer(data: &[u8], typesize: usize, shuffle: bool, split: bool) -> Vec<u8> {
        let mut block = data.to_vec();
        if shuffle {
            let n = data.len() / typesize;
            for i in 0..typesize {
                for j in 0..n {
                    block[i * n + j] = data[j * typesize + i];
                }
            }
        }
        let nsplits = if split { typesize } else { 1 };
        let mut flags = 1 << 5;
        if shuffle {
            flags |= DOSHUFFLE;
        }
        if !split {
            flags |= DONT_SPLIT;
        }
        let mut out = vec![2, 1, flags, typesize as u8];
        out.extend((data.len() as u32).to_le_bytes());
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(0u32.to_le_bytes()); // (cbytes, patched below)
        out.extend(((HEADER + 4) as u32).to_le_bytes());
        let ne = block.len() / nsplits;
        for j in 0..nsplits {
            let c = lz4_flex::block::compress(&block[j * ne..(j + 1) * ne]);
            out.extend((c.len() as u32).to_le_bytes());
            out.extend(c);
        }
        let n = out.len() as u32;
        out[12..16].copy_from_slice(&n.to_le_bytes());
        out
    }

    #[test]
    fn shuffled_split_and_plain_buffers_round_trip() {
        let data: Vec<u8> = (0..4096u32).flat_map(|i| (i % 97).to_le_bytes()).collect();
        for (shuffle, split) in [(true, true), (true, false), (false, false), (false, true)] {
            let b = lz4_buffer(&data, 4, shuffle, split);
            assert_eq!(
                decompress(&b).unwrap(),
                data,
                "shuffle {shuffle} split {split}"
            );
        }
    }

    #[test]
    fn a_copied_buffer_and_unsupported_compressors() {
        let data = b"abcdefgh".to_vec();
        let mut b = vec![2, 1, MEMCPYED, 1];
        for v in [8u32, 8, 24] {
            b.extend(v.to_le_bytes());
        }
        b.extend(&data);
        assert_eq!(decompress(&b).unwrap(), data);
        let mut z = b.clone();
        z[2] = 0; // (BloscLZ)
        assert!(decompress(&z).unwrap_err().contains("BloscLZ"));
    }
}

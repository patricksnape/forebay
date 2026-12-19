//! A Zarr v3 array indexed in place by `forebay.index.zarr`: one array of every row, its chunks Zstandard or Blosc
//! compressed (then byte-swapped when stored big-endian), and a chunk the store does not hold is the array's fill
//! value. Its rows are windows ([`WindowSpec`]): each row's origin follows from the row number.
use forebay_core::Buf;
use forebay_io::Read;

use crate::store::{ArrayLayout, ChunkKey, ChunkStore, Grid, Out};
use crate::{Error, Result};

/// A bytes-to-bytes codec of the array, as written (decoding runs them in reverse).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    Zstd,
    Blosc,
}

/// How chunk coordinates name a chunk's key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyEncoding {
    /// `c/0/1/2` (Zarr v3's default; `.` or `/` between coordinates).
    Default(char),
    /// `0.1.2` (the v2 encoding).
    V2(char),
}

/// A chunked array: its grid, element layout, codecs and where each chunk is.
#[derive(Debug, Clone)]
pub struct ArraySpec {
    pub shape: Vec<u64>,
    pub chunks: Vec<u64>,
    /// Bytes per element.
    pub item: usize,
    /// Elements stored big-endian (swapped to little-endian when decoded).
    pub big_endian: bool,
    pub codecs: Vec<Codec>,
    /// One element of the fill value, little-endian.
    pub fill: Vec<u8>,
    /// The array's directory in the store (an object name prefix: chunk keys follow it after a `/`).
    pub root: String,
    pub keys: KeyEncoding,
    /// Each chunk's stored bytes, in C order over the chunk grid (`None`: the store has no such chunk).
    pub lens: Vec<Option<u64>>,
}

impl ArraySpec {
    /// The decoded bytes of one chunk.
    pub fn chunk_bytes(&self) -> u64 {
        self.chunks.iter().product::<u64>() * self.item as u64
    }

    fn key(&self, coords: &[u64]) -> String {
        let join = |sep: char| {
            coords
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(&sep.to_string())
        };
        match self.keys {
            KeyEncoding::Default(_) if coords.is_empty() => format!("{}/c", self.root),
            KeyEncoding::Default(sep) => format!("{}/c{sep}{}", self.root, join(sep)),
            KeyEncoding::V2(_) if coords.is_empty() => format!("{}/0", self.root),
            KeyEncoding::V2(sep) => format!("{}/{}", self.root, join(sep)),
        }
    }

    /// A chunk's decoded elements (little-endian) from its stored bytes.
    pub fn decode(&self, stored: &[u8]) -> std::result::Result<Vec<u8>, String> {
        let want = self.chunk_bytes() as usize;
        let mut b = stored.to_vec();
        for c in self.codecs.iter().rev() {
            b = match c {
                Codec::Zstd => {
                    zstd::bulk::decompress(&b, want).map_err(|e| format!("zstd: {e}"))?
                }
                Codec::Blosc => forebay_codec::blosc::decompress(&b)?,
            };
        }
        if b.len() != want {
            return Err(format!(
                "a chunk decodes to {} bytes, expected {want}",
                b.len()
            ));
        }
        if self.big_endian && self.item > 1 {
            for e in b.chunks_exact_mut(self.item) {
                e.reverse();
            }
        }
        Ok(b)
    }
}

/// The windows: each row's origin, from the row number (C order over the origins), and the window's size.
#[derive(Debug, Clone)]
pub struct WindowSpec {
    pub size: Vec<u64>,
    pub start: Vec<u64>,
    pub stride: Vec<u64>,
    /// Origins along each dimension.
    pub counts: Vec<u64>,
}

impl WindowSpec {
    /// Row `row`'s origin.
    pub fn origin(&self, row: u64, out: &mut [i64]) {
        let mut r = row;
        for d in (0..self.counts.len()).rev() {
            out[d] = (self.start[d] + (r % self.counts[d]) * self.stride[d]) as i64;
            r /= self.counts[d];
        }
    }

    pub fn len(&self) -> u64 {
        self.counts.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Elements per window.
    pub fn elements(&self) -> u64 {
        self.size.iter().product()
    }
}

/// A Zarr array as a chunk store: one array (delivered as bytes), shared by every row.
pub struct Zarr {
    spec: ArraySpec,
    grid: Grid,
    arrays: Vec<ArrayLayout>,
}

impl Zarr {
    /// The store of `spec`, whose windows `window` must lie inside it.
    pub fn new(spec: ArraySpec, window: &WindowSpec) -> Result<Zarr> {
        let n = spec.shape.len();
        if [&window.size, &window.start, &window.stride, &window.counts]
            .iter()
            .any(|v| v.len() != n)
        {
            return Err(Error::Other(
                "zarr: the window and the array have different dimensions".into(),
            ));
        }
        if spec.fill.len() != spec.item {
            return Err(Error::Other(
                "zarr: the fill value is not one element".into(),
            ));
        }
        let grid = Grid::new(spec.shape.clone(), spec.chunks.clone(), false)
            .map_err(|e| Error::Other(format!("zarr: {e}")))?;
        if spec.lens.len() as u64 != grid.len() {
            return Err(Error::Other(format!(
                "zarr: {} chunk sizes for a grid of {} chunks",
                spec.lens.len(),
                grid.len()
            )));
        }
        for d in 0..n {
            let last = window.start[d]
                + window.counts[d].saturating_sub(1) * window.stride[d]
                + window.size[d];
            if window.size[d] == 0 || last > spec.shape[d] {
                return Err(Error::Other(format!(
                    "zarr: windows along dimension {d} end at {last}, past the array's {}",
                    spec.shape[d]
                )));
            }
        }
        let arrays = vec![ArrayLayout {
            elem: spec.item,
            lead: 1,
            fill: spec.fill.clone(),
            pad: spec.fill.clone(),
            out: Out::Bytes,
            intensity: None,
        }];
        Ok(Zarr { spec, grid, arrays })
    }
}

impl ChunkStore for Zarr {
    fn arrays(&self) -> &[ArrayLayout] {
        &self.arrays
    }

    fn grid(&self, _row: u64) -> &Grid {
        &self.grid
    }

    fn key(&self, _row: u64, chunk: u64) -> ChunkKey {
        (0, chunk)
    }

    fn stored(&self, (_, c): ChunkKey) -> bool {
        self.spec.lens[c as usize].is_some()
    }

    fn reads(&self, (_, c): ChunkKey, out: &mut Vec<Read>) {
        if let Some(len) = self.spec.lens[c as usize] {
            let mut coords = vec![0u64; self.grid.axes()];
            let mut r = c;
            for d in (0..coords.len()).rev() {
                coords[d] = r % self.grid.counts[d];
                r /= self.grid.counts[d];
            }
            let key = self.spec.key(&coords);
            out.push(Read::new(key.trim_start_matches('/').to_string(), 0..len));
        }
    }

    fn row_reads(&self, _row: u64) -> Vec<Read> {
        Vec::new()
    }

    fn row_bytes(&self, _row: u64) -> u64 {
        0
    }

    fn decoded_bytes(&self, _key: ChunkKey) -> u64 {
        self.spec.chunk_bytes()
    }

    fn decode(
        &self,
        _key: ChunkKey,
        stored: &[Buf],
        out: &mut [Vec<u8>],
        _scratch: &mut Vec<u8>,
    ) -> std::result::Result<(), String> {
        out[0] = self.spec.decode(&stored[0])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::cut;

    /// A 2-D array of 6 x 5 int16 elements, chunks of 4 x 2, element (i, j) = 10 i + j; chunk (0, 2) missing.
    fn array() -> (ArraySpec, Vec<Option<Vec<u8>>>) {
        let a = ArraySpec {
            shape: vec![6, 5],
            chunks: vec![4, 2],
            item: 2,
            big_endian: false,
            codecs: vec![],
            fill: 7i16.to_le_bytes().to_vec(),
            root: "/x".into(),
            keys: KeyEncoding::Default('/'),
            lens: vec![Some(16); 6],
        };
        let mut chunks = Vec::new();
        for ci in 0..2u64 {
            for cj in 0..3u64 {
                let mut b = Vec::new();
                for i in 0..4 {
                    for j in 0..2 {
                        b.extend(((10 * (ci * 4 + i) + cj * 2 + j) as i16).to_le_bytes());
                    }
                }
                chunks.push(((ci, cj) != (0, 2)).then_some(b));
            }
        }
        (a, chunks)
    }

    #[test]
    fn a_window_is_cut_from_the_chunks_it_overlaps_and_missing_chunks_are_the_fill_value() {
        let (a, chunks) = array();
        let w = WindowSpec {
            size: vec![3, 3],
            start: vec![0, 0],
            stride: vec![1, 1],
            counts: vec![4, 3],
        };
        let z = Zarr::new(a.clone(), &w).unwrap();
        let mut origin = [0i64; 2];
        w.origin(8, &mut origin); // (row 8: origin (2, 2))
        assert_eq!(origin, [2, 2]);
        let mut ks = Vec::new();
        z.grid(8).chunks_of(&origin, &w.size, &mut ks);
        assert_eq!(ks, vec![1, 2, 4, 5]);
        let mut out = vec![0u8; 9 * 2];
        for &k in &ks {
            cut(
                z.grid(8),
                k,
                &z.arrays()[0],
                chunks[k as usize].as_deref(),
                &origin,
                &w.size,
                &mut out,
            );
        }
        let got: Vec<i16> = out
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        // (column 4 of rows 2-3 lies in chunk (0, 2), missing: the fill value 7)
        assert_eq!(got, vec![22, 23, 7, 32, 33, 7, 42, 43, 44]);
        assert_eq!(a.key(&[1, 2]), "/x/c/1/2");
    }

    #[test]
    fn big_endian_chunks_are_swapped_and_sizes_checked() {
        let (mut a, _) = array();
        a.big_endian = true;
        let stored: Vec<u8> = (0..8i16).flat_map(|v| v.to_be_bytes()).collect();
        let d = a.decode(&stored).unwrap();
        assert_eq!(&d[..4], &[0, 0, 1, 0]);
        assert!(a.decode(&stored[..4]).is_err());
        a.codecs = vec![Codec::Zstd];
        let z = zstd::bulk::compress(&stored, 3).unwrap();
        assert_eq!(a.decode(&z).unwrap(), d);
    }
}

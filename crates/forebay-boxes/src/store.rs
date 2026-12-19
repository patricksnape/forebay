//! Chunked arrays: the [`ChunkStore`] interface the box engine reads through, an array's chunk [`Grid`], and
//! [`cut`], which copies the part of a decoded chunk a box overlaps into the box.
//!
//! A store holds one or more arrays per row (a volume's image and label) over the same chunk grid, or one array
//! shared by every row (a Zarr array whose rows are windows). A chunk is named by a [`ChunkKey`]: rows that share an
//! array share its chunks' keys, so a step reads and decodes such a chunk once.
use forebay_core::Buf;
use forebay_io::Read;
use forebay_runtime::device::DType;

/// The most axes a box has.
pub const MAX_AXES: usize = 8;

/// A chunk of a store: `(row, chunk)`, where `row` is the row whose array holds it (0 for a store of one array) and
/// `chunk` its index in C order over that array's chunk grid.
pub type ChunkKey = (u64, u64);

/// A decoded chunk: each array's elements, `[lead, *extent]`, little-endian.
pub type Decoded = Vec<Vec<u8>>;

/// An array's chunk grid along the box axes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grid {
    pub shape: Vec<u64>,
    pub chunk: Vec<u64>,
    /// Chunks along each axis.
    pub counts: Vec<u64>,
    /// Whether an edge chunk holds only the elements inside the array (volumes) rather than a whole chunk whose
    /// elements past the edge are padding (Zarr).
    pub clipped: bool,
}

impl Grid {
    /// The grid of an array of `shape` in chunks of `chunk`.
    pub fn new(shape: Vec<u64>, chunk: Vec<u64>, clipped: bool) -> Result<Grid, String> {
        if shape.len() != chunk.len() {
            return Err(format!(
                "a shape of {} axes in chunks of {}",
                shape.len(),
                chunk.len()
            ));
        }
        if shape.len() > MAX_AXES {
            return Err(format!(
                "an array of {} axes (at most {MAX_AXES})",
                shape.len()
            ));
        }
        if chunk.contains(&0) {
            return Err("an empty chunk".into());
        }
        let counts = shape
            .iter()
            .zip(&chunk)
            .map(|(&s, &c)| s.div_ceil(c))
            .collect();
        Ok(Grid {
            shape,
            chunk,
            counts,
            clipped,
        })
    }

    pub fn axes(&self) -> usize {
        self.shape.len()
    }

    /// Chunks in the grid.
    pub fn len(&self) -> u64 {
        self.counts.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Chunk `idx`'s first element and its stored extent, per axis.
    pub fn chunk_box(&self, idx: u64) -> ([u64; MAX_AXES], [u64; MAX_AXES]) {
        let n = self.axes();
        let (mut o, mut e) = ([0u64; MAX_AXES], [0u64; MAX_AXES]);
        let mut r = idx;
        for d in (0..n).rev() {
            let c = r % self.counts[d];
            r /= self.counts[d];
            o[d] = c * self.chunk[d];
            e[d] = if self.clipped {
                self.chunk[d].min(self.shape[d] - o[d])
            } else {
                self.chunk[d]
            };
        }
        (o, e)
    }

    /// Elements per array position of chunk `idx` (its stored extent's product).
    pub fn chunk_elements(&self, idx: u64) -> u64 {
        let (_, e) = self.chunk_box(idx);
        e[..self.axes()].iter().product()
    }

    /// The chunks a box `[origin, origin + size)` overlaps inside the array, in C order (none when it lies wholly
    /// outside).
    pub fn chunks_of(&self, origin: &[i64], size: &[u64], out: &mut Vec<u64>) {
        let n = self.axes();
        let (mut lo, mut hi) = ([0u64; MAX_AXES], [0u64; MAX_AXES]);
        for d in 0..n {
            let a = origin[d].max(0);
            let b = (origin[d] + size[d] as i64).min(self.shape[d] as i64);
            if a >= b {
                return;
            }
            lo[d] = a as u64 / self.chunk[d];
            hi[d] = (b as u64).div_ceil(self.chunk[d]);
        }
        let mut at = lo;
        loop {
            out.push((0..n).fold(0, |i, d| i * self.counts[d] + at[d]));
            let mut d = n;
            loop {
                if d == 0 {
                    return;
                }
                d -= 1;
                at[d] += 1;
                if at[d] < hi[d] {
                    break;
                }
                at[d] = lo[d];
            }
        }
    }
}

/// How a store's array is delivered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Out {
    /// A tensor `[B, *lead, *box]` of `dtype`.
    Typed { dtype: DType, lead: Vec<i64> },
    /// The batch's bytes as one `uint8` tensor `[B * box bytes]` (the caller views them as the array's type).
    Bytes,
}

/// One array of a store: its element layout and what fills the places a chunk does not.
#[derive(Debug, Clone, PartialEq)]
pub struct ArrayLayout {
    /// Bytes per element.
    pub elem: usize,
    /// Elements per position of the box axes (channels, stored first).
    pub lead: usize,
    /// One element of an unstored chunk, little-endian.
    pub fill: Vec<u8>,
    /// One element outside the array (a box larger than its array), little-endian.
    pub pad: Vec<u8>,
    pub out: Out,
    /// Map the delivered values to float32 (the image of a volume).
    pub intensity: Option<Intensity>,
}

impl ArrayLayout {
    /// Bytes of one box of `elements` positions.
    pub fn box_bytes(&self, elements: usize) -> usize {
        self.lead * elements * self.elem
    }
}

/// `(v - a_min) / (a_max - a_min) * (b_max - b_min) + b_min` in float32, clipped to the output range when `clip`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Intensity {
    pub a_min: f64,
    pub a_max: f64,
    pub b_min: f64,
    pub b_max: f64,
    pub clip: bool,
}

impl Intensity {
    /// (a0, scale, b0, lo, hi) as the kernel takes them.
    pub fn coefficients(&self) -> (f32, f32, f32, f32, f32) {
        let scale = (self.b_max - self.b_min) / (self.a_max - self.a_min);
        let (lo, hi) = (self.b_min.min(self.b_max), self.b_min.max(self.b_max));
        (
            self.a_min as f32,
            scale as f32,
            self.b_min as f32,
            lo as f32,
            hi as f32,
        )
    }

    /// The stored values `src` (`dtype`) mapped into `dst`, as the GPU kernel does.
    pub fn apply(&self, src: &[u8], dtype: DType, dst: &mut [f32]) {
        let (a0, scale, b0, lo, hi) = self.coefficients();
        let map = |x: f32| {
            let y = (x - a0) * scale + b0;
            if self.clip { y.clamp(lo, hi) } else { y }
        };
        let e = dtype.size();
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(e)) {
            let x = match dtype {
                DType::U8 | DType::Bool => c[0] as f32,
                DType::I16 => i16::from_le_bytes([c[0], c[1]]) as f32,
                DType::U16 => u16::from_le_bytes([c[0], c[1]]) as f32,
                DType::F16 => half_to_f32(u16::from_le_bytes([c[0], c[1]])),
                DType::BF16 => f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16),
                DType::I32 => i32::from_le_bytes(c.try_into().unwrap()) as f32,
                DType::F32 => f32::from_le_bytes(c.try_into().unwrap()),
                DType::I64 => i64::from_le_bytes(c.try_into().unwrap()) as f32,
                DType::F64 => f64::from_le_bytes(c.try_into().unwrap()) as f32,
            };
            *d = map(x);
        }
    }
}

/// The float value of IEEE half bits.
fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (exp, man) = ((h >> 10) & 0x1f, (h & 0x3ff) as f32);
    sign * match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

/// A chunked array store: the box engine reads its chunks through this. Every method is a pure function of the
/// store's index (opened before the engine starts), so the engine plans its reads and pool before any chunk is read.
pub trait ChunkStore: Send + Sync {
    /// The arrays a box is cut from, in delivery order.
    fn arrays(&self) -> &[ArrayLayout];
    /// Row `row`'s chunk grid.
    fn grid(&self, row: u64) -> &Grid;
    /// The key of chunk `chunk` of row `row`'s array.
    fn key(&self, row: u64, chunk: u64) -> ChunkKey;
    /// Whether the store holds the chunk (otherwise every element of it is its array's fill value).
    fn stored(&self, key: ChunkKey) -> bool;
    /// A stored chunk's reads: one per array, in [`ChunkStore::arrays`] order.
    fn reads(&self, key: ChunkKey, out: &mut Vec<Read>);
    /// A row's whole blobs (what a window plan makes resident for it).
    fn row_reads(&self, row: u64) -> Vec<Read>;
    /// A row's stored bytes (what sizes a window plan's blocks).
    fn row_bytes(&self, row: u64) -> u64;
    /// A chunk's decoded bytes over every array (its size in the decoded pool).
    fn decoded_bytes(&self, key: ChunkKey) -> u64;
    /// Decode a stored chunk's blobs (one per array) into `out` (one buffer per array, resized here).
    fn decode(
        &self,
        key: ChunkKey,
        stored: &[Buf],
        out: &mut [Vec<u8>],
        scratch: &mut Vec<u8>,
    ) -> Result<(), String>;
    /// Whether the chunks are FBZC blobs that the GPU can decompress (nvCOMP zstd) and gather.
    fn fbzc(&self) -> bool {
        false
    }
}

/// Copy the part of chunk `idx` of `grid` (decoded `data` of `layout`, or its fill value when `None`) that the box
/// `[origin, origin + size)` overlaps into the box's buffer `out` (`[lead, *size]`, C order). Places of the box
/// outside the chunk are left as they are.
pub fn cut(
    grid: &Grid,
    idx: u64,
    layout: &ArrayLayout,
    data: Option<&[u8]>,
    origin: &[i64],
    size: &[u64],
    out: &mut [u8],
) {
    let n = grid.axes();
    let e = layout.elem;
    if n == 0 {
        for l in 0..layout.lead {
            let dst = &mut out[l * e..(l + 1) * e];
            match data {
                Some(b) => dst.copy_from_slice(&b[l * e..(l + 1) * e]),
                None => dst.copy_from_slice(&layout.fill),
            }
        }
        return;
    }
    let (c0, ce) = grid.chunk_box(idx);
    let (mut lo, mut hi) = ([0i64; MAX_AXES], [0i64; MAX_AXES]);
    for d in 0..n {
        lo[d] = (c0[d] as i64).max(origin[d]);
        hi[d] = (c0[d] as i64 + ce[d] as i64).min(origin[d] + size[d] as i64);
        if lo[d] >= hi[d] {
            return;
        }
    }
    // (C-order element strides of the chunk and of the box, and each one's elements per lead index)
    let (mut cs, mut bs) = ([1usize; MAX_AXES], [1usize; MAX_AXES]);
    for d in (0..n - 1).rev() {
        cs[d] = cs[d + 1] * ce[d + 1] as usize;
        bs[d] = bs[d + 1] * size[d + 1] as usize;
    }
    let (clead, blead) = (cs[0] * ce[0] as usize, bs[0] * size[0] as usize);
    let run = (hi[n - 1] - lo[n - 1]) as usize * e;
    let src0: usize = (0..n)
        .map(|d| (lo[d] - c0[d] as i64) as usize * cs[d])
        .sum();
    let dst0: usize = (0..n).map(|d| (lo[d] - origin[d]) as usize * bs[d]).sum();
    for l in 0..layout.lead {
        let (mut src, mut dst) = (src0 + l * clead, dst0 + l * blead);
        let mut at = lo;
        loop {
            let to = &mut out[dst * e..dst * e + run];
            match data {
                Some(b) => to.copy_from_slice(&b[src * e..src * e + run]),
                None => {
                    for x in to.chunks_exact_mut(e) {
                        x.copy_from_slice(&layout.fill);
                    }
                }
            }
            // (next run: odometer over every axis but the last, the offsets moved with it)
            let mut d = n - 1;
            let done = loop {
                if d == 0 {
                    break true;
                }
                d -= 1;
                at[d] += 1;
                src += cs[d];
                dst += bs[d];
                if at[d] < hi[d] {
                    break false;
                }
                let back = (hi[d] - lo[d]) as usize;
                src -= back * cs[d];
                dst -= back * bs[d];
                at[d] = lo[d];
            };
            if done {
                break;
            }
        }
    }
}

/// Fill a box's buffer `out` (`[lead, *box]` of `layout`) with its pad value.
pub fn pad(layout: &ArrayLayout, out: &mut [u8]) {
    for x in out.chunks_exact_mut(layout.elem) {
        x.copy_from_slice(&layout.pad);
    }
}

/// `v` in `dtype`'s bytes (little-endian).
pub fn value_bytes(dtype: DType, v: f64) -> Vec<u8> {
    match dtype {
        DType::U8 => vec![v.clamp(0.0, 255.0) as u8],
        DType::Bool => vec![(v != 0.0) as u8],
        DType::I16 => (v as i16).to_le_bytes().to_vec(),
        DType::U16 => (v as u16).to_le_bytes().to_vec(),
        DType::I32 => (v as i32).to_le_bytes().to_vec(),
        DType::F32 => (v as f32).to_le_bytes().to_vec(),
        DType::F16 => half_bits(v as f32).to_le_bytes().to_vec(),
        DType::I64 => (v as i64).to_le_bytes().to_vec(),
        DType::F64 => v.to_le_bytes().to_vec(),
        DType::BF16 => ((v as f32).to_bits() >> 16).to_le_bytes()[..2].to_vec(),
    }
}

/// IEEE half bits of `f` (round toward zero; pad values are small integers in practice).
fn half_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if f == 0.0 || exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(elem: usize, lead: usize) -> ArrayLayout {
        ArrayLayout {
            elem,
            lead,
            fill: vec![7; elem],
            pad: vec![9; elem],
            out: Out::Bytes,
            intensity: None,
        }
    }

    /// The reference cut: element by element.
    fn naive(
        g: &Grid,
        idx: u64,
        l: &ArrayLayout,
        data: Option<&[u8]>,
        origin: &[i64],
        size: &[u64],
        out: &mut [u8],
    ) {
        let n = g.axes();
        let (c0, ce) = g.chunk_box(idx);
        let cn: usize = ce[..n].iter().product::<u64>() as usize;
        let bn: usize = size.iter().product::<u64>() as usize;
        for lead in 0..l.lead {
            for b in 0..bn {
                let mut r = b;
                let mut p = [0i64; MAX_AXES];
                for d in (0..n).rev() {
                    p[d] = origin[d] + (r % size[d] as usize) as i64;
                    r /= size[d] as usize;
                }
                let inside = (0..n).all(|d| p[d] >= c0[d] as i64 && p[d] < (c0[d] + ce[d]) as i64);
                if !inside {
                    continue;
                }
                let mut ci = 0usize;
                for d in 0..n {
                    ci = ci * ce[d] as usize + (p[d] - c0[d] as i64) as usize;
                }
                let (src, dst) = ((lead * cn + ci) * l.elem, (lead * bn + b) * l.elem);
                match data {
                    Some(v) => out[dst..dst + l.elem].copy_from_slice(&v[src..src + l.elem]),
                    None => out[dst..dst + l.elem].copy_from_slice(&l.fill),
                }
            }
        }
    }

    #[test]
    fn a_cut_matches_the_element_by_element_copy_on_every_axis_count() {
        for (shape, chunk, origin, size, clipped) in [
            (vec![13u64], vec![4u64], vec![-2i64], vec![9u64], true),
            (vec![6, 5], vec![4, 2], vec![2, 2], vec![3, 3], false),
            (
                vec![9, 7, 8],
                vec![4, 3, 5],
                vec![-1, 2, 3],
                vec![6, 6, 6],
                true,
            ),
            (
                vec![5, 4, 6, 3],
                vec![2, 3, 4, 2],
                vec![1, 0, 2, 1],
                vec![3, 4, 4, 2],
                false,
            ),
        ] {
            let g = Grid::new(shape.clone(), chunk, clipped).unwrap();
            let l = layout(2, 2);
            let bn: usize = size.iter().product::<u64>() as usize;
            let mut ks = Vec::new();
            g.chunks_of(&origin, &size, &mut ks);
            for (i, &k) in ks.iter().enumerate() {
                let cn = g.chunk_elements(k) as usize;
                let data: Vec<u8> = (0..cn * 2 * 2)
                    .map(|x| (x * 7 + k as usize) as u8)
                    .collect();
                let stored = if i % 3 == 2 { None } else { Some(&data[..]) };
                let (mut a, mut b) = (vec![0u8; bn * 4], vec![0u8; bn * 4]);
                cut(&g, k, &l, stored, &origin, &size, &mut a);
                naive(&g, k, &l, stored, &origin, &size, &mut b);
                assert_eq!(a, b, "{shape:?} chunk {k}");
            }
        }
    }

    #[test]
    fn chunks_of_clips_to_the_array_and_skips_a_box_outside_it() {
        let g = Grid::new(vec![40, 70, 33], vec![32, 32, 32], true).unwrap();
        let mut v = Vec::new();
        g.chunks_of(&[0, 0, 0], &[16, 16, 16], &mut v);
        assert_eq!(v, vec![0]);
        v.clear();
        g.chunks_of(&[20, 20, 20], &[20, 50, 13], &mut v);
        assert_eq!(v.len(), 12);
        v.clear();
        g.chunks_of(&[-20, 0, 0], &[10, 4, 4], &mut v);
        assert!(v.is_empty());
        assert_eq!(g.chunk_box(11).1[..3], [8, 6, 1]);
        assert_eq!(
            value_bytes(DType::I16, -1024.0),
            (-1024i16).to_le_bytes().to_vec()
        );
        assert_eq!(half_bits(1.0), 0x3c00);
    }
}

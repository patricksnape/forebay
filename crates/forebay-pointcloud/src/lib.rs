//! A forebay decoder for point clouds stored as binary little-endian PLY files, one cloud per row.
//!
//! It depends only on `forebay-source`, whose `decoder` module is the extension point, and is the worked example of
//! the guide "Custom formats". Each cloud has its own number of points, so its outputs are
//! ragged:
//!
//! - `points`: float32 `(N, 3)` per cloud (the vertices' `x`, `y`, `z`);
//! - `intensity`: float32 `(N,)` per cloud, with `intensity=True` (the vertices' `intensity`);
//! - `rgb`: float32 `(N, 3)` per cloud, with `rgb=True` (`red`, `green`, `blue`);
//! - `normals`: float32 `(N, 3)` per cloud, with `normals=True` (`nx`, `ny`, `nz`);
//! - `label`: int32 `(N,)` per cloud, with `label=True` (`label` or `segment`).
//!
//! The vertex element comes first in the file; its properties can be any PLY scalar type, read as float32
//! (or int32 for `label`), and properties other than these are skipped.

use forebay_source::decoder::{
    CpuDecoder, DType, DecodeError, Item, Outcome, Output, Registration, Slots, Spec,
};

// --8<-- [start:registration]
/// The decoder as forebay's build lists it: `forebay.Decoder("pointcloud", column=...)` opens it.
pub const REGISTRATION: Registration<PointCloud> = Registration::new(
    "pointcloud",
    "point clouds in binary little-endian PLY: ragged float32 points (N, 3) [intensity, rgb, normals, label]",
    open,
);

fn open(spec: &Spec) -> Result<PointCloud, String> {
    spec.only(&["intensity", "rgb", "normals", "label"])?;
    let intensity = spec.bool("intensity", false)?;
    let rgb = spec.bool("rgb", false)?;
    let normals = spec.bool("normals", false)?;
    let label = spec.bool("label", false)?;
    let mut outputs = vec![Output::ragged("points", DType::F32, &[3])];
    let slot_intensity = intensity.then(|| {
        let i = outputs.len();
        outputs.push(Output::ragged("intensity", DType::F32, &[]));
        i
    });
    let slot_rgb = rgb.then(|| {
        let i = outputs.len();
        outputs.push(Output::ragged("rgb", DType::F32, &[3]));
        i
    });
    let slot_normals = normals.then(|| {
        let i = outputs.len();
        outputs.push(Output::ragged("normals", DType::F32, &[3]));
        i
    });
    let slot_label = label.then(|| {
        let i = outputs.len();
        outputs.push(Output::ragged("label", DType::I32, &[]));
        i
    });
    Ok(PointCloud {
        outputs,
        slot_intensity,
        slot_rgb,
        slot_normals,
        slot_label,
    })
}
// --8<-- [end:registration]

/// The point-cloud decoder, as [`REGISTRATION`] opens it.
pub struct PointCloud {
    outputs: Vec<Output>,
    slot_intensity: Option<usize>,
    slot_rgb: Option<usize>,
    slot_normals: Option<usize>,
    slot_label: Option<usize>,
}

/// A PLY scalar type.
#[derive(Debug, Clone, Copy)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn parse(s: &str) -> Option<Scalar> {
        Some(match s {
            "char" | "int8" => Scalar::I8,
            "uchar" | "uint8" => Scalar::U8,
            "short" | "int16" => Scalar::I16,
            "ushort" | "uint16" => Scalar::U16,
            "int" | "int32" => Scalar::I32,
            "uint" | "uint32" => Scalar::U32,
            "float" | "float32" => Scalar::F32,
            "double" | "float64" => Scalar::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Scalar::I8 | Scalar::U8 => 1,
            Scalar::I16 | Scalar::U16 => 2,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
            Scalar::F64 => 8,
        }
    }

    /// The value at the start of `b` (at least `size()` bytes), as float32.
    fn read(self, b: &[u8]) -> f32 {
        match self {
            Scalar::I8 => b[0] as i8 as f32,
            Scalar::U8 => b[0] as f32,
            Scalar::I16 => i16::from_le_bytes([b[0], b[1]]) as f32,
            Scalar::U16 => u16::from_le_bytes([b[0], b[1]]) as f32,
            Scalar::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            Scalar::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            Scalar::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Scalar::F64 => {
                f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
            }
        }
    }

    /// The value at the start of `b` (at least `size()` bytes), as int32.
    fn read_i32(self, b: &[u8]) -> i32 {
        match self {
            Scalar::I8 => b[0] as i8 as i32,
            Scalar::U8 => b[0] as i32,
            Scalar::I16 => i16::from_le_bytes([b[0], b[1]]) as i32,
            Scalar::U16 => u16::from_le_bytes([b[0], b[1]]) as i32,
            Scalar::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Scalar::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i32,
            Scalar::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i32,
            Scalar::F64 => {
                f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as i32
            }
        }
    }
}

/// Where a cloud's vertices are: the header's length, the vertex count and size, and the byte offset and type of
/// optional per-vertex attributes.
struct Layout {
    body: usize,
    count: usize,
    stride: usize,
    xyz: [(usize, Scalar); 3],
    intensity: Option<(usize, Scalar)>,
    rgb: Option<[(usize, Scalar); 3]>,
    normals: Option<[(usize, Scalar); 3]>,
    label: Option<(usize, Scalar)>,
}

fn corrupt(m: impl Into<String>) -> DecodeError {
    DecodeError::Corrupt(m.into())
}

/// The layout of a PLY file's vertices, from its header; the vertices must fit in the file.
fn layout(b: &[u8]) -> Result<Layout, DecodeError> {
    const END: &[u8] = b"end_header\n";
    let end = b
        .windows(END.len())
        .take(64 << 10)
        .position(|w| w == END)
        .ok_or_else(|| corrupt("no PLY header (end_header)"))?;
    let header = std::str::from_utf8(&b[..end]).map_err(|_| corrupt("PLY header is not text"))?;
    let mut lines = header.lines();
    if lines.next() != Some("ply") {
        return Err(corrupt("not a PLY file"));
    }
    let (mut count, mut stride, mut in_vertex, mut seen_vertex) = (None, 0usize, false, false);
    let (mut xyz, mut intensity, mut label) = ([None; 3], None, None);
    let (mut rgb, mut normals) = ([None; 3], [None; 3]);
    for line in lines {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            ["format", f, _] if *f != "binary_little_endian" => {
                return Err(corrupt(format!(
                    "PLY format {f}: only binary_little_endian"
                )));
            }
            ["element", name, n] => {
                if seen_vertex {
                    in_vertex = false; // (elements after the vertices are not read)
                    continue;
                }
                if *name != "vertex" {
                    return Err(corrupt("the vertex element must come first"));
                }
                count = Some(
                    n.parse::<usize>()
                        .map_err(|_| corrupt("vertex count is not a number"))?,
                );
                (in_vertex, seen_vertex) = (true, true);
            }
            ["property", "list", ..] if in_vertex => {
                return Err(corrupt("a list property in the vertex element"));
            }
            ["property", ty, name] if in_vertex => {
                let s =
                    Scalar::parse(ty).ok_or_else(|| corrupt(format!("PLY property type {ty}")))?;
                let at = (stride, s);
                match *name {
                    "x" => xyz[0] = Some(at),
                    "y" => xyz[1] = Some(at),
                    "z" => xyz[2] = Some(at),
                    "intensity" => intensity = Some(at),
                    "red" => rgb[0] = Some(at),
                    "green" => rgb[1] = Some(at),
                    "blue" => rgb[2] = Some(at),
                    "nx" => normals[0] = Some(at),
                    "ny" => normals[1] = Some(at),
                    "nz" => normals[2] = Some(at),
                    "label" | "segment" if label.is_none() => label = Some(at),
                    _ => {}
                }
                stride += s.size();
            }
            _ => {}
        }
    }
    let count = count.ok_or_else(|| corrupt("no vertex element"))?;
    let [Some(x), Some(y), Some(z)] = xyz else {
        return Err(corrupt("the vertices have no x, y and z"));
    };
    let body = end + END.len();
    let need = count
        .checked_mul(stride)
        .and_then(|n| n.checked_add(body))
        .ok_or_else(|| corrupt("vertex count overflows"))?;
    if need > b.len() {
        return Err(corrupt(format!(
            "{count} vertices of {stride} bytes need {need} bytes, the file has {}",
            b.len()
        )));
    }
    let rgb = match rgb {
        [Some(r), Some(g), Some(b)] => Some([r, g, b]),
        _ => None,
    };
    let normals = match normals {
        [Some(nx), Some(ny), Some(nz)] => Some([nx, ny, nz]),
        _ => None,
    };
    Ok(Layout {
        body,
        count,
        stride,
        xyz: [x, y, z],
        intensity,
        rgb,
        normals,
        label,
    })
}

// --8<-- [start:decoder]
impl CpuDecoder for PointCloud {
    fn outputs(&self) -> &[Output] {
        &self.outputs
    }

    /// Every output has one row per point: the count comes from the header alone.
    fn measure(&self, item: &Item<'_>, rows: &mut [usize]) -> Outcome {
        let n = layout(item.bytes)?.count;
        rows.fill(n);
        Ok(())
    }

    /// Each point's coordinates (and intensity) go straight into the batch's slots.
    fn decode(&self, item: &Item<'_>, out: &mut Slots<'_>) -> Outcome {
        let l = layout(item.bytes)?;
        let vertices = item.bytes[l.body..].chunks_exact(l.stride).take(l.count);
        let points = out.get::<f32>(0)?;
        for (p, v) in points
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(vertices.clone())
        {
            for (c, &(at, s)) in p.iter_mut().zip(&l.xyz) {
                *c = s.read(&v[at..]);
            }
        }
        if let Some(slot) = self.slot_intensity {
            let (at, s) = l
                .intensity
                .ok_or_else(|| corrupt("the vertices have no intensity"))?;
            for (i, v) in out.get::<f32>(slot)?.iter_mut().zip(vertices.clone()) {
                *i = s.read(&v[at..]);
            }
        }
        if let Some(slot) = self.slot_rgb {
            let cols = l
                .rgb
                .ok_or_else(|| corrupt("the vertices have no red, green and blue"))?;
            for (p, v) in out
                .get::<f32>(slot)?
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(vertices.clone())
            {
                for (c, &(at, s)) in p.iter_mut().zip(&cols) {
                    *c = s.read(&v[at..]);
                }
            }
        }
        if let Some(slot) = self.slot_normals {
            let cols = l
                .normals
                .ok_or_else(|| corrupt("the vertices have no nx, ny and nz"))?;
            for (p, v) in out
                .get::<f32>(slot)?
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(vertices.clone())
            {
                for (c, &(at, s)) in p.iter_mut().zip(&cols) {
                    *c = s.read(&v[at..]);
                }
            }
        }
        if let Some(slot) = self.slot_label {
            let (at, s) = l
                .label
                .ok_or_else(|| corrupt("the vertices have no label or segment"))?;
            for (lbl, v) in out.get::<i32>(slot)?.iter_mut().zip(vertices) {
                *lbl = s.read_i32(&v[at..]);
            }
        }
        Ok(())
    }
}
// --8<-- [end:decoder]

/// A binary little-endian PLY file of `points` (float32 x, y, z) and, when given, their `intensity`.
pub fn encode(points: &[[f32; 3]], intensity: Option<&[f32]>) -> Vec<u8> {
    let mut b = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\n\
         property float z\n{}end_header\n",
        points.len(),
        if intensity.is_some() {
            "property float intensity\n"
        } else {
            ""
        }
    )
    .into_bytes();
    for (i, p) in points.iter().enumerate() {
        for c in p {
            b.extend_from_slice(&c.to_le_bytes());
        }
        if let Some(v) = intensity {
            b.extend_from_slice(&v[i].to_le_bytes());
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_source::decoder::{Sequential, Value, Values, decode_batch};

    fn item(b: &[u8]) -> Option<Item<'_>> {
        Some(Item::new(b, 0, 0))
    }

    // --8<-- [start:test]
    #[test]
    fn clouds_of_different_sizes_decode_into_one_ragged_batch() {
        let dec = open(&Spec::new("cloud").with("intensity", Value::Bool(true))).unwrap();
        let a = encode(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], Some(&[0.5, 0.25]));
        let b = encode(&[], Some(&[]));
        let c = encode(&[[7.0, 8.0, 9.0]], Some(&[1.0]));
        let got = decode_batch(&dec, &[item(&a), item(&b), item(&c)], &Sequential).unwrap();
        let points = &got.columns[0];
        assert_eq!(
            points.values,
            Values::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        );
        assert_eq!(points.offsets(), vec![0, 2, 2, 3]);
        assert_eq!(got.columns[1].values, Values::F32(vec![0.5, 0.25, 1.0]));
    }
    // --8<-- [end:test]

    #[test]
    fn other_property_types_and_extra_properties_are_read() {
        let mut b =
            b"ply\nformat binary_little_endian 1.0\ncomment made by hand\nelement vertex 2\n\
            property uchar red\nproperty double x\nproperty short y\nproperty float z\n\
            element face 0\nproperty list uchar int vertex_indices\nend_header\n"
                .to_vec();
        for (r, x, y, z) in [(9u8, 1.5f64, -2i16, 3.0f32), (8, 4.0, 5, -6.0)] {
            b.push(r);
            b.extend_from_slice(&x.to_le_bytes());
            b.extend_from_slice(&y.to_le_bytes());
            b.extend_from_slice(&z.to_le_bytes());
        }
        let dec = open(&Spec::new("cloud")).unwrap();
        let got = decode_batch(&dec, &[item(&b)], &Sequential).unwrap();
        assert_eq!(
            got.columns[0].values,
            Values::F32(vec![1.5, -2.0, 3.0, 4.0, 5.0, -6.0])
        );
    }

    #[test]
    fn truncated_ascii_and_unknown_files_are_corrupt() {
        let dec = open(&Spec::new("cloud")).unwrap();
        let mut short = encode(&[[1.0, 2.0, 3.0]; 4], None);
        short.truncate(short.len() - 1);
        let ascii = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n1\n";
        let huge = b"ply\nformat binary_little_endian 1.0\nelement vertex 99999999999999999\n\
            property float x\nproperty float y\nproperty float z\nend_header\n";
        let got = decode_batch(
            &dec,
            &[
                item(&short),
                item(ascii),
                item(b"not a cloud"),
                item(huge),
                None,
            ],
            &Sequential,
        )
        .unwrap();
        assert!(got.failed.iter().all(Option::is_some), "{:?}", got.failed);
        assert_eq!(got.columns[0].values, Values::F32(vec![]));
        let without = encode(&[[1.0, 2.0, 3.0]], None);
        let with = open(&Spec::new("cloud").with("intensity", Value::Bool(true))).unwrap();
        let got = decode_batch(&with, &[item(&without)], &Sequential).unwrap();
        assert_eq!(
            got.failed[0].as_deref(),
            Some("the vertices have no intensity")
        );
    }

    #[test]
    fn unknown_options_are_refused() {
        let e = open(&Spec::new("cloud").with("colour", Value::Bool(true)))
            .err()
            .unwrap();
        assert!(e.contains("unknown option \"colour\""), "{e}");
    }

    #[test]
    fn rgb_normals_and_label_decode_with_their_types() {
        let mut b = b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n\
            property float x\nproperty float y\nproperty float z\n\
            property uchar red\nproperty uchar green\nproperty uchar blue\n\
            property float nx\nproperty float ny\nproperty float nz\n\
            property int segment\nend_header\n"
            .to_vec();
        for (p, rgb, n, lbl) in [
            ([1.0f32, 2.0, 3.0], [10u8, 20, 30], [0.0f32, 1.0, 0.0], 7i32),
            ([4.0, 5.0, 6.0], [200, 150, 100], [1.0, 0.0, 0.0], 12),
        ] {
            for c in p {
                b.extend_from_slice(&c.to_le_bytes());
            }
            b.extend_from_slice(&rgb);
            for c in n {
                b.extend_from_slice(&c.to_le_bytes());
            }
            b.extend_from_slice(&lbl.to_le_bytes());
        }
        let dec = open(
            &Spec::new("cloud")
                .with("rgb", Value::Bool(true))
                .with("normals", Value::Bool(true))
                .with("label", Value::Bool(true)),
        )
        .unwrap();
        let got = decode_batch(&dec, &[item(&b)], &Sequential).unwrap();
        assert_eq!(
            got.columns[1].values,
            Values::F32(vec![10.0, 20.0, 30.0, 200.0, 150.0, 100.0])
        );
        assert_eq!(
            got.columns[2].values,
            Values::F32(vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
        );
        assert_eq!(got.columns[3].values, Values::I32(vec![7, 12]));
    }
}

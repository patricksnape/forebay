//! The `image_tiles` decoder: each row's images resized and split into square tiles, as vision-language model
//! processors that split images (Idefics3, SmolVLM) prepare them.
//!
//! A row's value is a container that `forebay.index.tokenize(column=forebay.index.Chat(images=...))` writes: the
//! row's images, each with the sizes the processor's rule gives it, so the token ids written beside them and the
//! pixels delivered here come from one decision. For each image the decoder decodes it to 8-bit RGB, resizes it
//! (Lanczos, 3 lobes) to its first size (the longest edge rule), then to its second (multiples of the tile), and
//! writes its frames: with a grid of `rows x cols` tiles, the tiles in row-major order and then the whole image
//! resized to one tile; with no grid, the image itself (one tile). The output is ragged over frames: `(frames, 3,
//! tile, tile)` uint8, channels first, a sample's frames being its images' frames in order.
//!
//! Option `tile` (default 512) is the tile's side; each container records the side it was written for, and a
//! container written for another side fails the batch (the index and the pipeline disagree).
//!
//! Container (little-endian): `b"FBTL"`, version `u32` (1), tile `u32`, images `u32`, then per image `len u64`,
//! `width height u32` (stored), `width height u32` (first resize), `width height u32` (second resize), `rows cols
//! u32` (the grid; 0 0: no grid), then the images' bytes end to end.
use fast_image_resize as fir;
use forebay_source::decoder::{
    CpuDecoder, DType, DecodeError, Item, Outcome, Output, Registration, Slots, Spec,
};

pub const IMAGE_TILES: Registration<Tiles> = Registration {
    name: "image_tiles",
    about: "a row's images resized and split into square tiles (Idefics3 / SmolVLM processors), from the \
            containers forebay.index.tokenize(column=forebay.index.Chat(images=)) writes: option tile= (default 512)",
    open,
};

const MAGIC: &[u8; 4] = b"FBTL";
const HEADER: usize = 16;
const ENTRY: usize = 40;
/// The largest side an image is resized to (the processors' 4k bound).
const MAX_SIDE: u32 = 4096;

fn open(spec: &Spec) -> Result<Tiles, String> {
    spec.only(&["tile"])?;
    let tile = spec.int("tile", 512)?;
    if !(1..=MAX_SIDE as i64).contains(&tile) {
        return Err(format!("option \"tile\": {tile} is not in [1, {MAX_SIDE}]"));
    }
    let tile = tile as usize;
    Ok(Tiles {
        outputs: vec![Output::ragged(
            spec.column.clone(),
            DType::U8,
            &[3, tile, tile],
        )],
        tile: tile as u32,
    })
}

/// The `image_tiles` decoder, as [`IMAGE_TILES`] opens it.
pub struct Tiles {
    outputs: Vec<Output>,
    tile: u32,
}

/// One image of a container.
struct Entry<'a> {
    bytes: &'a [u8],
    stored: (u32, u32),
    first: (u32, u32),
    second: (u32, u32),
    grid: (u32, u32),
}

impl Entry<'_> {
    fn frames(&self) -> usize {
        match self.grid {
            (0, 0) => 1,
            (r, c) => (r * c) as usize + 1,
        }
    }
}

fn corrupt(m: impl Into<String>) -> DecodeError {
    DecodeError::Corrupt(m.into())
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

impl Tiles {
    /// The images of a container, checked: sizes in bounds, grids that match the second size, bytes present.
    fn parse<'a>(&self, b: &'a [u8]) -> Result<Vec<Entry<'a>>, DecodeError> {
        if b.is_empty() {
            return Ok(Vec::new());
        }
        if b.len() < HEADER || &b[..4] != MAGIC {
            return Err(corrupt("not an image_tiles container"));
        }
        if u32_at(b, 4) != 1 {
            return Err(corrupt(format!(
                "image_tiles container version {}",
                u32_at(b, 4)
            )));
        }
        let tile = u32_at(b, 8);
        if tile != self.tile {
            return Err(DecodeError::Fatal(format!(
                "image_tiles: the rows were written for tiles of {tile}, the decoder makes {} (option tile=)",
                self.tile
            )));
        }
        let n = u32_at(b, 12) as usize;
        let mut at = HEADER
            .checked_add(n.checked_mul(ENTRY).ok_or_else(|| corrupt("image count"))?)
            .ok_or_else(|| corrupt("image count"))?;
        if at > b.len() {
            return Err(corrupt("image_tiles container is cut short"));
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let e = &b[HEADER + i * ENTRY..HEADER + (i + 1) * ENTRY];
            let len = u64::from_le_bytes(e[..8].try_into().unwrap()) as usize;
            let size = |k: usize| (u32_at(e, 8 + 8 * k), u32_at(e, 12 + 8 * k));
            let (stored, first, second) = (size(0), size(1), size(2));
            let grid = (u32_at(e, 32), u32_at(e, 36));
            for (w, h) in [stored, first, second] {
                if w == 0 || h == 0 || w > 1 << 16 || h > 1 << 16 {
                    return Err(corrupt(format!("image {i}: size {w}x{h}")));
                }
            }
            for (w, h) in [first, second] {
                if w > MAX_SIDE || h > MAX_SIDE {
                    return Err(corrupt(format!(
                        "image {i}: resized to {w}x{h}, past {MAX_SIDE}"
                    )));
                }
            }
            let fits = match grid {
                (0, 0) => second == (tile, tile),
                (r, c) => r > 0 && c > 0 && second == (c * tile, r * tile),
            };
            if !fits {
                return Err(corrupt(format!(
                    "image {i}: a {}x{} grid of {tile}-pixel tiles does not cover {}x{}",
                    grid.0, grid.1, second.0, second.1
                )));
            }
            let end = at
                .checked_add(len)
                .filter(|&e| e <= b.len())
                .ok_or_else(|| corrupt(format!("image {i}: its bytes are cut short")))?;
            out.push(Entry {
                bytes: &b[at..end],
                stored,
                first,
                second,
                grid,
            });
            at = end;
        }
        Ok(out)
    }
}

/// `rgb` (packed, `from`) resized to `to` with a 3-lobe Lanczos filter; the same pixels when the sizes match.
fn lanczos(rgb: Vec<u8>, from: (u32, u32), to: (u32, u32)) -> Result<Vec<u8>, DecodeError> {
    if from == to {
        return Ok(rgb);
    }
    let src = fir::images::Image::from_vec_u8(from.0, from.1, rgb, fir::PixelType::U8x3)
        .map_err(|e| DecodeError::Fatal(format!("image_tiles: resize: {e}")))?;
    let mut dst = fir::images::Image::new(to.0, to.1, fir::PixelType::U8x3);
    let opts = fir::ResizeOptions::new()
        .resize_alg(fir::ResizeAlg::Convolution(fir::FilterType::Lanczos3));
    fir::Resizer::new()
        .resize(&src, &mut dst, &opts)
        .map_err(|e| DecodeError::Fatal(format!("image_tiles: resize: {e}")))?;
    Ok(dst.into_vec())
}

/// Write the `t x t` square of `rgb` (packed, `width` wide) at (`x0`, `y0`) into `out`, channels first.
fn planar(rgb: &[u8], width: usize, (x0, y0): (usize, usize), t: usize, out: &mut [u8]) {
    let (r, rest) = out.split_at_mut(t * t);
    let (g, b) = rest.split_at_mut(t * t);
    for y in 0..t {
        let row = &rgb[((y0 + y) * width + x0) * 3..((y0 + y) * width + x0 + t) * 3];
        let o = y * t;
        for (x, px) in row.as_chunks::<3>().0.iter().enumerate() {
            r[o + x] = px[0];
            g[o + x] = px[1];
            b[o + x] = px[2];
        }
    }
}

impl CpuDecoder for Tiles {
    fn outputs(&self) -> &[Output] {
        &self.outputs
    }

    fn measure(&self, item: &Item<'_>, rows: &mut [usize]) -> Outcome {
        rows[0] = self.parse(item.bytes)?.iter().map(Entry::frames).sum();
        Ok(())
    }

    fn decode(&self, item: &Item<'_>, out: &mut Slots<'_>) -> Outcome {
        let images = self.parse(item.bytes)?;
        let t = self.tile as usize;
        let frame = 3 * t * t;
        let slot = out.get::<u8>(0)?;
        let mut at = 0;
        for (i, e) in images.iter().enumerate() {
            let (rgb, w, h) = forebay_codec::image::transcode::decode_rgb(e.bytes)
                .map_err(|err| corrupt(format!("image {i}: {err}")))?;
            if (w, h) != e.stored {
                return Err(corrupt(format!(
                    "image {i}: decoded {w}x{h}, indexed as {}x{}",
                    e.stored.0, e.stored.1
                )));
            }
            let first = lanczos(rgb, e.stored, e.first)?;
            let second = lanczos(first, e.first, e.second)?;
            let width = e.second.0 as usize;
            let (rows, cols) = (e.grid.0 as usize, e.grid.1 as usize);
            for r in 0..rows {
                for c in 0..cols {
                    planar(&second, width, (c * t, r * t), t, &mut slot[at..at + frame]);
                    at += frame;
                }
            }
            let whole = if rows == 0 {
                second
            } else {
                lanczos(second, e.second, (self.tile, self.tile))?
            };
            planar(&whole, t, (0, 0), t, &mut slot[at..at + frame]);
            at += frame;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_source::decoder::{Sequential, Values, decode_batch};

    /// An image of a test container: encoded bytes, stored size, first size, second size, grid.
    type Image = (Vec<u8>, (u32, u32), (u32, u32), (u32, u32), (u32, u32));

    /// A container of `images` for tiles of `tile`.
    fn container(tile: u32, images: &[Image]) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        for v in [1, tile, images.len() as u32] {
            b.extend(v.to_le_bytes());
        }
        for (bytes, s, f, sec, g) in images {
            b.extend((bytes.len() as u64).to_le_bytes());
            for v in [s.0, s.1, f.0, f.1, sec.0, sec.1, g.0, g.1] {
                b.extend(v.to_le_bytes());
            }
        }
        for (bytes, ..) in images {
            b.extend(bytes);
        }
        b
    }

    fn png(w: u32, h: u32) -> Vec<u8> {
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
        forebay_codec::image::transcode::encode_pixels(&rgb, w, h, 3, 8, false, 0).unwrap()
    }

    #[test]
    fn frames_are_tiles_then_the_whole_image() {
        let dec = open(&Spec::new("images").with("tile", forebay_source::decoder::Value::Int(4)))
            .unwrap();
        // (8x4 stored, no resize, a 1x2 grid: two tiles and the whole image resized to 4x4; then a 4x4 image alone)
        let a = container(
            4,
            &[
                (png(8, 4), (8, 4), (8, 4), (8, 4), (1, 2)),
                (png(4, 4), (4, 4), (4, 4), (4, 4), (0, 0)),
            ],
        );
        let empty = container(4, &[]);
        let items = [
            Some(Item {
                bytes: &a,
                row: 0,
                draw: 0,
            }),
            Some(Item {
                bytes: &empty,
                row: 1,
                draw: 0,
            }),
        ];
        let d = decode_batch(&dec, &items, &Sequential).unwrap();
        assert_eq!(d.columns[0].rows, vec![4, 0]);
        let Values::U8(v) = &d.columns[0].values else {
            panic!()
        };
        let src: Vec<u8> = (0..8 * 4 * 3).map(|i| (i * 7 % 251) as u8).collect();
        // first tile, red plane, first row: pixels (0..4, 0) of the 8-wide image
        let red: Vec<u8> = (0..4).map(|x| src[x * 3]).collect();
        assert_eq!(&v[..4], &red[..]);
        // second tile starts at x = 4
        let red2: Vec<u8> = (4..8).map(|x| src[x * 3]).collect();
        assert_eq!(&v[48..52], &red2[..]);
    }

    #[test]
    fn a_grid_that_does_not_cover_the_image_is_corrupt_and_a_tile_mismatch_is_fatal() {
        let dec = open(&Spec::new("images").with("tile", forebay_source::decoder::Value::Int(4)))
            .unwrap();
        let bad = container(4, &[(png(8, 4), (8, 4), (8, 4), (8, 4), (2, 2))]);
        let item = Item {
            bytes: &bad,
            row: 0,
            draw: 0,
        };
        assert!(matches!(
            dec.measure(&item, &mut [0]),
            Err(DecodeError::Corrupt(_))
        ));
        let other = container(8, &[]);
        let item = Item {
            bytes: &other,
            row: 0,
            draw: 0,
        };
        assert!(matches!(
            dec.measure(&item, &mut [0]),
            Err(DecodeError::Fatal(_))
        ));
    }
}

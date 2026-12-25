//! The `chat_images` decoder: each row's images as a vision-language model's processor prepares them, cut into its
//! patches, resized whole, or both from one decode.
//!
//! A row's value is a container that `forebay.ingest.tokenize(column=forebay.ingest.Chat(images=...))` writes: the
//! row's images, each with the sizes the processor's rule gives it, so the token ids written beside them and the
//! pixels delivered here come from one decision. The decoder decodes each image to 8-bit RGB and resizes it with the
//! processor's filter to its first size, then to its second (multiples of the patch; the same size where a processor
//! resizes once). From that it writes the outputs asked for, each ragged, uint8 and channels first, in the order of the row's images:
//!
//! - option `patches`, an output's name: the image's `rows x cols` patches, `(patches, 3, side, side)`: blocks of
//!   `merge x merge` patches in row-major order, and each block's patches in row-major order. An image without a grid (one that fits one patch) has none.
//! - options `image.<name>`, `[height, width, filter]`: the whole image resized to that size with [`Filter`]
//!   `filter`, `(images, 3, height, width)`. A size of 0 0 is one the pipeline has yet to choose.
//!
//! The column's kind gives the side of a patch, `(None, 3, side, side)`; a container written for another side fails
//! the batch (the index and the kind disagree).
//!
//! Container (little-endian): `b"FBTL"`, version `u32` (2), side `u32`, images `u32`, the resizes' [`Filter`] `u32`,
//! merge `u32`, then per image `len u64`, `width height u32` (stored), `width height u32` (first resize), `width height u32` (second resize), `rows cols
//! u32` (the grid; 0 0: no grid), then the images' bytes end to end.
use fast_image_resize::FilterType;
use forebay_codec::image::resample::Filter;
use forebay_codec::image::transcode::convolve_rgb;
use forebay_source::decoder::{
    Codec, CpuDecoder, DType, DecodeError, Item, Outcome, Output, Registration, Slots, Spec,
};

use crate::image::to_planar;

pub const CHAT_IMAGES: Registration<ChatImages> = Registration::new(
    "chat_images",
    "a row's images as a vision-language model's processor prepares them, from the containers \
            forebay.ingest.tokenize(column=forebay.ingest.Chat(images=)) writes: forebay.Image reads them",
    open,
);

const MAGIC: &[u8; 4] = b"FBTL";
const HEADER: usize = 24;
const ENTRY: usize = 40;
/// The largest side of an output.
const MAX_SIDE: u32 = 4096;
/// The most pixels an image is resized to.
const MAX_PIXELS: u64 = 1 << 25;
/// What the options of whole images start with, before the output's name.
const WHOLE: &str = "image.";

fn open(spec: &Spec) -> Result<ChatImages, String> {
    let side = match spec.kind.as_ref().map(|k| (k.codec, k.shape.as_deref())) {
        Some((Codec::Images, Some(&[None, Some(3), Some(h), Some(w)]))) if h == w => h,
        _ => {
            return Err(format!(
                "column {:?} does not hold the images forebay.ingest.tokenize writes (its kind: {:?})",
                spec.column, spec.kind
            ));
        }
    };
    if !(1..=MAX_SIDE as usize).contains(&side) {
        return Err(format!("patches of {side} are not in [1, {MAX_SIDE}]"));
    }
    let mut d = ChatImages {
        outputs: Vec::new(),
        side,
        patches: false,
        whole: Vec::new(),
    };
    if spec.options.contains_key("patches") {
        let name = spec.str("patches", "")?;
        d.outputs
            .push(Output::ragged(name, DType::U8, &[3, side, side]));
        d.patches = true;
    }
    for key in spec.options.keys().filter(|k| *k != "patches") {
        let name = key.strip_prefix(WHOLE).ok_or_else(|| {
            format!("unknown option {key:?} (options: \"patches\", \"{WHOLE}<name>\")")
        })?;
        let v = spec.ints(key, &[])?;
        let [h, w, f] = v[..] else {
            return Err(format!(
                "option {key:?}: {v:?} is not [height, width, filter]"
            ));
        };
        if !(0..=MAX_SIDE as i64).contains(&h) || !(0..=MAX_SIDE as i64).contains(&w) {
            return Err(format!("option {key:?}: {h}x{w} is not in [1, {MAX_SIDE}]"));
        }
        let filter = filter_of(f).ok_or_else(|| {
            format!("option {key:?}: these images resize with bilinear, bicubic or Lanczos filters")
        })?;
        let (h, w) = (h as usize, w as usize);
        d.outputs.push(Output::ragged(name, DType::U8, &[3, h, w]));
        d.whole.push(Whole { h, w, filter });
    }
    if d.outputs.is_empty() {
        return Err("nothing to deliver: give \"patches\" or an \"image.<name>\"".into());
    }
    Ok(d)
}

/// The convolution of [`Filter`] number `f`.
fn filter_of(f: i64) -> Option<FilterType> {
    [
        (Filter::Bilinear, FilterType::Bilinear),
        (Filter::Bicubic, FilterType::CatmullRom), // (Keys a = -0.5: PIL's bicubic)
        (Filter::Lanczos, FilterType::Lanczos3),
    ]
    .into_iter()
    .find_map(|(a, b)| (a.mode() as i64 == f).then_some(b))
}

/// An output of whole images.
struct Whole {
    h: usize,
    w: usize,
    filter: FilterType,
}

/// The `chat_images` decoder, as [`CHAT_IMAGES`] opens it.
pub struct ChatImages {
    /// The patches, if asked for, then the whole images.
    outputs: Vec<Output>,
    side: usize,
    patches: bool,
    whole: Vec<Whole>,
}

/// A container's images, and how they are resized and cut.
struct Images<'a> {
    entries: Vec<Entry<'a>>,
    /// The side of the patches the container was written for (None: an empty value, which says none).
    tile: Option<u32>,
    filter: FilterType,
    /// Patches per side of the blocks that order an image's patches.
    merge: usize,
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
    fn patches(&self) -> usize {
        (self.grid.0 * self.grid.1) as usize
    }

    /// The image decoded and resized to its second size, packed RGB. `i`: its place, for the errors.
    fn pixels(&self, i: usize, filter: FilterType) -> Result<Vec<u8>, DecodeError> {
        let (rgb, w, h) = forebay_codec::image::transcode::decode_rgb(self.bytes)
            .map_err(|err| corrupt(format!("image {i}: {err}")))?;
        if (w, h) != self.stored {
            return Err(corrupt(format!(
                "image {i}: decoded {w}x{h}, indexed as {}x{}",
                self.stored.0, self.stored.1
            )));
        }
        let first = resize(rgb, self.stored, self.first, filter)?;
        resize(first, self.first, self.second, filter)
    }
}

fn corrupt(m: impl Into<String>) -> DecodeError {
    DecodeError::Corrupt(m.into())
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

impl ChatImages {
    /// [`parse`], for patches of this decoder's side.
    fn parse<'a>(&self, b: &'a [u8]) -> Result<Images<'a>, DecodeError> {
        let images = parse(b)?;
        if images.tile.is_some_and(|t| t as usize != self.side) {
            return Err(DecodeError::Fatal(format!(
                "chat_images: the rows were written for patches of {}, and the column's kind says {}",
                images.tile.unwrap_or_default(),
                self.side
            )));
        }
        Ok(images)
    }
}

/// The images of a container, checked: sizes in bounds, grids that match the second size, bytes present.
fn parse(b: &[u8]) -> Result<Images<'_>, DecodeError> {
    if b.is_empty() {
        return Ok(Images {
            entries: Vec::new(),
            tile: None,
            filter: FilterType::Bilinear,
            merge: 1,
        });
    }
    if b.len() < HEADER || &b[..4] != MAGIC {
        return Err(corrupt("not a chat_images container"));
    }
    if u32_at(b, 4) != 2 {
        return Err(corrupt(format!(
            "chat_images container version {}",
            u32_at(b, 4)
        )));
    }
    let tile = u32_at(b, 8);
    let n = u32_at(b, 12) as usize;
    let filter = filter_of(u32_at(b, 16) as i64)
        .ok_or_else(|| corrupt(format!("resize filter {}", u32_at(b, 16))))?;
    let merge = u32_at(b, 20);
    if merge == 0 {
        return Err(corrupt("blocks of 0 patches"));
    }
    let mut at = HEADER
        .checked_add(n.checked_mul(ENTRY).ok_or_else(|| corrupt("image count"))?)
        .ok_or_else(|| corrupt("image count"))?;
    if at > b.len() {
        return Err(corrupt("chat_images container is cut short"));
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
            if w as u64 * h as u64 > MAX_PIXELS {
                return Err(corrupt(format!(
                    "image {i}: resized to {w}x{h}, past {MAX_PIXELS} pixels"
                )));
            }
        }
        let fits = match grid {
            (0, 0) => second == (tile, tile),
            (r, c) => {
                let covers = |n: u32, side: u32| n > 0 && n.checked_mul(tile) == Some(side);
                covers(r, second.1)
                    && covers(c, second.0)
                    && r.is_multiple_of(merge)
                    && c.is_multiple_of(merge)
            }
        };
        if !fits {
            return Err(corrupt(format!(
                "image {i}: a {}x{} grid of {tile}-pixel patches does not cover {}x{}",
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
    Ok(Images {
        entries: out,
        tile: Some(tile),
        filter,
        merge: merge as usize,
    })
}

/// `rgb` (packed, `from`) resized to `to` with `filter`; the same pixels when the sizes match. Rows first, then
/// columns, as the processors' resizes do: the 8-bit result between them makes the order show.
fn resize(
    rgb: Vec<u8>,
    from: (u32, u32),
    to: (u32, u32),
    filter: FilterType,
) -> Result<Vec<u8>, DecodeError> {
    let pass = |rgb, from, to| match from == to {
        true => Ok(rgb),
        false => convolve_rgb(rgb, from, to, filter)
            .map_err(|e| DecodeError::Fatal(format!("chat_images: resize: {e}"))),
    };
    let rows = (to.0, from.1);
    pass(pass(rgb, from, rows)?, rows, to)
}

/// How [`prime`] encodes the images it resizes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Store {
    /// Colour at full resolution (4:4:4): the image is at the size it is used, so halving its colour would show.
    Jpeg {
        quality: i32,
    },
    Png,
}

/// A container with its images stored at their second size, which the decoder then only decodes and cuts: the same
/// patches, up to the codec's loss. An image already at that size keeps its bytes (unless a lossless one is to become
/// a JPEG), and so does one the resizes enlarge by more than a quarter, since its resized copy would take longer to
/// decode.
pub fn prime(container: &[u8], store: Store) -> Result<Vec<u8>, DecodeError> {
    use forebay_codec::image::transcode::{encode_jpeg_444, encode_pixels, is_jpeg};
    let images = parse(container)?;
    if images.entries.is_empty() {
        return Ok(container.to_vec());
    }
    let area = |(w, h): (u32, u32)| w as u64 * h as u64;
    let mut head = container[..HEADER].to_vec();
    let mut bytes = Vec::new();
    for (i, e) in images.entries.iter().enumerate() {
        let sized = e.stored == e.first && e.first == e.second;
        let keep = area(e.second) * 4 > area(e.stored) * 5
            || sized && (store == Store::Png || is_jpeg(e.bytes));
        let (w, h) = e.second;
        let (data, stored, first) = if keep {
            (e.bytes.to_vec(), e.stored, e.first)
        } else {
            let rgb = e.pixels(i, images.filter)?;
            let data = match store {
                Store::Jpeg { quality } => encode_jpeg_444(&rgb, w, h, quality),
                Store::Png => encode_pixels(&rgb, w, h, 3, 8, false, 0),
            };
            let data = data.map_err(|err| DecodeError::Fatal(format!("image {i}: {err}")))?;
            (data, e.second, e.second)
        };
        head.extend((data.len() as u64).to_le_bytes());
        for v in [
            stored.0, stored.1, first.0, first.1, w, h, e.grid.0, e.grid.1,
        ] {
            head.extend(v.to_le_bytes());
        }
        bytes.extend(data);
    }
    head.extend(bytes);
    Ok(head)
}

/// The mean squared difference of each image's pixels, at its second size, between two containers of the same images.
pub fn differences(a: &[u8], b: &[u8]) -> Result<Vec<f64>, DecodeError> {
    let (a, b) = (parse(a)?, parse(b)?);
    let sizes = |x: &Images| -> Vec<_> { x.entries.iter().map(|e| (e.second, e.grid)).collect() };
    if (a.tile, a.merge, sizes(&a)) != (b.tile, b.merge, sizes(&b)) {
        return Err(corrupt("the containers hold images of different sizes"));
    }
    let pairs = a.entries.iter().zip(&b.entries).enumerate();
    pairs
        .map(|(i, (x, y))| {
            let (x, y) = (x.pixels(i, a.filter)?, y.pixels(i, b.filter)?);
            let sum: u64 = x
                .iter()
                .zip(&y)
                .map(|(p, q)| p.abs_diff(*q) as u64)
                .map(|d| d * d)
                .sum();
            Ok(sum as f64 / x.len().max(1) as f64)
        })
        .collect()
}

/// The (row, column) of each patch of a grid, a block of `m x m` after another.
fn in_blocks(rows: usize, cols: usize, m: usize) -> impl Iterator<Item = (usize, usize)> {
    let blocks = (0..rows / m).flat_map(move |r| (0..cols / m).map(move |c| (r, c)));
    blocks.flat_map(move |(r, c)| (0..m * m).map(move |k| (r * m + k / m, c * m + k % m)))
}

impl CpuDecoder for ChatImages {
    fn outputs(&self) -> &[Output] {
        &self.outputs
    }

    fn measure(&self, item: &Item<'_>, rows: &mut [usize]) -> Outcome {
        let images = self.parse(item.bytes)?.entries;
        rows.fill(images.len());
        if self.patches {
            rows[0] = images.iter().map(Entry::patches).sum();
        }
        Ok(())
    }

    fn decode(&self, item: &Item<'_>, out: &mut Slots<'_>) -> Outcome {
        if self.whole.iter().any(|o| o.h == 0 || o.w == 0) {
            return Err(DecodeError::Fatal(
                "chat_images: a whole image's output has no size".into(),
            ));
        }
        let t = self.side;
        let patch = 3 * t * t;
        let mut at = 0;
        let images = self.parse(item.bytes)?;
        for (i, e) in images.entries.iter().enumerate() {
            let mut image = e.pixels(i, images.filter)?;
            if self.patches {
                let slot = out.get::<u8>(0)?;
                let (rows, cols) = (e.grid.0 as usize, e.grid.1 as usize);
                let width = cols * t;
                for (r, c) in in_blocks(rows, cols, images.merge) {
                    let from = &image[(r * t * width + c * t) * 3..];
                    to_planar(from, width, &mut slot[at..at + patch], (t, t), false);
                    at += patch;
                }
            }
            for (k, o) in self.whole.iter().enumerate() {
                // (the last output takes the image itself)
                let from = match k + 1 == self.whole.len() {
                    true => std::mem::take(&mut image),
                    false => image.clone(),
                };
                let whole = resize(from, e.second, (o.w as u32, o.h as u32), o.filter)?;
                let n = 3 * o.h * o.w;
                let slot = out.get::<u8>(k + self.patches as usize)?;
                to_planar(
                    &whole,
                    o.w,
                    &mut slot[i * n..(i + 1) * n],
                    (o.w, o.h),
                    false,
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forebay_source::decoder::{Kind, Sequential, Value, Values, decode_batch};

    /// An image of a test container: encoded bytes, stored size, first size, second size, grid.
    type Image = (Vec<u8>, (u32, u32), (u32, u32), (u32, u32), (u32, u32));

    /// A container of `images` for patches of `tile`, resized with a Lanczos filter.
    fn container(tile: u32, images: &[Image]) -> Vec<u8> {
        blocks(tile, 1, images)
    }

    /// The same, with patches in blocks of `merge x merge`.
    fn blocks(tile: u32, merge: u32, images: &[Image]) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        let filter = Filter::Lanczos.mode() as u32;
        for v in [2, tile, images.len() as u32, filter, merge] {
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

    /// The decoder of patches of 4 pixels with `options`.
    fn decoder(options: &[(&str, Value)]) -> Result<ChatImages, String> {
        let shape = Some(vec![None, Some(3), Some(4), Some(4)]);
        let kind = Kind::new("images", Codec::Images, Some("uint8".into()), shape)?;
        let spec = Spec::new("images").with_kind(Some(kind));
        open(&options.iter().fold(spec, |s, (k, v)| s.with(k, v.clone())))
    }

    fn patches() -> (&'static str, Value) {
        ("patches", Value::Str("patches".into()))
    }

    #[test]
    fn patches_and_whole_images_come_from_one_decode() {
        let bilinear = Filter::Bilinear.mode() as i64;
        let dec = decoder(&[
            patches(),
            ("image.half", Value::Ints(vec![2, 4, bilinear])),
            ("image.same", Value::Ints(vec![4, 8, bilinear])),
        ])
        .unwrap();
        let names: Vec<_> = dec.outputs().iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, ["patches", "half", "same"]);
        // (8x4 stored, no resize, a 1x2 grid: two patches; then a 4x4 image, which has none)
        let a = container(
            4,
            &[
                (png(8, 4), (8, 4), (8, 4), (8, 4), (1, 2)),
                (png(4, 4), (4, 4), (4, 4), (4, 4), (0, 0)),
            ],
        );
        let empty = container(4, &[]);
        let items = [Some(Item::new(&a, 0, 0)), Some(Item::new(&empty, 1, 0))];
        let d = decode_batch(&dec, &items, &Sequential).unwrap();
        let rows: Vec<_> = d.columns.iter().map(|c| c.rows.clone()).collect();
        assert_eq!(rows, [[2, 0], [2, 0], [2, 0]]);
        let of = |k: usize| match &d.columns[k].values {
            Values::U8(v) => v,
            _ => panic!(),
        };
        let src: Vec<u8> = (0..8 * 4 * 3).map(|i| (i * 7 % 251) as u8).collect();
        // the red plane's first row, of the first patch, of the second (from x = 4), and of the whole image
        let red = |x: std::ops::Range<usize>| x.map(|x| src[x * 3]).collect::<Vec<u8>>();
        assert_eq!(of(0)[..4], red(0..4));
        assert_eq!(of(0)[48..52], red(4..8));
        assert_eq!(of(2)[..8], red(0..8));
        assert_eq!(of(1).len(), 2 * 3 * 2 * 4);
    }

    #[test]
    fn patches_come_block_after_block() {
        let order: Vec<_> = in_blocks(2, 4, 2).collect();
        let first = [(0, 0), (0, 1), (1, 0), (1, 1)];
        assert_eq!(order[..4], first);
        assert_eq!(order[4..], first.map(|(r, c)| (r, c + 2)));
        let dec = decoder(&[patches()]).unwrap();
        let grid = |r, c| {
            (
                png(4 * c, 4 * r),
                (4 * c, 4 * r),
                (4 * c, 4 * r),
                (4 * c, 4 * r),
                (r, c),
            )
        };
        let whole = blocks(4, 2, &[grid(2, 4)]);
        let mut rows = [0];
        dec.measure(&Item::new(&whole, 0, 0), &mut rows).unwrap();
        assert_eq!(rows, [8]);
        let cut = blocks(4, 2, &[grid(1, 4)]);
        assert!(matches!(
            dec.measure(&Item::new(&cut, 0, 0), &mut rows),
            Err(DecodeError::Corrupt(_))
        ));
    }

    /// A smooth image: JPEG keeps it within a few levels.
    fn smooth(w: u32, h: u32) -> Vec<u8> {
        let at = |i: u32| ((i / 3 % w) * 90 / w + (i / 3 / w) * 90 / h + 30 * (i % 3)) as u8;
        (0..w * h * 3).map(at).collect()
    }

    #[test]
    fn primed_images_are_stored_at_their_last_size_unless_that_enlarges_them() {
        let png = |w, h| {
            forebay_codec::image::transcode::encode_pixels(&smooth(w, h), w, h, 3, 8, false, 0)
                .unwrap()
        };
        let from = container(
            4,
            &[
                (png(64, 40), (64, 40), (30, 20), (24, 16), (4, 6)),
                (png(8, 8), (8, 8), (16, 16), (16, 16), (4, 4)),
                (png(8, 4), (8, 4), (8, 4), (8, 4), (1, 2)),
            ],
        );
        let sizes = |b: &[u8]| -> Vec<_> {
            let images = parse(b).unwrap();
            let of = |e: &Entry| (e.stored, e.first, e.second, e.grid);
            images.entries.iter().map(of).collect()
        };
        let want = [
            ((24, 16), (24, 16), (24, 16), (4, 6)),
            ((8, 8), (16, 16), (16, 16), (4, 4)),
            ((8, 4), (8, 4), (8, 4), (1, 2)),
        ];
        let lossless = prime(&from, Store::Png).unwrap();
        assert_eq!(sizes(&lossless), want);
        assert_eq!(differences(&from, &lossless).unwrap(), [0.0; 3]);
        // (the two that need no resize keep their bytes)
        let bytes = |b: &[u8], i: usize| parse(b).unwrap().entries[i].bytes.to_vec();
        assert_eq!(bytes(&lossless, 1), bytes(&from, 1));
        assert_eq!(bytes(&lossless, 2), bytes(&from, 2));
        assert_eq!(prime(&lossless, Store::Png).unwrap(), lossless);
        let jpeg = prime(&from, Store::Jpeg { quality: 95 }).unwrap();
        assert_eq!(sizes(&jpeg), want);
        assert!(bytes(&jpeg, 0).starts_with(b"\xff\xd8\xff"));
        assert_eq!(bytes(&jpeg, 1), bytes(&from, 1));
        assert!(bytes(&jpeg, 2).starts_with(b"\xff\xd8\xff"));
        let off = differences(&from, &jpeg).unwrap();
        assert!(off[0] > 0.0 && off.iter().all(|d| *d < 9.0), "{off:?}");
        // (primed again: the same bytes)
        assert_eq!(prime(&jpeg, Store::Jpeg { quality: 95 }).unwrap(), jpeg);
        let none = container(4, &[]);
        assert_eq!(prime(&none, Store::Png).unwrap(), none);
        assert!(differences(&from, &none).is_err());
    }

    #[test]
    fn a_grid_that_does_not_cover_the_image_is_corrupt_and_another_side_is_fatal() {
        let dec = decoder(&[patches()]).unwrap();
        let bad = container(4, &[(png(8, 4), (8, 4), (8, 4), (8, 4), (2, 2))]);
        let item = Item::new(&bad, 0, 0);
        assert!(matches!(
            dec.measure(&item, &mut [0]),
            Err(DecodeError::Corrupt(_))
        ));
        let other = container(8, &[]);
        let item = Item::new(&other, 0, 0);
        assert!(matches!(
            dec.measure(&item, &mut [0]),
            Err(DecodeError::Fatal(_))
        ));
    }

    #[test]
    fn options_and_the_kind_are_checked() {
        let area = Filter::Area.mode() as i64;
        for options in [
            &[][..],
            &[("tile", Value::Int(4))],
            &[("image.x", Value::Ints(vec![4, 4]))],
            &[("image.x", Value::Ints(vec![4, 4, area]))],
        ] {
            assert!(decoder(options).is_err(), "{options:?}");
        }
        assert!(open(&Spec::new("images").with("patches", Value::Str("p".into()))).is_err());
    }
}

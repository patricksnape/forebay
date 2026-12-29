//! Images at their stored depth and channels, converted to a requested sample layout ([`Pixels`]): the image lane's
//! path for every layout other than 8-bit RGB.
//!
//! [`info`] reads what an image stores from its header; [`decode`] decodes it whole and converts it. The
//! conversions: grey (with or without alpha) is repeated into three colour channels; three colour channels become
//! one, their brightness, when one is requested; an alpha channel is added (opaque) or dropped to reach the
//! requested count; any other change of channel count is an error. Depths: 8 to
//! 16 bits scales by 257, 16 to 8 keeps the high byte, and float keeps the stored values (8- and 16-bit samples as
//! their integers, floats as stored); floats convert to an integer depth by rounding and clamping.
//!
//! A layout with [`Pixels::values`] (masks) keeps every sample's integer instead: a palette PNG gives its indices, a
//! grey PNG below 8 bits its samples unscaled, 8 bits widen to 16 unchanged, and 16 bits never narrow to 8.

use crate::image::{Error, Result, formats};

/// The sample type of a [`Pixels`] layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Depth {
    U8,
    U16,
    F32,
}

impl Depth {
    pub fn bytes(self) -> usize {
        match self {
            Depth::U8 => 1,
            Depth::U16 => 2,
            Depth::F32 => 4,
        }
    }
}

/// A sample layout: interleaved `channels` samples of `depth` per pixel (native endian).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pixels {
    pub channels: u32,
    pub depth: Depth,
    /// Samples are values (a mask's classes), never scaled or looked up in a palette.
    pub values: bool,
}

impl Pixels {
    pub const RGB8: Pixels = Pixels {
        channels: 3,
        depth: Depth::U8,
        values: false,
    };

    /// Bytes per pixel.
    pub fn bytes(self) -> usize {
        self.channels as usize * self.depth.bytes()
    }
}

/// What an image stores: its size, channels (alpha included), whether the last channel is alpha, and its depth (the
/// narrowest [`Depth`] that holds its samples).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub alpha: bool,
    pub depth: Depth,
}

/// Decoded samples at their stored layout.
enum Samples {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

struct Native {
    info: Info,
    samples: Samples,
}

fn bad(what: &'static str, e: impl ToString) -> Error {
    Error::Format(what, e.to_string())
}

fn png_info(b: &[u8]) -> Result<Info> {
    // IHDR: width, height, bit depth, colour type (0 grey, 2 RGB, 3 palette, 4 grey + alpha, 6 RGBA)
    if b.len() < 33 || !crate::image::is_png(b) {
        return Err(Error::Png("no IHDR".into()));
    }
    let u = |i: usize| u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let (w, h, bits, ct) = (u(16), u(20), b[24], b[25]);
    // (a palette with a tRNS chunk has alpha too: decode reports it; the header says RGB)
    let (channels, alpha) = match ct {
        0 => (1, false),
        2 | 3 => (3, false),
        4 => (2, true),
        6 => (4, true),
        _ => return Err(Error::Png(format!("colour type {ct}"))),
    };
    let depth = if bits == 16 { Depth::U16 } else { Depth::U8 };
    Ok(Info {
        width: w,
        height: h,
        channels,
        alpha,
        depth,
    })
}

/// The bit depth of a PNG whose samples decoding to 8 bits would change: a palette's indices or grey below 8 bits.
pub(crate) fn png_small(b: &[u8]) -> Option<u8> {
    if b.len() < 33 || !crate::image::is_png(b) {
        return None;
    }
    let (bits, colour) = (b[24], b[25]);
    (colour == 3 || (colour == 0 && bits < 8)).then_some(bits)
}

/// CRC-32 of a PNG chunk's type and data.
fn png_crc(b: &[u8]) -> u32 {
    !b.iter().fold(u32::MAX, |c, &x| {
        (0..8).fold(c ^ x as u32, |c, _| {
            (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())
        })
    })
}

/// The stored samples of a PNG that [`png_small`] names: its indices, or its grey levels unscaled. The decoder
/// reads the same image declared 8-bit-or-less grey, without its palette and transparency.
fn png_values(b: &[u8], bits: u8) -> Result<Native> {
    let mut v = b[..33].to_vec();
    v[25] = 0;
    let crc = png_crc(&v[12..29]);
    v[29..33].copy_from_slice(&crc.to_be_bytes());
    let mut p = 33;
    while p + 12 <= b.len() {
        let n = u32::from_be_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as usize;
        let end = (p + 12).saturating_add(n).min(b.len());
        if !matches!(&b[p + 4..p + 8], b"PLTE" | b"tRNS") {
            v.extend_from_slice(&b[p..end]);
        }
        p = end;
    }
    let mut grey = decode_native(&v, &mut None, false)?;
    let scale = match bits {
        1 => 255,
        2 => 85,
        4 => 17,
        _ => 1,
    };
    if let Samples::U8(s) = &mut grey.samples
        && scale > 1
    {
        s.iter_mut().for_each(|x| *x /= scale);
    }
    Ok(grey)
}

/// [`info`] of an image read as values ([`Pixels::values`]): a palette PNG stores one channel, its indices.
pub fn info_values(b: &[u8]) -> Result<Info> {
    let mut i = info(b)?;
    if png_small(b).is_some() {
        (i.channels, i.alpha) = (1, false);
    }
    Ok(i)
}

/// A mask's samples as stored, interleaved, native endian: (samples, what they are).
pub fn decode_values(b: &[u8]) -> Result<(Vec<u8>, Info)> {
    let i = info_values(b)?;
    let px = Pixels {
        channels: i.channels,
        depth: i.depth,
        values: true,
    };
    let mut out = vec![0; i.width as usize * i.height as usize * px.bytes()];
    decode(b, px, &mut out, &mut None)?;
    Ok((out, i))
}

fn tiff_layout(
    d: &mut tiff::decoder::Decoder<std::io::Cursor<&[u8]>>,
) -> Result<(u32, bool, Depth)> {
    use tiff::ColorType as C;
    let ct = d.colortype().map_err(|e| bad("tiff", e))?;
    let (channels, alpha, bits) = match ct {
        C::Gray(b) => (1, false, b),
        C::GrayA(b) => (2, true, b),
        C::RGB(b) => (3, false, b),
        C::RGBA(b) => (4, true, b),
        C::Multiband {
            bit_depth,
            num_samples,
        } => (num_samples as u32, false, bit_depth),
        c => return Err(bad("tiff", format!("unsupported colour type {c:?}"))),
    };
    let float = matches!(
        d.find_tag(tiff::tags::Tag::SampleFormat)
            .ok()
            .flatten()
            .map(|v| v.into_u16()),
        Some(Ok(3))
    );
    let depth = match (bits, float) {
        (32, true) => Depth::F32,
        (_, true) => return Err(bad("tiff", format!("{bits}-bit floats"))),
        (..=8, false) => Depth::U8,
        (..=16, false) => Depth::U16,
        _ => return Err(bad("tiff", format!("{bits}-bit samples"))),
    };
    Ok((channels, alpha, depth))
}

fn jp2_info(b: &[u8]) -> Result<Info> {
    let (width, height) = formats::jp2::size(b)?;
    // SIZ: Csiz at 36 (after the 4 marker bytes), then Ssiz per component (bits - 1, top bit = signed).
    let at = b
        .windows(4)
        .position(|w| w == [0xFF, 0x4F, 0xFF, 0x51])
        .unwrap_or(0)
        + 4;
    let s = &b[at..];
    if s.len() < 40 {
        return Err(bad("jpeg2000", "short SIZ marker"));
    }
    let channels = u16::from_be_bytes([s[36], s[37]]) as u32;
    let bits = (0..channels as usize)
        .map(|i| s.get(38 + 3 * i).map_or(8, |&v| (v & 0x7F) as u32 + 1))
        .max()
        .unwrap_or(8);
    Ok(Info {
        width,
        height,
        channels,
        alpha: false, // (a JP2 cdef box can mark one; decode reports it)
        depth: if bits <= 8 { Depth::U8 } else { Depth::U16 },
    })
}

/// What `b` stores (JPEG, PNG, WebP, TIFF, JPEG 2000, FBZC), from its header. AVIF reads as 8-bit RGB.
pub fn info(b: &[u8]) -> Result<Info> {
    let rgb8 = |(width, height): (u32, u32)| Info {
        width,
        height,
        channels: 3,
        alpha: false,
        depth: Depth::U8,
    };
    if crate::image::is_png(b) {
        return png_info(b);
    }
    if crate::is_fbzc(b) {
        return crate::image::fbzc_size(b).map(rgb8);
    }
    if crate::image::avif::is_avif(b) {
        return crate::image::avif::size(b).map(rgb8);
    }
    if formats::webp::is_webp(b) {
        let d =
            image_webp::WebPDecoder::new(std::io::Cursor::new(b)).map_err(|e| bad("webp", e))?;
        let (width, height) = d.dimensions();
        let a = d.has_alpha();
        return Ok(Info {
            width,
            height,
            channels: 3 + a as u32,
            alpha: a,
            depth: Depth::U8,
        });
    }
    if formats::tiff::is_tiff(b) {
        let mut d =
            tiff::decoder::Decoder::new(std::io::Cursor::new(b)).map_err(|e| bad("tiff", e))?;
        let (width, height) = d.dimensions().map_err(|e| bad("tiff", e))?;
        let (channels, alpha, depth) = tiff_layout(&mut d)?;
        return Ok(Info {
            width,
            height,
            channels,
            alpha,
            depth,
        });
    }
    if formats::jp2::is_jp2(b) {
        return jp2_info(b);
    }
    let hd = crate::image::Decoder::new()?.header(b)?;
    Ok(Info {
        width: hd.width,
        height: hd.height,
        channels: if hd.is_gray() { 1 } else { 3 },
        alpha: false,
        depth: Depth::U8,
    })
}

fn decode_native(b: &[u8], jpeg: &mut Option<crate::image::Decoder>, grey: bool) -> Result<Native> {
    if crate::image::is_png(b) {
        use zune_core::colorspace::ColorSpace as Cs;
        use zune_core::result::DecodingResult as R;
        let mut d = zune_png::PngDecoder::new(zune_core::bytestream::ZCursor::new(b));
        d.decode_headers()
            .map_err(|e| Error::Png(format!("{e:?}")))?;
        let (w, h) = d
            .dimensions()
            .ok_or_else(|| Error::Png("no dimensions".into()))?;
        let cs = d
            .colorspace()
            .ok_or_else(|| Error::Png("no colorspace".into()))?;
        let (channels, alpha) = match cs {
            Cs::Luma => (1, false),
            Cs::LumaA => (2, true),
            Cs::RGB => (3, false),
            Cs::RGBA => (4, true),
            c => return Err(Error::Png(format!("colorspace {c:?}"))),
        };
        let (samples, depth) = match d.decode().map_err(|e| Error::Png(format!("{e:?}")))? {
            R::U8(v) => (Samples::U8(v), Depth::U8),
            R::U16(v) => (Samples::U16(v), Depth::U16),
            R::F32(v) => (Samples::F32(v), Depth::F32),
            _ => return Err(Error::Png("unsupported sample type".into())),
        };
        let info = Info {
            width: w as u32,
            height: h as u32,
            channels,
            alpha,
            depth,
        };
        return Ok(Native { info, samples });
    }
    if formats::webp::is_webp(b) {
        let mut d =
            image_webp::WebPDecoder::new(std::io::Cursor::new(b)).map_err(|e| bad("webp", e))?;
        let (width, height) = d.dimensions();
        let a = d.has_alpha();
        let mut v = vec![0; d.output_buffer_size().ok_or_else(|| bad("webp", "size"))?];
        d.read_image(&mut v).map_err(|e| bad("webp", e))?;
        let info = Info {
            width,
            height,
            channels: 3 + a as u32,
            alpha: a,
            depth: Depth::U8,
        };
        return Ok(Native {
            info,
            samples: Samples::U8(v),
        });
    }
    if formats::tiff::is_tiff(b) {
        use tiff::decoder::DecodingResult as R;
        let mut d =
            tiff::decoder::Decoder::new(std::io::Cursor::new(b)).map_err(|e| bad("tiff", e))?;
        let (width, height) = d.dimensions().map_err(|e| bad("tiff", e))?;
        let (channels, alpha, depth) = tiff_layout(&mut d)?;
        let samples = match formats::tiff::read(&mut d)? {
            R::U8(v) => Samples::U8(v),
            R::U16(v) => Samples::U16(v),
            R::F32(v) => Samples::F32(v),
            _ => return Err(bad("tiff", "unsupported sample format")),
        };
        return Ok(Native {
            info: Info {
                width,
                height,
                channels,
                alpha,
                depth,
            },
            samples,
        });
    }
    if formats::jp2::is_jp2(b) {
        let img = jpeg2k::Image::from_bytes_with(b, jpeg2k::DecodeParameters::new())
            .map_err(|e| bad("jpeg2000", e))?;
        let (w, h) = (img.width(), img.height());
        let comps = img.components();
        if comps.is_empty() || comps.iter().any(|c| (c.width(), c.height()) != (w, h)) {
            return Err(bad("jpeg2000", "missing or subsampled components"));
        }
        let channels = comps.len() as u32;
        let alpha = comps.last().is_some_and(|c| c.is_alpha());
        let prec = comps
            .iter()
            .map(|c| c.precision())
            .max()
            .unwrap_or(8)
            .clamp(1, 16);
        let depth = if prec <= 8 { Depth::U8 } else { Depth::U16 };
        let n = w as usize * h as usize;
        let mut v = vec![0u16; n * channels as usize];
        for (k, c) in comps.iter().enumerate() {
            let d = c
                .data()
                .filter(|d| d.len() >= n)
                .ok_or_else(|| bad("jpeg2000", "missing data"))?;
            let p = c.precision().clamp(1, 16);
            let off = if c.is_signed() { 1i32 << (p - 1) } else { 0 };
            let max = (1i32 << p) - 1;
            for i in 0..n {
                v[i * channels as usize + k] = (d[i] + off).clamp(0, max) as u16;
            }
        }
        let samples = match depth {
            Depth::U8 => Samples::U8(v.into_iter().map(|x| x as u8).collect()),
            _ => Samples::U16(v),
        };
        let mut samples = samples;
        if channels >= 3 && img.color_space() == jpeg2k::ColorSpace::Sycc {
            let Samples::U8(v) = &mut samples else {
                return Err(bad("jpeg2000", "sYCC above 8 bits"));
            };
            for px in v.chunks_exact_mut(channels as usize) {
                let rgb = formats::jp2::sycc_to_rgb(px[0], px[1], px[2]);
                px[..3].copy_from_slice(&rgb);
            }
        }
        return Ok(Native {
            info: Info {
                width: w,
                height: h,
                channels,
                alpha,
                depth,
            },
            samples,
        });
    }
    if crate::image::avif::is_avif(b) {
        return Err(bad("avif", "decoded by the engine (dav1d)"));
    }
    let dec = match jpeg {
        Some(d) => d,
        None => jpeg.insert(crate::image::Decoder::new()?),
    };
    let hd = dec.header(b)?;
    let info = Info {
        width: hd.width,
        height: hd.height,
        channels: 3,
        alpha: false,
        depth: Depth::U8,
    };
    let mut v = Vec::new();
    if grey || hd.is_gray() {
        dec.decode_full_grey(b, &mut v)?;
        return Ok(Native {
            info: Info {
                channels: 1,
                ..info
            },
            samples: Samples::U8(v),
        });
    }
    dec.decode_full(b, &mut v)?;
    Ok(Native {
        info,
        samples: Samples::U8(v),
    })
}

/// The brightness of an image of three colour channels, at its stored depth: 0.299 R + 0.587 G + 0.114 B, the
/// weights of JPEG's luma. Integers round to the nearest, 8-bit ones as Pillow's conversion to `L`.
fn to_grey(n: Native) -> Native {
    let c = n.info.channels as usize;
    let sum = |r: f64, g: f64, b: f64| 0.299 * r + 0.587 * g + 0.114 * b;
    let samples = match n.samples {
        Samples::U8(v) => Samples::U8(
            v.chunks_exact(c)
                .map(|p| crate::image::grey8([p[0], p[1], p[2]]))
                .collect(),
        ),
        Samples::U16(v) => Samples::U16(
            v.chunks_exact(c)
                .map(|p| sum(p[0].into(), p[1].into(), p[2].into()).round() as u16)
                .collect(),
        ),
        Samples::F32(v) => Samples::F32(
            v.chunks_exact(c)
                .map(|p| sum(p[0].into(), p[1].into(), p[2].into()) as f32)
                .collect(),
        ),
    };
    Native {
        info: Info {
            channels: 1,
            alpha: false,
            ..n.info
        },
        samples,
    }
}

/// Map a stored channel index for each output channel (None: opaque alpha), or why the change is refused.
fn channel_map(info: &Info, want: u32) -> Result<Vec<Option<usize>>> {
    let (c, a) = (info.channels as usize, info.alpha);
    let colour = c - a as usize;
    let want = want as usize;
    let alpha_at = a.then_some(c - 1);
    let refuse = || {
        Err(Error::Format(
            "pixels",
            format!(
                "an image with {c} channel(s){} cannot become {want}",
                if a { " (alpha last)" } else { "" }
            ),
        ))
    };
    Ok(match (colour, want) {
        _ if c == want => (0..c).map(Some).collect(),
        // grey: repeated into colour, alpha kept / added / dropped
        (1, 1) => vec![Some(0)],
        (1, 2) => vec![Some(0), alpha_at],
        (1, 3) => vec![Some(0); 3],
        (1, 4) => vec![Some(0), Some(0), Some(0), alpha_at],
        // colour: alpha added (opaque) or dropped
        (3, 3) => (0..3).map(Some).collect(),
        (3, 4) => vec![Some(0), Some(1), Some(2), alpha_at],
        _ => return refuse(),
    })
}

/// Decode `b` whole and write it to `out` in `px` (interleaved, native endian): (width, height). `out` holds
/// width x height x `px.bytes()` bytes; [`info`] gives the size first. `jpeg` keeps a JPEG decoder between calls.
pub fn decode(
    b: &[u8],
    px: Pixels,
    out: &mut [u8],
    jpeg: &mut Option<crate::image::Decoder>,
) -> Result<(u32, u32)> {
    let n = match png_small(b) {
        Some(bits) if px.values => png_values(b, bits)?,
        _ => decode_native(b, jpeg, px.channels == 1 && !px.values)?,
    };
    convert(n, px, out)
}

/// Write packed 8-bit RGB (`width` x `height`, e.g. an AVIF the engine decoded) to `out` in `px`, as [`decode`].
pub fn convert_rgb8(
    rgb: &[u8],
    width: u32,
    height: u32,
    px: Pixels,
    out: &mut [u8],
) -> Result<(u32, u32)> {
    let info = Info {
        width,
        height,
        channels: 3,
        alpha: false,
        depth: Depth::U8,
    };
    let n = width as usize * height as usize * 3;
    convert(
        Native {
            info,
            samples: Samples::U8(rgb[..n].to_vec()),
        },
        px,
        out,
    )
}

fn convert(n: Native, px: Pixels, out: &mut [u8]) -> Result<(u32, u32)> {
    let n = if px.channels == 1 && !px.values && n.info.channels - n.info.alpha as u32 == 3 {
        to_grey(n)
    } else {
        n
    };
    let Info {
        width: w,
        height: h,
        channels,
        depth,
        ..
    } = n.info;
    let px_n = w as usize * h as usize;
    if out.len() < px_n * px.bytes() {
        return Err(Error::Format(
            "pixels",
            format!("output {} < {} bytes", out.len(), px_n * px.bytes()),
        ));
    }
    if px.values {
        // (a colour image has no one value per pixel)
        let colour = channels - n.info.alpha as u32;
        if colour != 1 && px.channels == 1 {
            return Err(Error::Format(
                "mask",
                format!("the image stores {colour} colour channels, not one value per pixel"),
            ));
        }
        if depth == Depth::U16 && px.depth == Depth::U8 {
            return Err(Error::Format(
                "mask",
                "the image stores 16-bit values, and the column is read as 8-bit".into(),
            ));
        }
    }
    let map = channel_map(&n.info, px.channels)?;
    let c = channels as usize;
    let out = &mut out[..px_n * px.bytes()];
    match (n.samples, px.depth) {
        (Samples::U8(v), Depth::U8) => put(&v, c, &map, out, [255], |x| [x]),
        (Samples::U8(v), Depth::U16) => {
            let k = if px.values { 1 } else { 257 };
            let widen = |x: u8| (x as u16 * k).to_ne_bytes();
            put(&v, c, &map, out, u16::MAX.to_ne_bytes(), widen)
        }
        (Samples::U8(v), Depth::F32) => put(&v, c, &map, out, 255f32.to_ne_bytes(), |x| {
            (x as f32).to_ne_bytes()
        }),
        (Samples::U16(v), Depth::U8) => put(&v, c, &map, out, [255], |x| [(x >> 8) as u8]),
        (Samples::U16(v), Depth::U16) => {
            put(&v, c, &map, out, u16::MAX.to_ne_bytes(), u16::to_ne_bytes)
        }
        (Samples::U16(v), Depth::F32) => put(&v, c, &map, out, 65535f32.to_ne_bytes(), |x| {
            (x as f32).to_ne_bytes()
        }),
        (Samples::F32(v), Depth::U8) => put(&v, c, &map, out, [255], |x| {
            [x.round().clamp(0.0, 255.0) as u8]
        }),
        (Samples::F32(v), Depth::U16) => put(&v, c, &map, out, u16::MAX.to_ne_bytes(), |x| {
            (x.round().clamp(0.0, 65535.0) as u16).to_ne_bytes()
        }),
        (Samples::F32(v), Depth::F32) => {
            put(&v, c, &map, out, 1f32.to_ne_bytes(), f32::to_ne_bytes)
        }
    }
    Ok((w, h))
}

/// Write the pixels of `v` (`c` samples each) to `out` (`map.len()` samples of `B` bytes each): each output channel
/// is `f` of the stored channel `map` names, or `opaque`.
fn put<S: Copy, const B: usize>(
    v: &[S],
    c: usize,
    map: &[Option<usize>],
    out: &mut [u8],
    opaque: [u8; B],
    f: impl Fn(S) -> [u8; B],
) {
    let out = out.as_chunks_mut::<B>().0;
    let v = &v[..out.len() / map.len() * c];
    if map.len() == c && map.iter().enumerate().all(|(k, &m)| m == Some(k)) {
        // (the stored channels in order: one loop over the samples, which vectorises)
        for (o, &x) in out.iter_mut().zip(v) {
            *o = f(x);
        }
        return;
    }
    for (o, p) in out.chunks_exact_mut(map.len()).zip(v.chunks_exact(c)) {
        for (o, m) in o.iter_mut().zip(map) {
            *o = m.map_or(opaque, |k| f(p[k]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiff::encoder::{TiffEncoder, colortype};

    fn tiff<C: colortype::ColorType>(w: u32, h: u32, data: &[C::Inner]) -> Vec<u8>
    where
        [C::Inner]: tiff::encoder::TiffValue,
    {
        let mut c = std::io::Cursor::new(Vec::new());
        TiffEncoder::new(&mut c)
            .unwrap()
            .write_image::<C>(w, h, data)
            .unwrap();
        c.into_inner()
    }

    fn run(b: &[u8], px: Pixels) -> Result<Vec<u8>> {
        let i = info(b)?;
        let mut out = vec![0; (i.width * i.height) as usize * px.bytes()];
        decode(b, px, &mut out, &mut None)?;
        Ok(out)
    }

    fn u16s(v: &[u8]) -> Vec<u16> {
        v.chunks(2)
            .map(|c| u16::from_ne_bytes([c[0], c[1]]))
            .collect()
    }

    const RGB16: Pixels = Pixels {
        channels: 3,
        depth: Depth::U16,
        values: false,
    };

    /// A PNG of `w` x `h` with one byte per sample packed to `bits`, of `colour` type, with these extra chunks.
    fn png(
        w: usize,
        h: usize,
        bits: usize,
        colour: u8,
        samples: &[u8],
        extra: &[(&[u8; 4], &[u8])],
    ) -> Vec<u8> {
        let chunk = |out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]| {
            out.extend((data.len() as u32).to_be_bytes());
            let body = [kind.as_slice(), data].concat();
            out.extend(&body);
            out.extend(png_crc(&body).to_be_bytes());
        };
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut head = Vec::new();
        head.extend((w as u32).to_be_bytes());
        head.extend((h as u32).to_be_bytes());
        head.extend([bits as u8, colour, 0, 0, 0]);
        chunk(&mut out, b"IHDR", &head);
        for (k, d) in extra {
            chunk(&mut out, k, d);
        }
        let mut raw = Vec::new();
        for row in samples.chunks(w) {
            raw.push(0);
            for group in row.chunks(8 / bits) {
                let byte = group
                    .iter()
                    .enumerate()
                    .fold(0u8, |b, (i, &s)| b | s << (8 - bits * (i + 1)));
                raw.push(byte);
            }
        }
        // zlib with one stored block
        let mut z = vec![0x78, 0x01, 1];
        z.extend((raw.len() as u16).to_le_bytes());
        z.extend((!(raw.len() as u16)).to_le_bytes());
        z.extend(&raw);
        let (a, b) = raw.iter().fold((1u32, 0u32), |(a, b), &x| {
            let a = (a + x as u32) % 65521;
            (a, (b + a) % 65521)
        });
        z.extend((b << 16 | a).to_be_bytes());
        chunk(&mut out, b"IDAT", &z);
        chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn values_are_a_palette_images_indices_and_low_bit_grey_unscaled() {
        let palette: Vec<u8> = (0..16).flat_map(|i| [i * 16, 255 - i, 7]).collect();
        for bits in [1, 2, 4, 8] {
            let (w, h) = (9, 5);
            let max = if bits == 8 { 16 } else { 1 << bits };
            let v: Vec<u8> = (0..w * h).map(|i| (i * 7 % max) as u8).collect();
            let entries = max.min(16) * 3;
            let indexed = png(
                w,
                h,
                bits,
                3,
                &v,
                &[(b"PLTE", &palette[..entries]), (b"tRNS", &[0])],
            );
            let (got, i) = decode_values(&indexed).unwrap();
            assert_eq!(
                (got, i.channels, i.depth),
                (v.clone(), 1, Depth::U8),
                "{bits}"
            );
            let grey = png(w, h, bits, 0, &v, &[]);
            assert_eq!(decode_values(&grey).unwrap().0, v, "{bits}");
        }
    }

    #[test]
    fn values_widen_unscaled_and_refuse_what_would_change_them() {
        let v: Vec<u16> = vec![0, 100, 2000, 65535];
        let b = tiff::<colortype::Gray16>(2, 2, &v);
        let (got, i) = decode_values(&b).unwrap();
        assert_eq!((u16s(&got), i.depth), (v, Depth::U16));
        let mask = |depth| Pixels {
            channels: 1,
            depth,
            values: true,
        };
        let e = run(&b, mask(Depth::U8)).unwrap_err().to_string();
        assert!(e.contains("16-bit values"), "{e}");
        let b = tiff::<colortype::Gray8>(2, 1, &[3, 250]);
        assert_eq!(u16s(&run(&b, mask(Depth::U16)).unwrap()), [3, 250]);
        let b = tiff::<colortype::RGB8>(1, 1, &[1, 2, 3]);
        let e = run(&b, mask(Depth::U8)).unwrap_err().to_string();
        assert!(e.contains("not one value per pixel"), "{e}");
    }

    #[test]
    fn sixteen_bit_rgb_is_kept_exactly_and_narrows_to_the_high_byte() {
        let (w, h) = (7, 5);
        let v: Vec<u16> = (0..w * h * 3).map(|i| (i * 1031) as u16).collect();
        let b = tiff::<colortype::RGB16>(w, h, &v);
        let i = info(&b).unwrap();
        assert_eq!((i.channels, i.alpha, i.depth), (3, false, Depth::U16));
        assert_eq!(u16s(&run(&b, RGB16).unwrap()), v);
        let hi: Vec<u8> = v.iter().map(|&x| (x >> 8) as u8).collect();
        assert_eq!(run(&b, Pixels::RGB8).unwrap(), hi);
    }

    #[test]
    fn eight_bit_widens_by_257_and_grey_repeats() {
        let (w, h) = (4, 3);
        let g: Vec<u8> = (0..w * h).map(|i| (i * 20) as u8).collect();
        let b = tiff::<colortype::Gray8>(w, h, &g);
        assert_eq!(info(&b).unwrap().channels, 1);
        let want: Vec<u16> = g.iter().flat_map(|&x| [x as u16 * 257; 3]).collect();
        assert_eq!(u16s(&run(&b, RGB16).unwrap()), want);
        let one = Pixels {
            channels: 1,
            depth: Depth::U8,
            values: false,
        };
        assert_eq!(run(&b, one).unwrap(), g);
    }

    #[test]
    fn alpha_is_kept_dropped_or_added() {
        let (w, h) = (3, 2);
        let rgba: Vec<u8> = (0..w * h * 4).map(|i| (i * 9) as u8).collect();
        let b = tiff::<colortype::RGBA8>(w, h, &rgba);
        let i = info(&b).unwrap();
        assert_eq!((i.channels, i.alpha), (4, true));
        let four = Pixels {
            channels: 4,
            depth: Depth::U8,
            values: false,
        };
        assert_eq!(run(&b, four).unwrap(), rgba);
        let rgb: Vec<u8> = rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        assert_eq!(run(&b, Pixels::RGB8).unwrap(), rgb);
        let b3 = tiff::<colortype::RGB8>(w, h, &rgb);
        let added: Vec<u8> = rgb
            .chunks(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect();
        assert_eq!(run(&b3, four).unwrap(), added);
    }

    #[test]
    fn colour_becomes_one_channel_of_brightness_and_a_mask_refuses_it() {
        let (w, h) = (5, 4);
        let one = |depth, values| Pixels {
            channels: 1,
            depth,
            values,
        };
        let rgba: Vec<u8> = (0..w * h * 4).map(|i| (i * 37) as u8).collect();
        let grey = |p: &[u8]| {
            (0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64).round() as u8
        };
        let want: Vec<u8> = rgba.chunks(4).map(grey).collect();
        let b4 = tiff::<colortype::RGBA8>(w, h, &rgba);
        assert_eq!(run(&b4, one(Depth::U8, false)).unwrap(), want);
        assert!(run(&b4, one(Depth::U8, true)).is_err());
        // White and black stay white and black, at each depth.
        let ends = tiff::<colortype::RGB16>(2, 1, &[65535, 65535, 65535, 0, 0, 0]);
        assert_eq!(
            u16s(&run(&ends, one(Depth::U16, false)).unwrap()),
            [65535, 0]
        );
        assert_eq!(run(&ends, one(Depth::U8, false)).unwrap(), [255, 0]);
    }

    #[test]
    fn float_samples_are_kept() {
        let (w, h) = (3, 3);
        let f: Vec<f32> = (0..w * h).map(|i| i as f32 * 0.37 - 1.0).collect();
        let b = tiff::<colortype::Gray32Float>(w, h, &f);
        assert_eq!(info(&b).unwrap().depth, Depth::F32);
        let out = run(
            &b,
            Pixels {
                channels: 1,
                depth: Depth::F32,
                values: false,
            },
        )
        .unwrap();
        let got: Vec<f32> = out
            .chunks(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got, f);
    }

    #[test]
    fn fbzc_info_reports_rgb8() {
        let rgb = vec![12u8; 4 * 3 * 3];
        let b = crate::image::fbzc_encode_rgb(&rgb, 4, 3, 1).unwrap();
        let i = info(&b).unwrap();
        assert_eq!(
            (i.width, i.height, i.channels, i.alpha, i.depth),
            (4, 3, 3, false, Depth::U8)
        );
        let iv = info_values(&b).unwrap();
        assert_eq!(
            (iv.width, iv.height, iv.channels, iv.alpha, iv.depth),
            (4, 3, 3, false, Depth::U8)
        );
    }
}

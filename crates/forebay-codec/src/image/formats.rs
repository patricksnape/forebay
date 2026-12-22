//! WebP, TIFF and JPEG 2000: decoded whole on the CPU to packed 8-bit RGB, as PNG is (16-bit samples keep their
//! high byte, alpha is dropped, grey is expanded). Pure Rust decoders: image-webp, tiff, jpeg2k (openjp2).

use crate::image::{Error, Result};

fn err(what: &'static str) -> impl Fn(String) -> Error {
    move |e| Error::Format(what, e)
}

fn check_out(out: &[u8], w: u32, h: u32, what: &'static str) -> Result<usize> {
    let n = w as usize * h as usize * 3;
    if out.len() < n {
        return Err(Error::Format(
            what,
            format!("output {} < {n} bytes", out.len()),
        ));
    }
    Ok(n)
}

/// Pack `src` (`channels` interleaved samples per pixel, each read by `get`) into 8-bit RGB: one channel is grey,
/// two are grey and alpha, three or more are RGB (any further channels, such as alpha, are dropped).
fn pack_rgb<T: Copy>(src: &[T], channels: usize, out: &mut [u8], get: impl Fn(T) -> u8) {
    let px = out.len() / 3;
    for (i, o) in out.as_chunks_mut::<3>().0.iter_mut().enumerate().take(px) {
        let s = &src[i * channels..];
        match channels {
            1 | 2 => o.fill(get(s[0])),
            _ => {
                o[0] = get(s[0]);
                o[1] = get(s[1]);
                o[2] = get(s[2]);
            }
        }
    }
}

pub mod webp {
    use super::*;

    /// RIFF....WEBP
    pub fn is_webp(b: &[u8]) -> bool {
        b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WEBP"
    }

    fn decoder(b: &[u8]) -> Result<image_webp::WebPDecoder<std::io::Cursor<&[u8]>>> {
        image_webp::WebPDecoder::new(std::io::Cursor::new(b))
            .map_err(|e| err("webp")(e.to_string()))
    }

    pub fn size(b: &[u8]) -> Result<(u32, u32)> {
        Ok(decoder(b)?.dimensions())
    }

    /// Decode to packed 8-bit RGB in `out` (alpha dropped); `scratch` holds RGBA images first.
    pub fn decode_rgb(b: &[u8], out: &mut [u8], scratch: &mut Vec<u8>) -> Result<(u32, u32)> {
        let mut d = decoder(b)?;
        let (w, h) = d.dimensions();
        let n = check_out(out, w, h, "webp")?;
        if !d.has_alpha() {
            d.read_image(&mut out[..n])
                .map_err(|e| err("webp")(e.to_string()))?;
            return Ok((w, h));
        }
        scratch.resize(w as usize * h as usize * 4, 0);
        d.read_image(scratch)
            .map_err(|e| err("webp")(e.to_string()))?;
        pack_rgb(&scratch[..], 4, &mut out[..n], |v| v);
        Ok((w, h))
    }
}

pub mod tiff {
    use super::*;
    use ::tiff::ColorType;
    use ::tiff::decoder::{Decoder, DecodingResult};

    /// II*\0 or MM\0* (classic TIFF), or the BigTIFF variants (43).
    pub fn is_tiff(b: &[u8]) -> bool {
        b.len() >= 4 && matches!(&b[..4], b"II*\0" | b"MM\0*" | b"II+\0" | b"MM\0+")
    }

    fn decoder(b: &[u8]) -> Result<Decoder<std::io::Cursor<&[u8]>>> {
        Decoder::new(std::io::Cursor::new(b)).map_err(|e| err("tiff")(e.to_string()))
    }

    /// The first image's samples, interleaved: a planar file (one plane per channel) stores them apart.
    pub(crate) fn read<R: std::io::Read + std::io::Seek>(
        d: &mut Decoder<R>,
    ) -> Result<DecodingResult> {
        let e = |e: ::tiff::TiffError| err("tiff")(e.to_string());
        let mut v = DecodingResult::U8(Vec::new());
        let layout = d.read_image_to_buffer(&mut v).map_err(e)?;
        if layout.planes <= 1 {
            return Ok(v);
        }
        if v.as_buffer(0).as_bytes().len() < layout.complete_len {
            return Err(err("tiff")("its planes are too large to decode".into()));
        }
        fn interleaved<T: Copy>(v: &[T], planes: usize) -> Vec<T> {
            let n = v.len() / planes;
            (0..n)
                .flat_map(|i| (0..planes).map(move |p| v[p * n + i]))
                .collect()
        }
        Ok(match v {
            DecodingResult::U8(v) => DecodingResult::U8(interleaved(&v, layout.planes)),
            DecodingResult::U16(v) => DecodingResult::U16(interleaved(&v, layout.planes)),
            DecodingResult::F32(v) => DecodingResult::F32(interleaved(&v, layout.planes)),
            _ => return Err(err("tiff")("unsupported sample format".into())),
        })
    }

    /// (width, height) of the first image in the file.
    pub fn size(b: &[u8]) -> Result<(u32, u32)> {
        decoder(b)?
            .dimensions()
            .map_err(|e| err("tiff")(e.to_string()))
    }

    /// Decode the first image to packed 8-bit RGB in `out`: grey, grey + alpha, RGB, RGBA and multi-band images
    /// (the first three bands) of 8 or 16 bits per sample. Floating-point, palette, CMYK and YCbCr TIFFs are
    /// unsupported.
    pub fn decode_rgb(b: &[u8], out: &mut [u8]) -> Result<(u32, u32)> {
        let mut d = decoder(b)?;
        let (w, h) = d.dimensions().map_err(|e| err("tiff")(e.to_string()))?;
        let n = check_out(out, w, h, "tiff")?;
        let channels = match d.colortype().map_err(|e| err("tiff")(e.to_string()))? {
            ColorType::Gray(_) => 1,
            ColorType::GrayA(_) => 2,
            ColorType::RGB(_) => 3,
            ColorType::RGBA(_) => 4,
            ColorType::Multiband { num_samples, .. } if num_samples >= 1 => num_samples as usize,
            c => {
                return Err(Error::Format(
                    "tiff",
                    format!("unsupported colour type {c:?}"),
                ));
            }
        };
        match read(&mut d)? {
            DecodingResult::U8(v) => pack_rgb(&v, channels, &mut out[..n], |x| x),
            DecodingResult::U16(v) => pack_rgb(&v, channels, &mut out[..n], |x| (x >> 8) as u8),
            _ => return Err(Error::Format("tiff", "unsupported sample format".into())),
        }
        Ok((w, h))
    }
}

pub mod jp2 {
    use super::*;

    const JP2_SIG: &[u8] = &[
        0, 0, 0, 0x0C, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ];
    const J2K_SOC_SIZ: &[u8] = &[0xFF, 0x4F, 0xFF, 0x51];

    /// A JP2 file (signature box) or a raw J2K codestream (SOC then SIZ).
    pub fn is_jp2(b: &[u8]) -> bool {
        b.starts_with(JP2_SIG) || b.starts_with(J2K_SOC_SIZ)
    }

    /// (width, height) from the codestream's SIZ marker (in a JP2 file, its contiguous codestream box): the image
    /// area Xsiz - XOsiz by Ysiz - YOsiz.
    pub fn size(b: &[u8]) -> Result<(u32, u32)> {
        let at = b
            .windows(4)
            .position(|w| w == J2K_SOC_SIZ)
            .ok_or_else(|| Error::Format("jpeg2000", "no codestream".into()))?;
        let s = &b[at + 4..];
        if s.len() < 22 {
            return Err(Error::Format("jpeg2000", "short SIZ marker".into()));
        }
        let u = |i: usize| u32::from_be_bytes([s[i], s[i + 1], s[i + 2], s[i + 3]]);
        // (Lsiz, Rsiz: 2 bytes each, then Xsiz, Ysiz, XOsiz, YOsiz)
        let (w, h) = (u(4).wrapping_sub(u(12)), u(8).wrapping_sub(u(16)));
        if w == 0 || h == 0 {
            return Err(Error::Format("jpeg2000", "bad dimensions".into()));
        }
        Ok((w, h))
    }

    /// 8-bit sYCC (JFIF full range) to RGB.
    pub fn sycc_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
        let (y, cb, cr) = (y as f32, cb as f32 - 128.0, cr as f32 - 128.0);
        let c = |v: f32| v.round().clamp(0.0, 255.0) as u8;
        [
            c(y + 1.402 * cr),
            c(y - 0.344_136 * cb - 0.714_136 * cr),
            c(y + 1.772 * cb),
        ]
    }

    /// Decode to packed 8-bit RGB in `out`: one component is grey, two are grey and alpha, three or more are RGB
    /// (sYCC converted), at any precision up to 16 bits. Components must share the image's size.
    pub fn decode_rgb(b: &[u8], out: &mut [u8]) -> Result<(u32, u32)> {
        let img = jpeg2k::Image::from_bytes_with(b, jpeg2k::DecodeParameters::new())
            .map_err(|e| err("jpeg2000")(e.to_string()))?;
        let (w, h) = (img.width(), img.height());
        let n = check_out(out, w, h, "jpeg2000")?;
        let comps = img.components();
        let take = match comps.len() {
            0 => return Err(Error::Format("jpeg2000", "no components".into())),
            1 | 2 => 1,
            _ => 3,
        };
        let mut planes = Vec::with_capacity(take);
        for c in &comps[..take] {
            if (c.width(), c.height()) != (w, h) {
                return Err(Error::Format("jpeg2000", "subsampled components".into()));
            }
            let data = c
                .data()
                .filter(|d| d.len() >= w as usize * h as usize)
                .ok_or_else(|| Error::Format("jpeg2000", "missing component data".into()))?;
            let prec = c.precision().clamp(1, 31);
            let off = if c.is_signed() { 1i64 << (prec - 1) } else { 0 };
            planes.push((data, prec, off));
        }
        let to8 = |v: i32, prec: u32, off: i64| -> u8 {
            let v = (v as i64 + off).clamp(0, (1i64 << prec) - 1);
            if prec >= 8 {
                (v >> (prec - 8)) as u8
            } else {
                (v << (8 - prec)) as u8
            }
        };
        let ycc = take == 3 && img.color_space() == jpeg2k::ColorSpace::Sycc;
        for (i, o) in out[..n].as_chunks_mut::<3>().0.iter_mut().enumerate() {
            if take == 1 {
                let (d, p, off) = planes[0];
                o.fill(to8(d[i], p, off));
                continue;
            }
            let [r, g, bl] = [0, 1, 2].map(|k| {
                let (d, p, off) = planes[k];
                to8(d[i], p, off)
            });
            if ycc {
                o.copy_from_slice(&sycc_to_rgb(r, g, bl));
            } else {
                o.copy_from_slice(&[r, g, bl]);
            }
        }
        Ok((w, h))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: u32, h: u32) -> Vec<u8> {
        (0..h * w)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                [
                    (x * 255 / w) as u8,
                    (y * 255 / h) as u8,
                    ((x + 3 * y) % 256) as u8,
                ]
            })
            .collect()
    }

    fn decode(b: &[u8]) -> (u32, u32, Vec<u8>) {
        let (w, h) = crate::image::lossless_size(b, crate::image::Format::Auto).unwrap();
        let mut out = vec![0; (w * h * 3) as usize];
        let wh = crate::image::lossless_decode_rgb(
            b,
            crate::image::Format::Auto,
            &mut out,
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(wh, (w, h));
        (w, h, out)
    }

    #[test]
    fn webp_lossless_rgb_and_rgba() {
        let (w, h) = (37, 21);
        let rgb = gradient(w, h);
        let mut b = Vec::new();
        image_webp::WebPEncoder::new(&mut b)
            .encode(&rgb, w, h, image_webp::ColorType::Rgb8)
            .unwrap();
        assert!(webp::is_webp(&b) && crate::image::is_lossless(&b, crate::image::Format::Auto));
        assert_eq!(decode(&b), (w, h, rgb.clone()));
        let rgba: Vec<u8> = rgb.chunks(3).flat_map(|p| [p[0], p[1], p[2], 77]).collect();
        let mut b = Vec::new();
        image_webp::WebPEncoder::new(&mut b)
            .encode(&rgba, w, h, image_webp::ColorType::Rgba8)
            .unwrap();
        assert_eq!(decode(&b), (w, h, rgb), "alpha dropped");
    }

    #[test]
    fn tiff_rgb8_and_gray16() {
        use ::tiff::encoder::{TiffEncoder, colortype};
        let (w, h) = (33, 19);
        let rgb = gradient(w, h);
        let mut c = std::io::Cursor::new(Vec::new());
        TiffEncoder::new(&mut c)
            .unwrap()
            .write_image::<colortype::RGB8>(w, h, &rgb)
            .unwrap();
        let b = c.into_inner();
        assert!(tiff::is_tiff(&b));
        assert_eq!(decode(&b), (w, h, rgb));
        let grey: Vec<u16> = (0..w * h).map(|i| (i * 97 % 65536) as u16).collect();
        let mut c = std::io::Cursor::new(Vec::new());
        TiffEncoder::new(&mut c)
            .unwrap()
            .write_image::<colortype::Gray16>(w, h, &grey)
            .unwrap();
        let want: Vec<u8> = grey.iter().flat_map(|&v| [(v >> 8) as u8; 3]).collect();
        assert_eq!(
            decode(&c.into_inner()),
            (w, h, want),
            "16-bit keeps the high byte, grey expanded"
        );
    }

    #[test]
    fn jpeg2000_reversible_jp2_and_codestream() {
        let (w, h) = (70, 45);
        let rgb = gradient(w, h);
        let plane = |k: usize| {
            rgb.iter()
                .skip(k)
                .step_by(3)
                .map(|&v| v as i32)
                .collect::<Vec<_>>()
        };
        let image = || {
            let mut core = jpeg2k::CoreImage::new();
            assert!(core.alloc_comps(3));
            (core.x1, core.y1) = (w, h);
            for c in &mut core.comps {
                (c.dx, c.dy, c.prec, c.bpp) = (1, 1, 8, 8);
            }
            assert!(core.set_rgb(w as usize, h as usize, &plane(0), &plane(1), &plane(2)));
            jpeg2k::Image::from_core_image(core)
        };
        let jp2 = image().encode_jp2(jpeg2k::EncodeParameters::new()).unwrap();
        let j2k = image().encode(jpeg2k::EncodeParameters::new()).unwrap();
        assert!(jp2::is_jp2(&jp2) && jp2::is_jp2(&j2k));
        assert_eq!(jp2::size(&jp2).unwrap(), (w, h));
        assert_eq!(decode(&jp2), (w, h, rgb.clone()));
        assert_eq!(decode(&j2k), (w, h, rgb));
    }
}

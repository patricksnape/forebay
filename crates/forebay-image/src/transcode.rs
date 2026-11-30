//! Image transcodes for priming: decode (JPEG, PNG, FBZC), resize, encode (JPEG, PNG, FBZC, or the raw planar
//! output a deterministic lane would produce), all in Rust: libjpeg-turbo, zune-png and fast_image_resize.
//!
//! Images become 8-bit RGB and resize with an area filter when shrinking (bilinear when growing). Masks keep
//! what they store (gray, gray + alpha, RGB or RGBA; 8 or 16 bits per sample) and resize by nearest
//! neighbour, so labels are never blended; they are written as PNG.
use crate::{Decoder, Error, Result, fbzc_decode_rgb, fbzc_size, png_decode_rgb, png_size};
use fast_image_resize as fir;
use turbojpeg_sys as tj;
use zune_core::bit_depth::BitDepth;
use zune_core::colorspace::ColorSpace;

/// What a transcode writes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Codec {
    /// Baseline JPEG, 4:2:0, at `quality` (1-100).
    Jpeg { quality: i32 },
    /// PNG (lossless).
    Png,
    /// FBZC (lossless; RGB images only) in `chunk`-byte frames at zstd `level`.
    Fbzc { chunk: usize, level: i32 },
    /// The lane's output `uint8 [3, out_h, out_w]`: the resized image centred on black (letterbox) or centre
    /// cropped, planar; no container.
    Raw { out_h: u32, out_w: u32 },
}

/// A transcode's result.
#[derive(Debug, Clone)]
pub struct Transcoded {
    pub data: Vec<u8>,
    /// The size of the image written (for `Raw`: the output's).
    pub width: u32,
    pub height: u32,
}

fn is_jpeg(b: &[u8]) -> bool {
    b.starts_with(&[0xFF, 0xD8])
}

fn is_fbzc(b: &[u8]) -> bool {
    forebay_codec::parse(b).is_ok()
}

/// (width, height) of a JPEG, PNG or FBZC image, from its header.
pub fn size(data: &[u8]) -> Result<(u32, u32)> {
    if is_jpeg(data) {
        crate::jpeg_size(data)
    } else if crate::is_png(data) {
        png_size(data)
    } else if is_fbzc(data) {
        fbzc_size(data)
    } else {
        Err(Error::Png("not a JPEG, PNG or FBZC image".into()))
    }
}

/// Decode a JPEG, PNG or FBZC image to packed 8-bit RGB: (pixels, width, height).
pub fn decode_rgb(data: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    if is_jpeg(data) {
        let mut out = Vec::new();
        let d = Decoder::new()?.decode_full(data, &mut out)?;
        out.truncate((d.width * d.height * 3) as usize);
        return Ok((out, d.width, d.height));
    }
    let (w, h) = size(data)?;
    let mut out = vec![0u8; (w * h * 3) as usize];
    let mut scratch = Vec::new();
    if is_fbzc(data) {
        fbzc_decode_rgb(data, &mut out, &mut scratch)?;
    } else {
        png_decode_rgb(data, &mut out, &mut scratch)?;
    }
    Ok((out, w, h))
}

/// A mask as stored: its samples (16-bit big endian), size, colorspace and depth.
struct Mask {
    data: Vec<u8>,
    width: u32,
    height: u32,
    colorspace: ColorSpace,
    depth: BitDepth,
}

fn decode_mask(data: &[u8]) -> Result<Mask> {
    use zune_core::options::DecoderOptions;
    let err = |e: zune_png::error::PngDecodeErrors| Error::Png(format!("{e:?}"));
    if !crate::is_png(data) {
        return Err(Error::Png("masks are PNG".into()));
    }
    let opts = DecoderOptions::default().set_byte_endian(zune_core::bit_depth::ByteEndian::BE);
    let mut d =
        zune_png::PngDecoder::new_with_options(zune_core::bytestream::ZCursor::new(data), opts);
    d.decode_headers().map_err(err)?;
    let (w, h) = d
        .dimensions()
        .ok_or_else(|| Error::Png("no dimensions".into()))?;
    let colorspace = d
        .colorspace()
        .ok_or_else(|| Error::Png("no colorspace".into()))?;
    let depth = d.depth().ok_or_else(|| Error::Png("no depth".into()))?;
    let data = d.decode_raw().map_err(err)?;
    Ok(Mask {
        data,
        width: w as u32,
        height: h as u32,
        colorspace,
        depth,
    })
}

/// Nearest-neighbour resize of packed pixels of `px` bytes (pixel centres; never blends values).
fn nearest(src: &[u8], (w, h): (u32, u32), px: usize, (ow, oh): (u32, u32)) -> Vec<u8> {
    let mut out = vec![0u8; (ow * oh) as usize * px];
    let xs: Vec<usize> = (0..ow)
        .map(|x| (((x as f64 + 0.5) * w as f64 / ow as f64) as usize).min(w as usize - 1))
        .collect();
    for y in 0..oh as usize {
        let sy = (((y as f64 + 0.5) * h as f64 / oh as f64) as usize).min(h as usize - 1);
        let row = &src[sy * w as usize * px..(sy + 1) * w as usize * px];
        let dst = &mut out[y * ow as usize * px..(y + 1) * ow as usize * px];
        for (x, &sx) in xs.iter().enumerate() {
            dst[x * px..(x + 1) * px].copy_from_slice(&row[sx * px..(sx + 1) * px]);
        }
    }
    out
}

/// Resize packed RGB: area filter when shrinking, bilinear when growing.
fn resize_rgb(rgb: Vec<u8>, (w, h): (u32, u32), (ow, oh): (u32, u32)) -> Result<Vec<u8>> {
    if (w, h) == (ow, oh) {
        return Ok(rgb);
    }
    let err = |e: String| Error::Png(format!("resize: {e}"));
    let src = fir::images::Image::from_vec_u8(w, h, rgb, fir::PixelType::U8x3)
        .map_err(|e| err(e.to_string()))?;
    let mut dst = fir::images::Image::new(ow, oh, fir::PixelType::U8x3);
    let filter = if ow < w || oh < h {
        fir::FilterType::Box
    } else {
        fir::FilterType::Bilinear
    };
    let opts = fir::ResizeOptions::new().resize_alg(fir::ResizeAlg::Convolution(filter));
    fir::Resizer::new()
        .resize(&src, &mut dst, &opts)
        .map_err(|e| err(e.to_string()))?;
    Ok(dst.into_vec())
}

/// Encode packed 8-bit RGB as a baseline 4:2:0 JPEG at `quality`.
pub fn encode_jpeg(rgb: &[u8], width: u32, height: u32, quality: i32) -> Result<Vec<u8>> {
    // SAFETY: the handle is created, used and destroyed here; `rgb` holds width * height * 3 bytes (checked);
    // libjpeg-turbo allocates the output, which is copied out and freed with tjFree.
    unsafe {
        if rgb.len() < (width * height * 3) as usize {
            return Err(Error::Png(format!(
                "jpeg encode: {} bytes for {width} x {height} RGB",
                rgb.len()
            )));
        }
        let h = tj::tjInitCompress();
        if h.is_null() {
            return Err(Error::Png("jpeg encode: tjInitCompress failed".into()));
        }
        let mut buf: *mut std::ffi::c_uchar = std::ptr::null_mut();
        let mut len: std::ffi::c_ulong = 0;
        let rc = tj::tjCompress2(
            h,
            rgb.as_ptr(),
            width as i32,
            0,
            height as i32,
            tj::TJPF_TJPF_RGB,
            &mut buf,
            &mut len,
            tj::TJSAMP_TJSAMP_420,
            quality.clamp(1, 100),
            0,
        );
        let out = if rc == 0 && !buf.is_null() {
            Ok(std::slice::from_raw_parts(buf, len as usize).to_vec())
        } else {
            let msg = std::ffi::CStr::from_ptr(tj::tjGetErrorStr2(h))
                .to_string_lossy()
                .into_owned();
            Err(Error::Png(format!("jpeg encode: {msg}")))
        };
        if !buf.is_null() {
            tj::tjFree(buf);
        }
        tj::tjDestroy(h);
        out
    }
}

/// Encode packed samples (16-bit big endian) as PNG.
pub fn encode_png(
    data: &[u8],
    width: u32,
    height: u32,
    colorspace: ColorSpace,
    depth: BitDepth,
) -> Result<Vec<u8>> {
    let opts =
        zune_core::options::EncoderOptions::new(width as usize, height as usize, colorspace, depth);
    let mut out = Vec::new();
    zune_png::PngEncoder::new(data, opts)
        .encode(&mut out)
        .map_err(|e| Error::Png(format!("png encode: {e:?}")))?;
    Ok(out)
}

/// The lane's planar output: `rgb` (h x w) centred in `out_h x out_w` on black, or centre-cropped to it.
fn lane_output(rgb: &[u8], (w, h): (u32, u32), (out_w, out_h): (u32, u32)) -> Vec<u8> {
    let (w, h, ow, oh) = (w as usize, h as usize, out_w as usize, out_h as usize);
    let mut out = vec![0u8; 3 * ow * oh];
    let (dy, dx) = (oh.saturating_sub(h) / 2, ow.saturating_sub(w) / 2);
    let (sy, sx) = (h.saturating_sub(oh) / 2, w.saturating_sub(ow) / 2);
    let (ch, cw) = (h.min(oh), w.min(ow));
    for y in 0..ch {
        for x in 0..cw {
            let s = ((sy + y) * w + sx + x) * 3;
            for c in 0..3 {
                out[c * oh * ow + (dy + y) * ow + dx + x] = rgb[s + c];
            }
        }
    }
    out
}

/// Decoded pixels for comparison (prime's verify): images as packed 8-bit RGB, masks as stored (16-bit samples
/// big endian). Returns (samples, width, height, components, bytes per sample).
pub fn decode(data: &[u8], mask: bool) -> Result<(Vec<u8>, u32, u32, usize, usize)> {
    if mask {
        let m = decode_mask(data)?;
        let c = m.colorspace.num_components();
        return Ok((m.data, m.width, m.height, c, m.depth.size_of()));
    }
    let (rgb, w, h) = decode_rgb(data)?;
    Ok((rgb, w, h, 3, 1))
}

/// Transcode one image: decode, resize to `size` ((width, height); `None`: keep), encode as `codec`. A `mask`
/// keeps its stored samples, resizes by nearest neighbour and is written as PNG (the only lossless codec for
/// masks).
pub fn transcode(
    data: &[u8],
    mask: bool,
    size: Option<(u32, u32)>,
    codec: Codec,
) -> Result<Transcoded> {
    if mask {
        if codec != Codec::Png {
            return Err(Error::Png("mask transcode: png only (lossless)".into()));
        }
        let m = decode_mask(data)?;
        let px = m.colorspace.num_components() * m.depth.size_of();
        let (w, h) = size.unwrap_or((m.width, m.height));
        let pixels = if (w, h) == (m.width, m.height) {
            m.data
        } else {
            nearest(&m.data, (m.width, m.height), px, (w, h))
        };
        return Ok(Transcoded {
            data: encode_png(&pixels, w, h, m.colorspace, m.depth)?,
            width: w,
            height: h,
        });
    }
    let (rgb, w0, h0) = decode_rgb(data)?;
    let (w, h) = size.unwrap_or((w0, h0));
    let rgb = resize_rgb(rgb, (w0, h0), (w, h))?;
    let data = match codec {
        Codec::Jpeg { quality } => encode_jpeg(&rgb, w, h, quality)?,
        Codec::Png => encode_png(&rgb, w, h, ColorSpace::RGB, BitDepth::Eight)?,
        Codec::Fbzc { chunk, level } => forebay_codec::encode(
            &rgb,
            forebay_codec::Filter::Rgb8 {
                width: w,
                height: h,
            },
            chunk,
            level,
        )
        .map_err(|e| Error::Fbzc(e.to_string()))?,
        Codec::Raw { out_h, out_w } => {
            return Ok(Transcoded {
                data: lane_output(&rgb, (w, h), (out_w, out_h)),
                width: out_w,
                height: out_h,
            });
        }
    };
    Ok(Transcoded {
        data,
        width: w,
        height: h,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: u32, h: u32) -> Vec<u8> {
        (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| {
                    [
                        (x * 255 / w) as u8,
                        (y * 255 / h) as u8,
                        ((x + y) % 256) as u8,
                    ]
                })
            })
            .collect()
    }

    #[test]
    fn jpeg_and_png_roundtrip_with_resize() {
        let rgb = gradient(64, 48);
        let png = encode_png(&rgb, 64, 48, ColorSpace::RGB, BitDepth::Eight).unwrap();
        assert_eq!(decode_rgb(&png).unwrap(), (rgb.clone(), 64, 48)); // lossless
        let t = transcode(&png, false, Some((32, 24)), Codec::Jpeg { quality: 95 }).unwrap();
        assert_eq!((t.width, t.height), (32, 24));
        let (back, w, h) = decode_rgb(&t.data).unwrap();
        assert_eq!((w, h), (32, 24));
        let small = resize_rgb(rgb, (64, 48), (32, 24)).unwrap();
        let err = back
            .iter()
            .zip(&small)
            .map(|(a, b)| (*a as i32 - *b as i32).abs())
            .max()
            .unwrap();
        assert!(err <= 12, "jpeg q95 error {err}");
        let f = transcode(
            &png,
            false,
            None,
            Codec::Fbzc {
                chunk: 1 << 15,
                level: 3,
            },
        )
        .unwrap();
        assert_eq!(decode_rgb(&f.data).unwrap().0, decode_rgb(&png).unwrap().0);
    }

    #[test]
    fn masks_keep_labels_and_depth() {
        // 16-bit gray labels: nearest neighbour keeps exactly the stored values.
        let (w, h) = (8u32, 6u32);
        let labels: Vec<u16> = (0..w * h)
            .map(|i| [0u16, 7, 300, 65535][(i % 4) as usize])
            .collect();
        let be: Vec<u8> = labels.iter().flat_map(|v| v.to_be_bytes()).collect();
        let png = encode_png(&be, w, h, ColorSpace::Luma, BitDepth::Sixteen).unwrap();
        let t = transcode(&png, true, Some((4, 3)), Codec::Png).unwrap();
        let m = decode_mask(&t.data).unwrap();
        assert_eq!((m.width, m.height, m.depth), (4, 3, BitDepth::Sixteen));
        let got: Vec<u16> = m
            .data
            .chunks(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        assert!(got.iter().all(|v| [0u16, 7, 300, 65535].contains(v)));
        assert!(transcode(&png, true, None, Codec::Jpeg { quality: 90 }).is_err());
    }

    #[test]
    fn raw_lane_output_centres() {
        let rgb = gradient(10, 4);
        let png = encode_png(&rgb, 10, 4, ColorSpace::RGB, BitDepth::Eight).unwrap();
        let t = transcode(&png, false, None, Codec::Raw { out_h: 6, out_w: 6 }).unwrap();
        assert_eq!(t.data.len(), 3 * 6 * 6);
        // rows 0 and 5 are the letterbox (black); columns are the centre 6 of 10 (offset 2)
        assert!(t.data[..6].iter().all(|&v| v == 0));
        assert_eq!(t.data[6], rgb[2 * 3]);
    }
}

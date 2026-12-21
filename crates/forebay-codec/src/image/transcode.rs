//! Image transcodes for priming: decode (JPEG, PNG, AVIF, WebP, TIFF, JPEG 2000, FBZC), resize, encode (JPEG,
//! PNG, FBZC, or the raw planar output a deterministic lane would produce), all in Rust: libjpeg-turbo, zune-png,
//! libdav1d and fast_image_resize.
//!
//! Images become 8-bit RGB and resize by area averaging when shrinking (OpenCV's INTER_AREA; bilinear when growing). Masks keep
//! what they store (gray, gray + alpha, RGB or RGBA; 8 or 16 bits per sample) and resize by nearest
//! neighbour, so labels are never blended; they are written as PNG.
use crate::image::{Decoder, Error, Result, fbzc_decode_rgb, fbzc_size, native, png_size};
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
    crate::parse(b).is_ok()
}

/// (width, height) of a JPEG, PNG, AVIF, WebP, TIFF, JPEG 2000 or FBZC image, from its header.
pub fn size(data: &[u8]) -> Result<(u32, u32)> {
    if is_jpeg(data) {
        crate::image::jpeg_size(data)
    } else if crate::image::is_png(data) {
        png_size(data)
    } else if is_fbzc(data) {
        fbzc_size(data)
    } else if crate::image::is_lossless(data, crate::image::Format::Auto) {
        crate::image::lossless_size(data, crate::image::Format::Auto)
    } else {
        Err(Error::Png(
            "not a JPEG, PNG, AVIF, WebP, TIFF, JPEG 2000 or FBZC image".into(),
        ))
    }
}

/// Decode a JPEG, PNG, AVIF (with the `libav` feature), WebP, TIFF, JPEG 2000 or FBZC image to packed 8-bit RGB:
/// (pixels, width, height).
pub fn decode_rgb(data: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    if is_jpeg(data) {
        let mut out = Vec::new();
        let d = Decoder::new()?.decode_full(data, &mut out)?;
        out.truncate((d.width * d.height * 3) as usize);
        return Ok((out, d.width, d.height));
    }
    let (w, h) = size(data)?;
    let mut out = vec![0u8; (w * h * 3) as usize];
    if crate::image::avif::is_avif(data) {
        // (the decoder the image lanes use: libdav1d, then the AVIF's own colour conversion)
        #[cfg(feature = "libav")]
        {
            crate::libav::decode_avif_rgb(data, &mut out).map_err(Error::Avif)?;
            return Ok((out, w, h));
        }
        #[cfg(not(feature = "libav"))]
        return Err(Error::Avif(
            "decoding needs forebay-codec's libav feature (libdav1d)".into(),
        ));
    }
    let mut scratch = Vec::new();
    if is_fbzc(data) {
        fbzc_decode_rgb(data, &mut out, &mut scratch)?;
    } else {
        crate::image::lossless_decode_rgb(
            data,
            crate::image::Format::Auto,
            &mut out,
            &mut scratch,
        )?;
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
    if !crate::image::is_png(data) {
        return Err(Error::Png("masks are PNG".into()));
    }
    if native::png_small(data).is_some() {
        // (a palette's indices, or grey levels unscaled, as the image lane reads a mask)
        let (data, i) = native::decode_values(data)?;
        return Ok(Mask {
            data,
            width: i.width,
            height: i.height,
            colorspace: ColorSpace::Luma,
            depth: BitDepth::Eight,
        });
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

/// Per output index along one axis of `n` -> `on` samples (`on <= n`): the source indices it covers and their
/// weights, each the overlap of the source pixel with the output pixel's footprint `[i * n / on, (i + 1) * n / on)`
/// over the footprint's width (OpenCV's INTER_AREA).
fn area_weights(n: u32, on: u32) -> Vec<Vec<(usize, f32)>> {
    let scale = n as f64 / on as f64;
    (0..on)
        .map(|i| {
            let a = i as f64 * scale;
            let b = ((i + 1) as f64 * scale).min(n as f64);
            let mut out = Vec::new();
            let mut x = a.floor() as usize;
            while (x as f64) < b {
                let lo = (x as f64).max(a);
                let hi = ((x + 1) as f64).min(b);
                if hi > lo {
                    out.push((x, ((hi - lo) / (b - a)) as f32));
                }
                x += 1;
            }
            out
        })
        .collect()
}

/// Shrink packed RGB by area averaging (OpenCV's INTER_AREA): each output pixel is the mean of the source pixels
/// under its footprint, a pixel on the edge counted by the share of it inside. Horizontal, then vertical.
fn area_shrink_rgb(rgb: &[u8], (w, h): (u32, u32), (ow, oh): (u32, u32)) -> Vec<u8> {
    let wx = area_weights(w, ow);
    let wy = area_weights(h, oh);
    let (w, ow) = (w as usize, ow as usize);
    let mut tmp = vec![0f32; h as usize * ow * 3];
    for y in 0..h as usize {
        let src = &rgb[y * w * 3..(y + 1) * w * 3];
        let dst = &mut tmp[y * ow * 3..(y + 1) * ow * 3];
        for (ox, taps) in wx.iter().enumerate() {
            let mut acc = [0f32; 3];
            for &(x, k) in taps {
                for c in 0..3 {
                    acc[c] += src[x * 3 + c] as f32 * k;
                }
            }
            dst[ox * 3..ox * 3 + 3].copy_from_slice(&acc);
        }
    }
    let mut out = vec![0u8; oh as usize * ow * 3];
    for (oy, taps) in wy.iter().enumerate() {
        let dst = &mut out[oy * ow * 3..(oy + 1) * ow * 3];
        let mut acc = vec![0f32; ow * 3];
        for &(y, k) in taps {
            let row = &tmp[y * ow * 3..(y + 1) * ow * 3];
            for (a, v) in acc.iter_mut().zip(row) {
                *a += v * k;
            }
        }
        for (d, a) in dst.iter_mut().zip(acc) {
            *d = a.round_ties_even().clamp(0.0, 255.0) as u8; // (OpenCV's lrint)
        }
    }
    out
}

/// Resize packed RGB: area averaging when shrinking (both sides; OpenCV's INTER_AREA), bilinear otherwise.
fn resize_rgb(rgb: Vec<u8>, (w, h): (u32, u32), (ow, oh): (u32, u32)) -> Result<Vec<u8>> {
    if (w, h) == (ow, oh) {
        return Ok(rgb);
    }
    if ow <= w && oh <= h {
        return Ok(area_shrink_rgb(&rgb, (w, h), (ow, oh)));
    }
    let err = |e: String| Error::Png(format!("resize: {e}"));
    let src = fir::images::Image::from_vec_u8(w, h, rgb, fir::PixelType::U8x3)
        .map_err(|e| err(e.to_string()))?;
    let mut dst = fir::images::Image::new(ow, oh, fir::PixelType::U8x3);
    let opts = fir::ResizeOptions::new()
        .resize_alg(fir::ResizeAlg::Convolution(fir::FilterType::Bilinear));
    fir::Resizer::new()
        .resize(&src, &mut dst, &opts)
        .map_err(|e| err(e.to_string()))?;
    Ok(dst.into_vec())
}

/// Encode packed 8-bit RGB as a baseline 4:2:0 JPEG at `quality`.
pub fn encode_jpeg(rgb: &[u8], width: u32, height: u32, quality: i32) -> Result<Vec<u8>> {
    encode_jpeg_as(rgb, width, height, quality, tj::TJSAMP_TJSAMP_420)
}

/// The chroma subsampling to encode a transcode of `data` with: a JPEG source's own (a 4:4:4 source keeps its
/// colour detail), else 4:2:0.
fn subsampling_of(data: &[u8]) -> i32 {
    if is_jpeg(data)
        && let Ok(h) = Decoder::new().and_then(|mut d| d.header(data))
        && h.subsamp >= 0
    {
        return h.subsamp;
    }
    tj::TJSAMP_TJSAMP_420
}

/// Encode packed 8-bit RGB as a JPEG with libjpeg-turbo's chroma subsampling `subsamp` (`TJSAMP_*`).
fn encode_jpeg_as(
    rgb: &[u8],
    width: u32,
    height: u32,
    quality: i32,
    subsamp: i32,
) -> Result<Vec<u8>> {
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
            subsamp,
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

/// Encode interleaved pixels (`height x width x channels`, 8-bit, or 16-bit in native byte order) as a PNG, or
/// 8-bit RGB as a JPEG of `quality`: the images of `forebay.writer.Image`.
pub fn encode_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: u32,
    bits: u32,
    jpeg: bool,
    quality: i32,
) -> Result<Vec<u8>> {
    let n = width as usize * height as usize * channels as usize * (bits as usize / 8);
    if !matches!(bits, 8 | 16) || !(1..=4).contains(&channels) || pixels.len() != n {
        return Err(Error::Png(format!(
            "encode: {} bytes for {height} x {width} x {channels} samples of {bits} bits",
            pixels.len()
        )));
    }
    if jpeg {
        if bits != 8 || channels != 3 {
            return Err(Error::Png(
                "encode: JPEG takes 8-bit RGB (PNG is lossless for the rest)".into(),
            ));
        }
        return encode_jpeg(pixels, width, height, quality);
    }
    let colorspace = match channels {
        1 => ColorSpace::Luma,
        2 => ColorSpace::LumaA,
        3 => ColorSpace::RGB,
        _ => ColorSpace::RGBA,
    };
    if bits == 8 {
        return encode_png(pixels, width, height, colorspace, BitDepth::Eight);
    }
    // (PNG's 16-bit samples are big endian)
    let be: Vec<u8> = pixels
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|c| u16::from_ne_bytes(*c).to_be_bytes())
        .collect();
    encode_png(&be, width, height, colorspace, BitDepth::Sixteen)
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
        Codec::Jpeg { quality } => encode_jpeg_as(&rgb, w, h, quality, subsampling_of(data))?,
        Codec::Png => encode_png(&rgb, w, h, ColorSpace::RGB, BitDepth::Eight)?,
        Codec::Fbzc { chunk, level } => crate::encode(
            &rgb,
            crate::Filter::Rgb8 {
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
    fn area_shrink_averages_footprints() {
        // 3 -> 2 columns: footprints [0, 1.5) and [1.5, 3): output 0 = (a + b / 2) / 1.5.
        let w = area_weights(3, 2);
        assert_eq!(w[0], vec![(0, 1.0 / 1.5), (1, 0.5 / 1.5)]);
        assert_eq!(w[1], vec![(1, 0.5 / 1.5), (2, 1.0 / 1.5)]);
        let px: Vec<u8> = [30u8, 60, 90].iter().flat_map(|&v| [v, v, v]).collect();
        let out = area_shrink_rgb(&px, (3, 1), (2, 1));
        assert_eq!(&out[..], &[40, 40, 40, 80, 80, 80]);
        // An integer ratio is a plain mean, and a constant image stays constant.
        assert_eq!(
            area_shrink_rgb(&[10, 10, 10, 20, 20, 20], (2, 1), (1, 1)),
            vec![15, 15, 15]
        );
        assert!(
            area_shrink_rgb(&[77u8; 7 * 5 * 3], (7, 5), (3, 2))
                .iter()
                .all(|&v| v == 77)
        );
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

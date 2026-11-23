//! Crop-aware JPEG decoding for training loaders.
//!
//! A training crop (e.g. RandomResizedCrop) is drawn from the image size *before* decoding, so the
//! decoder only has to produce the crop, at the smallest resolution that still covers the output
//! size. libjpeg-turbo does both cheaply: DCT-domain scaling (n/8, skipping most of the IDCT work)
//! and region cropping (whole iMCU columns outside the region are never decoded or colour-converted;
//! rows above it are entropy-decoded but not reconstructed, rows below it not at all).
//!
//! [`Decoder::decode_crop`] returns the decoded pixels plus the crop's exact position inside them,
//! so the caller (CPU resizer or a GPU kernel) finishes the crop and resize.
use std::ffi::CStr;

use turbojpeg_sys as tj;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("libjpeg-turbo: {0}")]
    Tj(String),
    #[error("unsupported JPEG: {0}")]
    Unsupported(&'static str),
    #[error("png: {0}")]
    Png(String),
    #[error("fbl: {0}")]
    Fbl(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Width, height and chroma subsampling of a JPEG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub width: u32,
    pub height: u32,
    subsamp: i32,
}

/// A rectangle in source-image pixels (fractional: crops come from continuous distributions).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Decoded pixels (packed RGB, `width * height * 3` bytes at the start of the buffer) and where the
/// requested crop lies inside them, in decoded pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decoded {
    pub width: u32,
    pub height: u32,
    /// The crop inside the decoded pixels.
    pub crop: Rect,
    /// DCT scaling used, in eighths (8 = full resolution).
    pub eighths: u32,
}

/// One libjpeg-turbo decompressor (not thread-safe: one per worker thread).
pub struct Decoder {
    h: tj::tjhandle,
}

// SAFETY: a TurboJPEG handle is owned exclusively by this struct; moving it to another thread is fine
// (the library has no thread affinity), only concurrent use is not, which `&mut self` prevents.
unsafe impl Send for Decoder {}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: `h` came from tj3Init and is destroyed once.
        unsafe { tj::tj3Destroy(self.h) }
    }
}

impl Decoder {
    pub fn new() -> Result<Self> {
        // SAFETY: plain constructor; a null handle is checked below.
        let h = unsafe { tj::tj3Init(tj::TJINIT_TJINIT_DECOMPRESS as i32) };
        if h.is_null() {
            return Err(Error::Tj("tj3Init failed".into()));
        }
        Ok(Decoder { h })
    }

    fn err(&self) -> Error {
        // SAFETY: tj3GetErrorStr returns a NUL-terminated string owned by the handle.
        let s = unsafe { CStr::from_ptr(tj::tj3GetErrorStr(self.h)) };
        Error::Tj(s.to_string_lossy().into_owned())
    }

    fn check(&self, rc: i32) -> Result<()> {
        if rc == 0 { Ok(()) } else { Err(self.err()) }
    }

    /// Reads the header (size, subsampling) without decoding.
    pub fn header(&mut self, jpeg: &[u8]) -> Result<Header> {
        // SAFETY: `jpeg` is a valid buffer of the given length for the duration of the call.
        let rc = unsafe { tj::tj3DecompressHeader(self.h, jpeg.as_ptr(), jpeg.len() as _) };
        self.check(rc)?;
        // SAFETY: plain getters on a valid handle.
        let (w, h, s) = unsafe {
            (
                tj::tj3Get(self.h, tj::TJPARAM_TJPARAM_JPEGWIDTH as i32),
                tj::tj3Get(self.h, tj::TJPARAM_TJPARAM_JPEGHEIGHT as i32),
                tj::tj3Get(self.h, tj::TJPARAM_TJPARAM_SUBSAMP as i32),
            )
        };
        if w <= 0 || h <= 0 {
            return Err(Error::Unsupported("bad dimensions"));
        }
        Ok(Header {
            width: w as u32,
            height: h as u32,
            subsamp: s,
        })
    }

    /// Decodes the whole image at full resolution into `out` (resized as needed).
    pub fn decode_full(&mut self, jpeg: &[u8], out: &mut Vec<u8>) -> Result<Decoded> {
        let hd = self.header(jpeg)?;
        let full = Rect {
            x: 0.0,
            y: 0.0,
            w: hd.width as f64,
            h: hd.height as f64,
        };
        let p = CropPlan::new(hd, full, 8, false);
        out.resize(p.bytes(), 0);
        self.decode_into(jpeg, &p, out)
    }

    /// Decodes just enough of `jpeg` to produce `crop` (source pixels) at >= `min` (w, h): see
    /// [`CropPlan::for_output`]. Resizes `out` to fit.
    pub fn decode_crop(
        &mut self,
        jpeg: &[u8],
        hd: Header,
        crop: Rect,
        min: (u32, u32),
        scale: bool,
        out: &mut Vec<u8>,
    ) -> Result<Decoded> {
        let p = CropPlan::for_output(hd, crop, min, scale);
        out.resize(p.bytes(), 0);
        self.decode_into(jpeg, &p, out)
    }

    /// Decodes per `plan` into `out` (at least `plan.bytes()` long; packed RGB, pitch width * 3).
    /// The header of this `jpeg` must be the last one read on this decoder ([`Decoder::header`]).
    pub fn decode_into(&mut self, jpeg: &[u8], plan: &CropPlan, out: &mut [u8]) -> Result<Decoded> {
        assert!(out.len() >= plan.bytes(), "output buffer too small");
        // libjpeg-turbo matches scaling factors as reduced fractions (1/1, 1/2, 3/8, ...).
        let g = gcd(plan.eighths, 8);
        let sf = tj::tjscalingfactor {
            num: (plan.eighths / g) as i32,
            denom: (8 / g) as i32,
        };
        // SAFETY: valid handle; the header of this jpeg was read on it (documented precondition).
        self.check(unsafe { tj::tj3SetScalingFactor(self.h, sf) })?;
        let reg = if plan.whole {
            tj::tjregion {
                x: 0,
                y: 0,
                w: 0,
                h: 0,
            }
        } else {
            tj::tjregion {
                x: plan.x,
                y: plan.y,
                w: plan.width as i32,
                h: plan.height as i32,
            }
        };
        // SAFETY: valid handle; the region obeys the iMCU alignment rule (CropPlan::new).
        self.check(unsafe { tj::tj3SetCroppingRegion(self.h, reg) })?;
        // SAFETY: `out` holds >= width * height * 3 bytes = pitch * destination height (packed RGB).
        let rc = unsafe {
            tj::tj3Decompress8(
                self.h,
                jpeg.as_ptr(),
                jpeg.len() as _,
                out.as_mut_ptr(),
                (plan.width * 3) as i32,
                tj::TJPF_TJPF_RGB,
            )
        };
        self.check(rc)?;
        Ok(Decoded {
            width: plan.width,
            height: plan.height,
            crop: plan.crop,
            eighths: plan.eighths,
        })
    }
}

/// What [`Decoder::decode_into`] will produce for a crop: computed from the header alone, so a
/// caller can reserve the output space (e.g. in a pinned batch buffer) before decoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CropPlan {
    /// DCT scaling in eighths (8 = full resolution).
    pub eighths: u32,
    /// Decoded region in scaled-image pixels (x aligned to the scaled iMCU width).
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    /// The crop inside the decoded region, in decoded pixels.
    pub crop: Rect,
    whole: bool,
}

impl CropPlan {
    /// The smallest power-of-two DCT scale n/8 at which `crop` still covers `min` (w, h)
    /// (`scale = false` keeps full resolution), cropped to whole iMCU columns and the crop's rows.
    pub fn for_output(hd: Header, crop: Rect, (min_w, min_h): (u32, u32), scale: bool) -> Self {
        let mut eighths = 8;
        if scale {
            // libjpeg-turbo's fast scaled IDCTs are the power-of-two ones.
            while eighths > 1
                && crop.w * (eighths / 2) as f64 / 8.0 >= min_w as f64
                && crop.h * (eighths / 2) as f64 / 8.0 >= min_h as f64
            {
                eighths /= 2;
            }
        }
        Self::new(hd, crop, eighths, true)
    }

    fn new(hd: Header, crop: Rect, eighths: u32, region: bool) -> Self {
        let s = eighths as f64 / 8.0;
        // Scaled image size: TJSCALED(dim) = ceil(dim * num / denom).
        let sw = (hd.width as u64 * eighths as u64).div_ceil(8) as i32;
        let sh = (hd.height as u64 * eighths as u64).div_ceil(8) as i32;
        let (rx, ry, rw, rh) = if region && hd.subsamp >= 0 {
            // iMCU width per TJSAMP (turbojpeg.h `tjMCUWidth`, a header-only table): 444, 422, 420,
            // GRAY, 440, 411, 441.
            const MCU_W: [i32; 7] = [8, 16, 16, 8, 8, 32, 8];
            let mcu = MCU_W.get(hd.subsamp as usize).copied().unwrap_or(8);
            let smcu = ((mcu as u32 * eighths).div_ceil(8)).max(1) as i32;
            let x0 = ((crop.x * s).floor() as i32).clamp(0, sw - 1);
            let x0 = x0 / smcu * smcu;
            let y0 = ((crop.y * s).floor() as i32).clamp(0, sh - 1);
            let x1 = (((crop.x + crop.w) * s).ceil() as i32).clamp(x0 + 1, sw);
            let y1 = (((crop.y + crop.h) * s).ceil() as i32).clamp(y0 + 1, sh);
            (x0, y0, x1 - x0, y1 - y0)
        } else {
            (0, 0, sw, sh)
        };
        CropPlan {
            eighths,
            x: rx,
            y: ry,
            width: rw as u32,
            height: rh as u32,
            crop: Rect {
                x: crop.x * s - rx as f64,
                y: crop.y * s - ry as f64,
                w: crop.w * s,
                h: crop.h * s,
            },
            whole: rx == 0 && ry == 0 && rw == sw && rh == sh,
        }
    }

    /// Output bytes (packed RGB).
    pub fn bytes(&self) -> usize {
        self.width as usize * self.height as usize * 3
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// torchvision's RandomResizedCrop parameter draw (scale, ratio ranges; 10 tries, then centre crop).
pub fn random_resized_crop(
    w: u32,
    h: u32,
    scale: (f64, f64),
    ratio: (f64, f64),
    mut uniform: impl FnMut() -> f64,
) -> Rect {
    let (w, h) = (w as f64, h as f64);
    let area = w * h;
    let (lr0, lr1) = (ratio.0.ln(), ratio.1.ln());
    for _ in 0..10 {
        let target = area * (scale.0 + (scale.1 - scale.0) * uniform());
        let ar = (lr0 + (lr1 - lr0) * uniform()).exp();
        let cw = (target * ar).sqrt().round();
        let ch = (target / ar).sqrt().round();
        if cw > 0.0 && ch > 0.0 && cw <= w && ch <= h {
            let x = ((w - cw + 1.0) * uniform()).floor();
            let y = ((h - ch + 1.0) * uniform()).floor();
            return Rect { x, y, w: cw, h: ch };
        }
    }
    let r = w / h;
    let (cw, ch) = if r < ratio.0 {
        (w, (w / ratio.0).round())
    } else if r > ratio.1 {
        ((h * ratio.1).round(), h)
    } else {
        (w, h)
    };
    Rect {
        x: ((w - cw) / 2.0).floor(),
        y: ((h - ch) / 2.0).floor(),
        w: cw,
        h: ch,
    }
}

/// Whether `b` is a PNG file.
pub fn is_png(b: &[u8]) -> bool {
    b.starts_with(b"\x89PNG\r\n\x1a\n")
}

/// Size of a PNG (from its header).
pub fn png_size(data: &[u8]) -> Result<(u32, u32)> {
    let mut d = zune_png::PngDecoder::new(zune_core::bytestream::ZCursor::new(data));
    d.decode_headers()
        .map_err(|e| Error::Png(format!("{e:?}")))?;
    let (w, h) = d
        .dimensions()
        .ok_or_else(|| Error::Png("no dimensions".into()))?;
    Ok((w as u32, h as u32))
}

/// Decode a PNG to packed 8-bit RGB into `out` (width * height * 3 bytes; see [`png_size`]).
/// Exact (lossless) for 8-bit RGB; 16-bit samples keep their high byte, alpha is dropped, grey and
/// palette images are expanded. 8-bit RGB decodes straight into `out`.
pub fn png_decode_rgb(data: &[u8], out: &mut [u8], scratch: &mut Vec<u8>) -> Result<(u32, u32)> {
    use zune_core::colorspace::ColorSpace;
    use zune_core::options::DecoderOptions;
    let opts = DecoderOptions::default().png_set_strip_to_8bit(true);
    let mut d =
        zune_png::PngDecoder::new_with_options(zune_core::bytestream::ZCursor::new(data), opts);
    let err = |e: zune_png::error::PngDecodeErrors| Error::Png(format!("{e:?}"));
    d.decode_headers().map_err(err)?;
    let (w, h) = d
        .dimensions()
        .ok_or_else(|| Error::Png("no dimensions".into()))?;
    let n = w * h * 3;
    if out.len() < n {
        return Err(Error::Png(format!("output {} < {n} bytes", out.len())));
    }
    let cs = d
        .colorspace()
        .ok_or_else(|| Error::Png("no colorspace".into()))?;
    if cs == ColorSpace::RGB {
        let need = d
            .output_buffer_size()
            .ok_or_else(|| Error::Png("size".into()))?;
        if need == n {
            d.decode_into(&mut out[..n]).map_err(err)?;
            return Ok((w as u32, h as u32));
        }
    }
    let need = d
        .output_buffer_size()
        .ok_or_else(|| Error::Png("size".into()))?;
    scratch.resize(need, 0);
    d.decode_into(scratch).map_err(err)?;
    let c = cs.num_components();
    let px = w * h;
    if need != px * c {
        return Err(Error::Png(format!(
            "unexpected sample layout ({need} bytes, {c} components)"
        )));
    }
    for i in 0..px {
        let s = &scratch[i * c..(i + 1) * c];
        let o = &mut out[i * 3..i * 3 + 3];
        match cs {
            ColorSpace::Luma | ColorSpace::LumaA => o.copy_from_slice(&[s[0], s[0], s[0]]),
            ColorSpace::BGR | ColorSpace::BGRA => o.copy_from_slice(&[s[2], s[1], s[0]]),
            _ => o.copy_from_slice(&s[..3]),
        }
    }
    Ok((w as u32, h as u32))
}

/// forebay lossless frame (FBL): exact 8-bit RGB that decodes ~2x faster than PNG at the same size or
/// smaller. PNG has no zstd option (the spec allows only deflate; the PNG WG has discussed other
/// methods but not drafted one), so this is a minimal format of its own, close to catid's Zpng.
///
/// Filter 2 (default): R - G and B - G per pixel (mod 256, Zpng's colour transform), then each byte
/// minus the byte one row above (PNG's "up" filter over the whole image); filter 1: up only. Then one
/// zstd frame. Both steps are linear mod 256 on different axes, so they commute and the decoder undoes
/// them in one pass per row. zstd's entropy decode is the cost.
///
/// Measured on Sintel (1024x436, Ryzen 5 3600, zstd 19), size vs raw and decodes/s per thread:
/// final pass PNG 2.93x 243/s, up 3.18x 542/s, green+up 3.26x; clean pass PNG 2.20x, up 2.40x,
/// green+up 2.53x. 12 threads (up): 3,777/s vs PNG 1,995/s. Filters predicting from the left (sub,
/// gradient, MED/LOCO-I, Zpng's planar left delta) compress up to 9% better on some frames but their
/// undo is serial along the row and costs as much as the entropy decode; planar layouts compress worse.
///
/// Layout: b"FBL1", filter u8 (1 = up, 2 = green + up), channels u8 (3), 2 reserved bytes, width u32
/// LE, height u32 LE, then the zstd frame of width * height * 3 filtered bytes.
pub const FBL_MAGIC: &[u8; 4] = b"FBL1";
const FBL_HEADER: usize = 16;

/// Whether `b` is an FBL frame.
pub fn is_fbl(b: &[u8]) -> bool {
    b.len() >= FBL_HEADER && b.starts_with(FBL_MAGIC)
}

/// Size of an FBL frame (from its header).
pub fn fbl_size(b: &[u8]) -> Result<(u32, u32)> {
    if !is_fbl(b) {
        return Err(Error::Fbl("not an FBL frame".into()));
    }
    if !(1..=2).contains(&b[4]) || b[5] != 3 {
        return Err(Error::Fbl(format!(
            "unsupported filter {} / channels {}",
            b[4], b[5]
        )));
    }
    let w = u32::from_le_bytes(b[8..12].try_into().unwrap());
    let h = u32::from_le_bytes(b[12..16].try_into().unwrap());
    Ok((w, h))
}

/// Encode packed 8-bit RGB (`width * height * 3` bytes) as FBL at zstd `level` (19 recommended: the
/// encode is one-off and decode speed barely depends on the level).
pub fn fbl_encode_rgb(rgb: &[u8], width: u32, height: u32, level: i32) -> Result<Vec<u8>> {
    let s = width as usize * 3;
    if rgb.len() != s * height as usize {
        return Err(Error::Fbl(format!(
            "{} bytes for {width}x{height} RGB",
            rgb.len()
        )));
    }
    let mut f = rgb.to_vec();
    for p in f.as_chunks_mut::<3>().0 {
        p[0] = p[0].wrapping_sub(p[1]);
        p[2] = p[2].wrapping_sub(p[1]);
    }
    for y in (1..height as usize).rev() {
        let (prev, cur) = f.split_at_mut(y * s);
        for (c, p) in cur[..s].iter_mut().zip(&prev[(y - 1) * s..]) {
            *c = c.wrapping_sub(*p);
        }
    }
    // The rows above are still unfiltered when each row is processed (bottom-up), as required.
    let z = zstd::bulk::compress(&f, level).map_err(|e| Error::Fbl(e.to_string()))?;
    let mut out = Vec::with_capacity(FBL_HEADER + z.len());
    out.extend_from_slice(FBL_MAGIC);
    out.extend_from_slice(&[2, 3, 0, 0]);
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&z);
    Ok(out)
}

/// Decode an FBL frame to packed 8-bit RGB into `out` (at least width * height * 3 bytes; exact).
pub fn fbl_decode_rgb(b: &[u8], out: &mut [u8]) -> Result<(u32, u32)> {
    thread_local! {
        static DZ: std::cell::RefCell<Option<zstd::bulk::Decompressor<'static>>> =
            const { std::cell::RefCell::new(None) };
    }
    let (w, h) = fbl_size(b)?;
    let s = w as usize * 3;
    let n = s * h as usize;
    if out.len() < n {
        return Err(Error::Fbl(format!("output {} < {n} bytes", out.len())));
    }
    let out = &mut out[..n];
    let got = DZ.with(|d| {
        let mut d = d.borrow_mut();
        if d.is_none() {
            *d = Some(zstd::bulk::Decompressor::new().map_err(|e| Error::Fbl(e.to_string()))?);
        }
        d.as_mut()
            .unwrap()
            .decompress_to_buffer(&b[FBL_HEADER..], out)
            .map_err(|e| Error::Fbl(e.to_string()))
    })?;
    if got != n {
        return Err(Error::Fbl(format!("{got} bytes decoded, {n} expected")));
    }
    let green = b[4] == 2;
    for y in 0..h as usize {
        let (prev, cur) = out.split_at_mut(y * s);
        let cur = &mut cur[..s];
        // Colour transform first (on this row's residuals), then the row above (already RGB).
        if green {
            for p in cur.as_chunks_mut::<3>().0 {
                p[0] = p[0].wrapping_add(p[1]);
                p[2] = p[2].wrapping_add(p[1]);
            }
        }
        if y > 0 {
            for (c, p) in cur.iter_mut().zip(&prev[(y - 1) * s..]) {
                *c = c.wrapping_add(*p);
            }
        }
    }
    Ok((w, h))
}

/// Whether `b` is a lossless frame forebay decodes whole on the CPU (PNG or FBL).
pub fn is_lossless(b: &[u8]) -> bool {
    is_png(b) || is_fbl(b)
}

/// Size of a PNG or FBL frame.
pub fn lossless_size(b: &[u8]) -> Result<(u32, u32)> {
    if is_fbl(b) { fbl_size(b) } else { png_size(b) }
}

/// Decode a PNG or FBL frame to packed 8-bit RGB (see [`png_decode_rgb`], [`fbl_decode_rgb`]).
pub fn lossless_decode_rgb(b: &[u8], out: &mut [u8], scratch: &mut Vec<u8>) -> Result<(u32, u32)> {
    if is_fbl(b) {
        fbl_decode_rgb(b, out)
    } else {
        png_decode_rgb(b, out, scratch)
    }
}

#[cfg(test)]
mod fbl_tests {
    #[test]
    fn roundtrip_exact() {
        let (w, h) = (37u32, 23u32);
        let rgb: Vec<u8> = (0..w * h * 3)
            .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
            .collect();
        let e = super::fbl_encode_rgb(&rgb, w, h, 3).unwrap();
        assert!(super::is_fbl(&e) && super::is_lossless(&e) && !super::is_png(&e));
        assert_eq!(super::lossless_size(&e).unwrap(), (w, h));
        let mut out = vec![0; rgb.len()];
        assert_eq!(
            super::lossless_decode_rgb(&e, &mut out, &mut Vec::new()).unwrap(),
            (w, h)
        );
        assert_eq!(out, rgb);
        assert!(super::fbl_decode_rgb(&e[..e.len() - 4], &mut out).is_err());
        // Filter 1 (up only) frames still decode: build one by hand.
        let s = (w * 3) as usize;
        let mut f = rgb.clone();
        for y in (1..h as usize).rev() {
            for x in 0..s {
                f[y * s + x] = f[y * s + x].wrapping_sub(f[(y - 1) * s + x]);
            }
        }
        let mut e1 = e[..16].to_vec();
        e1[4] = 1;
        e1.extend_from_slice(&zstd::bulk::compress(&f, 1).unwrap());
        assert_eq!(super::fbl_decode_rgb(&e1, &mut out).unwrap(), (w, h));
        assert_eq!(out, rgb);
    }
}

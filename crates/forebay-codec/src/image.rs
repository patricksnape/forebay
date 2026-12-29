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
pub mod avif;
pub mod formats;
pub mod native;
pub mod resample;
pub mod transcode;
use std::ffi::CStr;

use turbojpeg_sys as tj;

use resample::Filter;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("avif: {0}")]
    Avif(String),
    #[error("libjpeg-turbo: {0}")]
    Tj(String),
    #[error("unsupported JPEG: {0}")]
    Unsupported(&'static str),
    /// Bytes of no format forebay reads: what they look like.
    #[error("{0}, not a JPEG, PNG, AVIF, WebP, TIFF, JPEG 2000 or FBZC image")]
    Unknown(&'static str),
    #[error("png: {0}")]
    Png(String),
    #[error("fbzc: {0}")]
    Fbzc(String),
    /// A format decoded by [`formats`]: its name, and the decoder's error.
    #[error("{0}: {1}")]
    Format(&'static str, String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Width, height and chroma subsampling of a JPEG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub width: u32,
    pub height: u32,
    subsamp: i32,
}

impl Header {
    /// A single-component (greyscale) JPEG.
    pub fn is_gray(&self) -> bool {
        self.subsamp == tj::TJSAMP_TJSAMP_GRAY
    }
}

/// A rectangle in source-image pixels (fractional: crops come from continuous distributions).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Decoded pixels (packed, `width * height * channels` bytes at the start of the buffer) and where the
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
///
/// A call that fails leaves the decoder ready for the next image: TurboJPEG's header read returns from a fatal
/// error without aborting the decompressor, which would then resume the failed stream's markers on every later
/// image (failing them all, or reporting the failed image's size for the next one), so a failed call replaces the
/// handle.
pub struct Decoder {
    /// Null only when re-creating it after a failure failed (every call then fails).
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

    /// `rc` of a TurboJPEG call: on failure its error, and a fresh handle for the next call.
    fn check(&mut self, rc: i32) -> Result<()> {
        if rc == 0 {
            return Ok(());
        }
        let e = self.err();
        // SAFETY: `h` came from tj3Init (or is null, which both calls accept) and is replaced here; no other
        // reference to it exists (`&mut self`).
        unsafe {
            tj::tj3Destroy(self.h);
            self.h = tj::tj3Init(tj::TJINIT_TJINIT_DECOMPRESS as i32);
        }
        Err(e)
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
        let p = CropPlan::full(self.header(jpeg)?);
        self.decode_crop(jpeg, &p, out)
    }

    /// The brightness alone of [`Decoder::decode_full`]'s image ([`CropPlan::grey`]).
    pub fn decode_full_grey(&mut self, jpeg: &[u8], out: &mut Vec<u8>) -> Result<Decoded> {
        let p = CropPlan::full(self.header(jpeg)?).grey();
        self.decode_crop(jpeg, &p, out)
    }

    /// Decodes per `plan` ([`CropPlan::for_output`]). Resizes `out` to fit.
    pub fn decode_crop(
        &mut self,
        jpeg: &[u8],
        plan: &CropPlan,
        out: &mut Vec<u8>,
    ) -> Result<Decoded> {
        out.resize(plan.bytes(), 0);
        self.decode_into(jpeg, plan, out)
    }

    /// Decodes per `plan` into `out` (at least `plan.bytes()` long; packed, pitch width * channels).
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
        // SAFETY: a plain getter on a valid handle.
        let space = unsafe { tj::tj3Get(self.h, tj::TJPARAM_TJPARAM_COLORSPACE as i32) };
        if space == tj::TJCS_TJCS_CMYK as i32 || space == tj::TJCS_TJCS_YCCK as i32 {
            self.decode_cmyk(jpeg, plan, out)?;
            return Ok(Decoded {
                width: plan.width,
                height: plan.height,
                crop: plan.crop,
                eighths: plan.eighths,
            });
        }
        let format = match plan.channels {
            1 => tj::TJPF_TJPF_GRAY,
            _ => tj::TJPF_TJPF_RGB,
        };
        // SAFETY: `out` holds >= width * height * channels bytes = pitch * destination height (packed `format`).
        let rc = unsafe {
            tj::tj3Decompress8(
                self.h,
                jpeg.as_ptr(),
                jpeg.len() as _,
                out.as_mut_ptr(),
                (plan.width * plan.channels) as i32,
                format,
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

    /// The pixels of a CMYK or YCCK JPEG as RGB, or their brightness, in `out`, at the scale and region set on the handle.
    ///
    /// Such files hold inverted ink (255 is none), as Adobe's programs write them, so a channel is its ink times
    /// the black: what Pillow's conversion to RGB gives.
    fn decode_cmyk(&mut self, jpeg: &[u8], plan: &CropPlan, out: &mut [u8]) -> Result<()> {
        let mut ink = vec![0u8; plan.width as usize * plan.height as usize * 4];
        // SAFETY: `ink` holds width * height * 4 bytes = pitch * destination height (packed CMYK).
        let rc = unsafe {
            tj::tj3Decompress8(
                self.h,
                jpeg.as_ptr(),
                jpeg.len() as _,
                ink.as_mut_ptr(),
                (plan.width * 4) as i32,
                tj::TJPF_TJPF_CMYK,
            )
        };
        self.check(rc)?;
        let rgb = ink.as_chunks::<4>().0.iter().map(|&[c, m, y, k]| {
            [c, m, y].map(|v| ((u32::from(v) * u32::from(k) + 127) / 255) as u8)
        });
        if plan.channels == 1 {
            for (to, p) in out.iter_mut().zip(rgb) {
                *to = grey8(p);
            }
        } else {
            for (to, p) in out.as_chunks_mut::<3>().0.iter_mut().zip(rgb) {
                *to = p;
            }
        }
        Ok(())
    }
}

/// The brightness of an 8-bit RGB pixel, 0.299 R + 0.587 G + 0.114 B rounded, as Pillow's conversion to `L`.
pub(crate) fn grey8(rgb: [u8; 3]) -> u8 {
    let [r, g, b] = rgb.map(u32::from);
    ((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16) as u8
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
    /// Channels per decoded pixel: 3 (RGB), or 1 ([`CropPlan::grey`]).
    channels: u32,
    whole: bool,
}

/// One output of a decode shared by several ([`CropPlan::for_outputs`]).
#[derive(Debug, Clone, Copy)]
pub struct Cut {
    /// Its box in image pixels.
    pub crop: Rect,
    /// Its size (width, height).
    pub out: (u32, u32),
    /// Whether it may be cut from a decode below full resolution.
    pub scale: bool,
    pub filter: Filter,
}

impl CropPlan {
    /// The whole image at full resolution.
    fn full(hd: Header) -> Self {
        let whole = Rect {
            x: 0.0,
            y: 0.0,
            w: hd.width as f64,
            h: hd.height as f64,
        };
        Self::new(hd, whole, 8, None)
    }

    /// This plan for one channel of brightness: the luma as stored, without decoding the colours of a YCbCr image,
    /// or the weighted sum of one stored in RGB or CMYK.
    pub fn grey(self) -> Self {
        CropPlan {
            channels: 1,
            ..self
        }
    }

    /// The smallest power-of-two DCT scale n/8 at which `crop` still covers `min` (w, h)
    /// (`scale = false` keeps full resolution), cropped to the crop and the pixels past its edges that `filter` weighs
    /// (in whole iMCU columns). `size` (w, h) is the box resized to `min`: the crop's, or a larger one's that leaves
    /// the image and of which the crop is the part inside.
    pub fn for_output(
        hd: Header,
        crop: Rect,
        size: (f64, f64),
        (min_w, min_h): (u32, u32),
        scale: bool,
        filter: Filter,
    ) -> Self {
        let eighths = if scale {
            Self::covering(crop, (min_w, min_h))
        } else {
            8
        };
        let margin = Self::margin(size, (min_w, min_h), eighths, filter);
        Self::new(hd, crop, eighths, Some(margin))
    }

    /// One decode that every one of `cuts` is resized from: the region that holds them all, at the smallest scale at
    /// which each still covers its output.
    pub fn for_outputs(hd: Header, cuts: &[Cut]) -> Self {
        let scale = |c: &Cut| {
            if c.scale {
                Self::covering(c.crop, c.out)
            } else {
                8
            }
        };
        let eighths = cuts.iter().map(scale).max().unwrap_or(8);
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, 0.0f64, 0.0f64);
        let mut margin = (0.0f64, 0.0f64);
        for c in cuts {
            (x0, y0) = (x0.min(c.crop.x), y0.min(c.crop.y));
            (x1, y1) = (x1.max(c.crop.x + c.crop.w), y1.max(c.crop.y + c.crop.h));
            let m = Self::margin((c.crop.w, c.crop.h), c.out, eighths, c.filter);
            margin = (margin.0.max(m.0), margin.1.max(m.1));
        }
        let all = Rect {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
        };
        Self::new(hd, all, eighths, Some(margin))
    }

    /// The smallest power-of-two scale, in eighths, at which `crop` still covers `min` (w, h).
    fn covering(crop: Rect, (min_w, min_h): (u32, u32)) -> u32 {
        // libjpeg-turbo's fast scaled IDCTs are the power-of-two ones.
        let mut eighths = 8;
        while eighths > 1
            && crop.w * (eighths / 2) as f64 / 8.0 >= min_w as f64
            && crop.h * (eighths / 2) as f64 / 8.0 >= min_h as f64
        {
            eighths /= 2;
        }
        eighths
    }

    /// The decoded pixels that `filter` weighs past the edges of a box of `size` resized to `out`.
    fn margin(size: (f64, f64), out: (u32, u32), eighths: u32, filter: Filter) -> (f64, f64) {
        let reach =
            |size: f64, out: u32| filter.reach(size * eighths as f64 / 8.0 / out.max(1) as f64);
        (reach(size.0, out.0), reach(size.1, out.1))
    }

    /// `margin`: decode only `crop` and this many decoded pixels (x, y) around it.
    fn new(hd: Header, crop: Rect, eighths: u32, margin: Option<(f64, f64)>) -> Self {
        let s = eighths as f64 / 8.0;
        // Scaled image size: TJSCALED(dim) = ceil(dim * num / denom).
        let sw = (hd.width as u64 * eighths as u64).div_ceil(8) as i32;
        let sh = (hd.height as u64 * eighths as u64).div_ceil(8) as i32;
        let (rx, ry, rw, rh) = if let (Some((mx, my)), 0..) = (margin, hd.subsamp) {
            // iMCU width per TJSAMP (turbojpeg.h `tjMCUWidth`, a header-only table): 444, 422, 420,
            // GRAY, 440, 411, 441.
            const MCU_W: [i32; 7] = [8, 16, 16, 8, 8, 32, 8];
            let mcu = MCU_W.get(hd.subsamp as usize).copied().unwrap_or(8);
            let smcu = ((mcu as u32 * eighths).div_ceil(8)).max(1) as i32;
            // (libjpeg-turbo interpolates the chroma of a region's first and last column as if the image ended there)
            let mx = mx + f64::from(mcu > 8);
            let x0 = ((crop.x * s - mx).floor() as i32).clamp(0, sw - 1);
            let x0 = x0 / smcu * smcu;
            let y0 = ((crop.y * s - my).floor() as i32).clamp(0, sh - 1);
            let x1 = (((crop.x + crop.w) * s + mx).ceil() as i32).clamp(x0 + 1, sw);
            let y1 = (((crop.y + crop.h) * s + my).ceil() as i32).clamp(y0 + 1, sh);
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
            channels: 3,
            whole: rx == 0 && ry == 0 && rw == sw && rh == sh,
        }
    }

    /// Output bytes.
    pub fn bytes(&self) -> usize {
        self.width as usize * self.height as usize * self.channels as usize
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

unsafe extern "C" {
    fn forebay_wuffs_png_rgb(
        data: *const u8,
        len: usize,
        out: *mut u8,
        cap: usize,
        w: *mut u32,
        h: *mut u32,
    ) -> i32;
}

/// Whether Wuffs decodes this PNG to the same bytes as [`png_decode_rgb`]'s rules: 8-bit grey or RGB
/// without transparency. (Alpha, 16-bit and palette images keep zune-png, whose conversions -- alpha
/// dropped, high byte kept -- are forebay's documented behaviour.)
fn wuffs_handles(png: &[u8]) -> bool {
    if png.len() < 33 || &png[12..16] != b"IHDR" {
        return false;
    }
    let (depth, colour) = (png[24], png[25]);
    if depth != 8 || !(colour == 0 || colour == 2) {
        return false;
    }
    // A tRNS chunk before the image data would make Wuffs composite; leave those to zune-png.
    let mut p = 8;
    while p + 8 <= png.len() {
        let n = u32::from_be_bytes(png[p..p + 4].try_into().unwrap()) as usize;
        match &png[p + 4..p + 8] {
            b"tRNS" => return false,
            b"IDAT" => return true,
            _ => p += 12 + n,
        }
    }
    false
}

/// Decode an 8-bit RGB or grey PNG with Wuffs (~15% faster than zune-png, same bytes); None if this
/// PNG is not one Wuffs takes ([`wuffs_handles`]) or it failed to decode.
pub fn png_decode_rgb_wuffs(data: &[u8], out: &mut [u8]) -> Option<(u32, u32)> {
    if !wuffs_handles(data) {
        return None;
    }
    let (mut w, mut h) = (0u32, 0u32);
    // SAFETY: the shim reads `data` and writes at most `out.len()` bytes of `out`.
    let rc = unsafe {
        forebay_wuffs_png_rgb(
            data.as_ptr(),
            data.len(),
            out.as_mut_ptr(),
            out.len(),
            &mut w,
            &mut h,
        )
    };
    (rc == 0).then_some((w, h))
}

/// Decode a PNG to packed 8-bit RGB into `out` (width * height * 3 bytes; see [`png_size`]).
/// 8-bit RGB and grey PNGs without transparency decode with Wuffs, everything else with zune-png
/// (identical bytes where both apply: tests/png_wuffs.rs).
/// Exact (lossless) for 8-bit RGB; 16-bit samples keep their high byte, alpha is dropped, grey and
/// palette images are expanded. 8-bit RGB decodes straight into `out`.
pub fn png_decode_rgb(data: &[u8], out: &mut [u8], scratch: &mut Vec<u8>) -> Result<(u32, u32)> {
    if let Some(wh) = png_decode_rgb_wuffs(data, out) {
        return Ok(wh);
    }
    png_decode_rgb_zune(data, out, scratch)
}

/// [`png_decode_rgb`] with zune-png only (every colour type and depth).
pub fn png_decode_rgb_zune(
    data: &[u8],
    out: &mut [u8],
    scratch: &mut Vec<u8>,
) -> Result<(u32, u32)> {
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

/// Container format of an image blob. `Auto` sniffs JPEG or PNG per image; FBZC blobs (forebay's
/// chunked codec, filter Rgb8) are stated explicitly by the dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
    #[default]
    Auto,
    /// FBZC with the Rgb8 filter (the crate root): exact; decodes on the GPU with nvCOMP, or here.
    Fbzc,
}

/// (width, height) of an FBZC RGB image (from its header).
pub fn fbzc_size(b: &[u8]) -> Result<(u32, u32)> {
    match crate::parse(b)
        .map_err(|e| Error::Fbzc(e.to_string()))?
        .filter
    {
        crate::Filter::Rgb8 { width, height } => Ok((width, height)),
        f => Err(Error::Fbzc(format!("not an RGB image blob (filter {f:?})"))),
    }
}

/// Encode packed 8-bit RGB as FBZC (Rgb8 filter, 32 KiB chunks) at zstd `level`.
pub fn fbzc_encode_rgb(rgb: &[u8], width: u32, height: u32, level: i32) -> Result<Vec<u8>> {
    crate::encode(
        rgb,
        crate::Filter::Rgb8 { width, height },
        crate::DEFAULT_CHUNK,
        level,
    )
    .map_err(|e| Error::Fbzc(e.to_string()))
}

/// Decode an FBZC RGB image on the CPU into `out` (at least width * height * 3 bytes; exact).
pub fn fbzc_decode_rgb(b: &[u8], out: &mut [u8], scratch: &mut Vec<u8>) -> Result<(u32, u32)> {
    let (w, h) = fbzc_size(b)?;
    let n = (w * h * 3) as usize;
    if out.len() < n {
        return Err(Error::Fbzc(format!("output {} < {n} bytes", out.len())));
    }
    crate::decode_into(b, &mut out[..n], scratch).map_err(|e| Error::Fbzc(e.to_string()))?;
    Ok((w, h))
}

/// Whether `b` is an image forebay decodes whole (PNG, AVIF, WebP, TIFF, JPEG 2000, or FBZC).
pub fn is_lossless(b: &[u8], format: Format) -> bool {
    format == Format::Fbzc
        || crate::is_fbzc(b)
        || is_png(b)
        || avif::is_avif(b)
        || formats::webp::is_webp(b)
        || formats::tiff::is_tiff(b)
        || formats::jp2::is_jp2(b)
}

/// The error for `b`, whose first bytes are of no format forebay reads.
fn unknown(b: &[u8]) -> Error {
    let names: [(&[u8], &str); 4] = [
        (b"BM", "a BMP image"),
        (b"GIF8", "a GIF image"),
        (b"8BPS", "a PSD image"),
        (b"\0\0\x01\0", "an ICO image"),
    ];
    let known = names.iter().find(|(magic, _)| b.starts_with(magic));
    Error::Unknown(match known {
        Some((_, name)) => name,
        None if b.is_empty() => "no bytes",
        None => "unknown bytes",
    })
}

/// (width, height) of a baseline / progressive JPEG from its SOF marker (no decoder needed).
pub fn jpeg_size(b: &[u8]) -> Result<(u32, u32)> {
    if b.len() < 4 || b[0] != 0xFF || b[1] != 0xD8 {
        return Err(unknown(b));
    }
    let mut i = 2;
    while i + 4 <= b.len() {
        if b[i] != 0xFF {
            i += 1;
            continue;
        }
        let m = b[i + 1];
        if m == 0xFF || m == 0x01 || (0xD0..=0xD7).contains(&m) {
            i += if m == 0xFF { 1 } else { 2 };
            continue;
        }
        let len = u16::from_be_bytes([b[i + 2], b[i + 3]]) as usize;
        // SOF0..SOF15 except DHT (C4), JPG (C8), DAC (CC).
        if (0xC0..=0xCF).contains(&m) && !matches!(m, 0xC4 | 0xC8 | 0xCC) {
            if i + 9 > b.len() {
                break;
            }
            let h = u16::from_be_bytes([b[i + 5], b[i + 6]]) as u32;
            let w = u16::from_be_bytes([b[i + 7], b[i + 8]]) as u32;
            if w == 0 || h == 0 {
                return Err(Error::Unsupported("bad dimensions"));
            }
            return Ok((w, h));
        }
        if m == 0xDA {
            break;
        }
        i += 2 + len;
    }
    Err(Error::Unsupported("JPEG without a frame header"))
}

/// (width, height) of any image the lanes decode (JPEG, PNG, AVIF, WebP, TIFF, JPEG 2000, or FBZC).
pub fn image_size(b: &[u8], format: Format) -> Result<(u32, u32)> {
    if is_lossless(b, format) {
        lossless_size(b, format)
    } else {
        jpeg_size(b)
    }
}

/// Size of a whole-decoded image (PNG, AVIF, WebP, TIFF, JPEG 2000, or FBZC).
pub fn lossless_size(b: &[u8], format: Format) -> Result<(u32, u32)> {
    match format {
        Format::Fbzc => fbzc_size(b),
        Format::Auto if crate::is_fbzc(b) => fbzc_size(b),
        Format::Auto if avif::is_avif(b) => avif::size(b),
        Format::Auto if formats::webp::is_webp(b) => formats::webp::size(b),
        Format::Auto if formats::tiff::is_tiff(b) => formats::tiff::size(b),
        Format::Auto if formats::jp2::is_jp2(b) => formats::jp2::size(b),
        Format::Auto => png_size(b),
    }
}

/// Decode a whole-decoded image other than AVIF (which the engine decodes with dav1d) to packed 8-bit RGB on the
/// CPU.
pub fn lossless_decode_rgb(
    b: &[u8],
    format: Format,
    out: &mut [u8],
    scratch: &mut Vec<u8>,
) -> Result<(u32, u32)> {
    match format {
        Format::Fbzc => fbzc_decode_rgb(b, out, scratch),
        Format::Auto if crate::is_fbzc(b) => fbzc_decode_rgb(b, out, scratch),
        Format::Auto if formats::webp::is_webp(b) => formats::webp::decode_rgb(b, out, scratch),
        Format::Auto if formats::tiff::is_tiff(b) => formats::tiff::decode_rgb(b, out),
        Format::Auto if formats::jp2::is_jp2(b) => formats::jp2::decode_rgb(b, out),
        Format::Auto => png_decode_rgb(b, out, scratch),
    }
}

#[cfg(test)]
mod fbzc_tests {
    use super::*;

    #[test]
    fn fbzc_image_roundtrip_exact() {
        let (w, h) = (37u32, 23u32);
        let rgb: Vec<u8> = (0..w * h * 3)
            .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
            .collect();
        let e = fbzc_encode_rgb(&rgb, w, h, 3).unwrap();
        assert_eq!(lossless_size(&e, Format::Fbzc).unwrap(), (w, h));
        let mut out = vec![0; rgb.len()];
        assert_eq!(
            lossless_decode_rgb(&e, Format::Fbzc, &mut out, &mut Vec::new()).unwrap(),
            (w, h)
        );
        assert_eq!(out, rgb);
        assert!(fbzc_decode_rgb(&e[..e.len() / 2], &mut out, &mut Vec::new()).is_err());
    }

    #[test]
    fn fbzc_auto_detect_roundtrip_exact() {
        let (w, h) = (37u32, 23u32);
        let rgb: Vec<u8> = (0..w * h * 3)
            .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
            .collect();
        let e = fbzc_encode_rgb(&rgb, w, h, 3).unwrap();
        assert!(is_lossless(&e, Format::Auto));
        assert_eq!(image_size(&e, Format::Auto).unwrap(), (w, h));
        assert_eq!(lossless_size(&e, Format::Auto).unwrap(), (w, h));
        let mut out = vec![0; rgb.len()];
        assert_eq!(
            lossless_decode_rgb(&e, Format::Auto, &mut out, &mut Vec::new()).unwrap(),
            (w, h)
        );
        assert_eq!(out, rgb);
    }
}

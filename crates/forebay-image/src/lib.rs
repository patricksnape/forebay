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
    #[error("zing: {0}")]
    Zing(String),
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

/// Container format of an image blob. `Auto` sniffs JPEG or PNG per image; Zing payloads carry no
/// magic number, so a Zing dataset says so explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
    #[default]
    Auto,
    /// A `.zing` file (Zing's CLI wrapper: an 8-byte layout header, then the Zing payload).
    Zing,
}

/// Layout of a `.zing` file: (width, height, channels, bytes per channel), from its 8-byte header
/// (docs/format.md in Zing: width | (channels - 1) << 30, height | (bytes - 1) << 30, little-endian).
pub fn zing_layout(b: &[u8]) -> Result<zing::Layout> {
    if b.len() < 9 {
        return Err(Error::Zing(
            "shorter than a .zing header and payload".into(),
        ));
    }
    let w0 = u32::from_le_bytes(b[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let l = zing::Layout {
        width: w0 & 0x3fff_ffff,
        height: w1 & 0x3fff_ffff,
        channels: (w0 >> 30) + 1,
        bytes_per_channel: (w1 >> 30) + 1,
    };
    if l.width == 0 || l.height == 0 || l.bytes_per_channel > 2 {
        return Err(Error::Zing(format!("bad .zing header {l:?}")));
    }
    Ok(l)
}

/// Encode packed 8-bit RGB as a `.zing` file at zstd `level` (Zing's default 1 encodes at ~265 MB/s
/// per thread; 19 is ~10% smaller on MPI-Sintel for ~1% slower decode and ~70x slower encode).
pub fn zing_encode_rgb(rgb: &[u8], width: u32, height: u32, level: i32) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || width >= 1 << 30 || height >= 1 << 30 {
        return Err(Error::Zing(format!("{width}x{height} out of range")));
    }
    let layout = zing::Layout {
        width,
        height,
        channels: 3,
        bytes_per_channel: 1,
    };
    let payload = with_zing(|z| {
        z.set_compression_level(level)?;
        z.compress(rgb, layout)
    })?;
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&(width | (2 << 30)).to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Decode a `.zing` file to packed 8-bit RGB into `out` (at least width * height * 3 bytes; exact).
/// 8-bit grey (1 channel) is expanded to RGB; other layouts are refused.
pub fn zing_decode_rgb(b: &[u8], out: &mut [u8], scratch: &mut Vec<u8>) -> Result<(u32, u32)> {
    let l = zing_layout(b)?;
    let n = (l.width * l.height * 3) as usize;
    if out.len() < n {
        return Err(Error::Zing(format!("output {} < {n} bytes", out.len())));
    }
    match (l.channels, l.bytes_per_channel) {
        (3, 1) => with_zing(|z| z.decompress_into(&b[8..], l, &mut out[..n], l.row_bytes()))?,
        (1, 1) => {
            scratch.resize(l.image_bytes(), 0);
            with_zing(|z| z.decompress_into(&b[8..], l, scratch, l.row_bytes()))?;
            for (o, &g) in out[..n]
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(scratch.iter())
            {
                *o = [g, g, g];
            }
        }
        _ => {
            return Err(Error::Zing(format!(
                "{} channels x {} bytes: forebay reads 8-bit RGB or grey",
                l.channels, l.bytes_per_channel
            )));
        }
    }
    Ok((l.width, l.height))
}

fn with_zing<T>(f: impl FnOnce(&mut zing::Zing) -> zing::Result<T>) -> Result<T> {
    thread_local! {
        static Z: std::cell::RefCell<Option<zing::Zing>> = const { std::cell::RefCell::new(None) };
    }
    Z.with(|z| {
        let mut z = z.borrow_mut();
        if z.is_none() {
            // Serial: forebay runs one decode thread per core already, and Zing's default budget
            // (up to 4 threads per call, encode and decode) would oversubscribe them.
            let mut c = zing::Zing::new().map_err(|e| Error::Zing(e.to_string()))?;
            c.set_thread_count(1)
                .map_err(|e| Error::Zing(e.to_string()))?;
            *z = Some(c);
        }
        f(z.as_mut().unwrap()).map_err(|e| Error::Zing(e.to_string()))
    })
}

/// Whether `b` is a lossless image forebay decodes whole on the CPU (PNG, or any blob under Zing).
pub fn is_lossless(b: &[u8], format: Format) -> bool {
    format == Format::Zing || is_png(b)
}

/// Size of a lossless image (PNG, or `.zing` under [`Format::Zing`]).
pub fn lossless_size(b: &[u8], format: Format) -> Result<(u32, u32)> {
    match format {
        Format::Zing => zing_layout(b).map(|l| (l.width, l.height)),
        Format::Auto => png_size(b),
    }
}

/// Decode a lossless image to packed 8-bit RGB (see [`png_decode_rgb`], [`zing_decode_rgb`]).
pub fn lossless_decode_rgb(
    b: &[u8],
    format: Format,
    out: &mut [u8],
    scratch: &mut Vec<u8>,
) -> Result<(u32, u32)> {
    match format {
        Format::Zing => zing_decode_rgb(b, out, scratch),
        Format::Auto => png_decode_rgb(b, out, scratch),
    }
}

#[cfg(test)]
mod zing_tests {
    use super::*;

    #[test]
    fn zing_file_roundtrip_exact() {
        let (w, h) = (37u32, 23u32);
        let rgb: Vec<u8> = (0..w * h * 3)
            .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
            .collect();
        for level in [1, 19] {
            let e = zing_encode_rgb(&rgb, w, h, level).unwrap();
            let l = zing_layout(&e).unwrap();
            assert_eq!(
                (l.width, l.height, l.channels, l.bytes_per_channel),
                (w, h, 3, 1)
            );
            let mut out = vec![0; rgb.len()];
            let got = lossless_decode_rgb(&e, Format::Zing, &mut out, &mut Vec::new()).unwrap();
            assert_eq!(got, (w, h));
            assert_eq!(out, rgb);
            assert!(zing_decode_rgb(&e[..e.len() / 2], &mut out, &mut Vec::new()).is_err());
        }
    }

    #[test]
    fn zing_grey_expands_and_header_matches_the_cli() {
        // Header per Zing's docs/format.md, built by hand: 5x2, 1 channel, 1 byte.
        let grey: Vec<u8> = (0..10).collect();
        let l = zing::Layout {
            width: 5,
            height: 2,
            channels: 1,
            bytes_per_channel: 1,
        };
        let payload = zing::Zing::new().unwrap().compress(&grey, l).unwrap();
        let mut f = 5u32.to_le_bytes().to_vec();
        f.extend_from_slice(&2u32.to_le_bytes());
        f.extend_from_slice(&payload);
        let mut out = vec![0; 30];
        assert_eq!(
            zing_decode_rgb(&f, &mut out, &mut Vec::new()).unwrap(),
            (5, 2)
        );
        assert_eq!(&out[..6], &[0, 0, 0, 1, 1, 1]);
        // Our encoder writes the same header layout (3 channels -> (3 - 1) << 30).
        let e = zing_encode_rgb(&[9; 30], 5, 2, 1).unwrap();
        assert_eq!(&e[..8], &[5, 0, 0, 0x80, 2, 0, 0, 0]);
    }
}

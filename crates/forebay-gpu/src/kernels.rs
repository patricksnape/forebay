//! Descriptors that the Triton kernels read ([`crate::triton`] loads and launches them).

/// An image and its crop for forebay.kernels.image (read as int64 / int32 / float32 views).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CropDesc {
    /// Byte offset of the packed RGB image in the staging buffer.
    pub offset: u64,
    pub width: i32,
    pub height: i32,
    /// Crop inside the image, in pixels.
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    /// Bit 0: mirror horizontally; bit 1: samples outside the image are black (letterbox).
    pub flip: i32,
}

// SAFETY: plain-old-data with the kernel's layout (repr(C)); any bit pattern is a valid value.
unsafe impl cudarc::driver::DeviceRepr for CropDesc {}
// SAFETY: all fields are integers / floats, for which all-zero bits are valid.
unsafe impl cudarc::driver::ValidAsZeroBits for CropDesc {}

/// One image for forebay.kernels.blob.blob_unfilter_rgb8 (int64 / int32 views).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Rgb8Image {
    pub offset: u64,
    pub width: i32,
    pub height: i32,
}
// SAFETY: plain-old-data with the kernel's layout (repr(C)).
unsafe impl cudarc::driver::DeviceRepr for Rgb8Image {}
// SAFETY: integers only: all-zero bits are valid.
unsafe impl cudarc::driver::ValidAsZeroBits for Rgb8Image {}

/// A patch slot for forebay.kernels.patch.patch_gather (read by forebay.kernels.patch.patch_gather as int64 / int32 views).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PatchSlotDesc {
    pub start: [i64; 3],
    pub dims: [i32; 3],
    pub chunk: [i32; 3],
    pub c0: [i32; 3],
    pub tn: [i32; 3],
    pub table: i32,
    pub valid: i32,
}

/// A decompressed chunk for forebay.kernels.patch.patch_gather (int64 / int32 views).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PatchChunkDesc {
    pub img: u64,
    pub lab: u64,
    pub img_elem: i32,
    pub lab_elem: i32,
    pub cs: [i32; 3],
    pub ok: i32,
}

// SAFETY: plain-old-data with the kernel's SlotDesc layout (repr(C)); any bit pattern is valid.
unsafe impl cudarc::driver::DeviceRepr for PatchSlotDesc {}
// SAFETY: integers only: all-zero bits are a valid value.
unsafe impl cudarc::driver::ValidAsZeroBits for PatchSlotDesc {}
// SAFETY: plain-old-data with the kernel's ChunkDesc layout (repr(C)); any bit pattern is valid.
unsafe impl cudarc::driver::DeviceRepr for PatchChunkDesc {}
// SAFETY: integers only: all-zero bits are a valid value.
unsafe impl cudarc::driver::ValidAsZeroBits for PatchChunkDesc {}

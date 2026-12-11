//! NVDEC decode fed with our own packets, GPU colour conversion and resize, DLPack export.
//!
//! `libnvcuvid` is loaded at runtime from the NVIDIA driver; the interface headers are vendored from
//! FFmpeg's nv-codec-headers (MIT).
pub mod clip;
pub mod color;
pub mod decoder;
pub mod dlpack;
pub mod dylib;
pub mod kernels;
pub mod nvcomp;
pub mod nvcuvid;
pub mod nvjpeg;
pub mod nvjpeg2k;
pub mod nvtiff;
pub mod nvtx;
pub mod pinned;
#[allow(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]
pub mod sys;
pub mod triton;

pub use color::{ColorParams, Matrix};
pub use decoder::{
    Codec, DecodeError, Decoder, DecoderConfig, DecoderStats, Frame, FrameFormat, Output,
};

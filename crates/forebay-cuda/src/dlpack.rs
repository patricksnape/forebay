//! Zero-copy DLPack export of decoded frames (works with torch, JAX, CuPy, ...).
//!
//! Ownership of the frame's device buffer moves into the `DLManagedTensor`; the consumer calls the
//! deleter when its tensor dies, which frees the buffer.
use crate::{Frame, FrameFormat};
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

pub const KDL_CUDA: i32 = 2;
const KDL_UINT: u8 = 1;

/// Owned state behind `manager_ctx`.
struct Owner {
    _frame: Frame,
    shape: [i64; 3],
}

/// Shape of a frame as an array (H, W, 3), (3, H, W) or (H * 3 / 2, W) for NV12.
pub fn frame_shape(f: &Frame) -> Vec<i64> {
    let (w, h) = (f.width as i64, f.height as i64);
    match f.format {
        FrameFormat::RgbInterleaved => vec![h, w, 3],
        FrameFormat::RgbPlanar => vec![3, h, w],
        FrameFormat::Nv12 => vec![h * 3 / 2, w],
        FrameFormat::Nv12Even | FrameFormat::Yuv444 => vec![f.data.len() as i64],
    }
}

/// Move `frame` into a heap-allocated `DLManagedTensor` (uint8, compact row-major).
pub fn into_dlpack(frame: Frame, device_id: i32, data_ptr: u64) -> *mut DLManagedTensor {
    let s = frame_shape(&frame);
    let mut owner = Box::new(Owner {
        _frame: frame,
        shape: [0; 3],
    });
    owner.shape[..s.len()].copy_from_slice(&s);
    let shape = owner.shape.as_mut_ptr();
    let mt = Box::new(DLManagedTensor {
        dl_tensor: DLTensor {
            data: data_ptr as *mut c_void,
            device: DLDevice {
                device_type: KDL_CUDA,
                device_id,
            },
            ndim: s.len() as i32,
            dtype: DLDataType {
                code: KDL_UINT,
                bits: 8,
                lanes: 1,
            },
            shape,
            strides: std::ptr::null_mut(),
            byte_offset: 0,
        },
        manager_ctx: Box::into_raw(owner).cast(),
        deleter: Some(delete),
    });
    Box::into_raw(mt)
}

unsafe extern "C" fn delete(mt: *mut DLManagedTensor) {
    if mt.is_null() {
        return;
    }
    // SAFETY: `mt` and its `manager_ctx` were created by `into_dlpack` via Box::into_raw and the
    // DLPack protocol guarantees the deleter is called exactly once.
    unsafe {
        let mt = Box::from_raw(mt);
        drop(Box::from_raw(mt.manager_ctx.cast::<Owner>()));
    }
}

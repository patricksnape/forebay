//! Video decoded pool: the shown frames of a clip, decoded once at full resolution (raw: NV12 at
//! an even pitch, or 4:4:4 planes), serve every later use of the same clip (same video, same
//! frames) with that use's own crop / flip; the hit skips its reads and its decode.
//!
//! Pixels never depend on the pool: a filling use converts from the raw frames with the kernel and
//! colour parameters the unpooled path would have used (they read the same samples, compact rather
//! than at the surface pitch), and NVDEC and the CPU decoder produce the same raw layout, so a
//! clip filled by either serves hits identically. Placement (crate::decoded_pool::HostPlacement,
//! FIFO by bytes) runs in the IO task in position order and in the planner, so hits are a pure
//! function of the plan.
//!
//! Lifetimes: a clip's frames are device allocations on their decoder's stream; hits convert on
//! the lane stream after the clip's `ready` event and record `last_read`; when the clip is dropped
//! (evicted and no batch holds it) its frames' stream first waits on `last_read`, so the
//! stream-ordered free comes after every read.
use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
    PushKernelArg,
};
use forebay_cuda::{ColorParams, FrameFormat};

/// A raw decoded frame (FrameFormat::Nv12Even or Yuv444) and the conversion it needs.
pub(crate) struct PooledFrame {
    pub data: CudaSlice<u8>,
    pub width: u32,
    pub height: u32,
    pub format: FrameFormat,
    pub color: ColorParams,
}

/// A pooled clip: one raw frame per shown position (shared when a pts repeats).
pub(crate) struct PooledClip {
    pub frames: Vec<Arc<PooledFrame>>,
    /// Recorded on the filling stream after every frame was written.
    pub ready: CudaEvent,
    last_read: Mutex<Option<CudaEvent>>,
}

impl PooledClip {
    pub fn new(frames: Vec<Arc<PooledFrame>>, ready: CudaEvent) -> Self {
        PooledClip {
            frames,
            ready,
            last_read: Mutex::new(None),
        }
    }
}

impl Drop for PooledClip {
    fn drop(&mut self) {
        if let Some(ev) = self.last_read.lock().unwrap().take() {
            for f in &self.frames {
                let _ = f.data.stream().wait(&ev);
            }
        }
    }
}

/// Pool bytes of a clip of `frames` frames of a w x h 4:2:0 video (4:4:4 clips take 2x).
pub(crate) fn clip_bytes(frames: usize, w: u32, h: u32) -> u64 {
    let (pw, he) = (w.next_multiple_of(2) as u64, h.next_multiple_of(2) as u64);
    frames as u64 * (pw * he + pw * he / 2)
}

/// The NV12 / 4:4:4 -> RGB kernels (the decoders' own).
pub(crate) struct Kernels {
    nv12: CudaFunction,
    nv12_crop: CudaFunction,
    yuv444_crop: CudaFunction,
}

impl Kernels {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, String> {
        let e = |e: cudarc::driver::DriverError| e.to_string();
        Ok(Kernels {
            nv12: forebay_cuda::kernels::nv12_to_rgb(ctx).map_err(e)?,
            nv12_crop: forebay_cuda::kernels::nv12_to_rgb_crop(ctx).map_err(e)?,
            yuv444_crop: forebay_cuda::kernels::yuv444_to_rgb_crop(ctx).map_err(e)?,
        })
    }

    /// Convert `f` into planar RGB (oh x ow) at device address `dst` on `stream`, with the crop
    /// rectangle `crop` (None: the whole frame), choosing the kernel the decoders choose.
    pub fn convert(
        &self,
        stream: &Arc<CudaStream>,
        f: &PooledFrame,
        crop: Option<[f32; 4]>,
        dst: u64,
        (oh, ow): (u32, u32),
    ) -> Result<(), String> {
        let (src, _g) = f.data.device_ptr(stream);
        let (pitch, co) = f.format.raw_layout(f.width, f.height);
        let (pitch, sw, sh, dw, dh, planar) = (
            pitch as i32,
            f.width as i32,
            f.height as i32,
            ow as i32,
            oh as i32,
            1i32,
        );
        let cfg = LaunchConfig {
            grid_dim: (ow.div_ceil(32), oh.div_ceil(8), 1),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        match f.format {
            FrameFormat::Yuv444 => {
                let plane = (f.width * f.height) as u64;
                let (pu, pv) = (src + plane, src + 2 * plane);
                let r = crop.unwrap_or([0.0, 0.0, f.width as f32, f.height as f32]);
                let mut b = stream.launch_builder(&self.yuv444_crop);
                b.arg(&src)
                    .arg(&pu)
                    .arg(&pv)
                    .arg(&pitch)
                    .arg(&sw)
                    .arg(&sh)
                    .arg(&dst);
                b.arg(&dw).arg(&dh).arg(&planar).arg(&f.color);
                b.arg(&r[0]).arg(&r[1]).arg(&r[2]).arg(&r[3]);
                // SAFETY: matches yuv444_to_rgb_crop; the planes are w x h at pitch w in `data`;
                // dst is a 3 x oh x ow output frame.
                unsafe { b.launch(cfg) }.map_err(|e| e.to_string())?;
            }
            FrameFormat::Nv12Even => {
                let chroma = src + co;
                let mut b = match crop {
                    Some(_) => stream.launch_builder(&self.nv12_crop),
                    None => stream.launch_builder(&self.nv12),
                };
                b.arg(&src)
                    .arg(&chroma)
                    .arg(&pitch)
                    .arg(&sw)
                    .arg(&sh)
                    .arg(&dst)
                    .arg(&dw)
                    .arg(&dh)
                    .arg(&planar)
                    .arg(&f.color);
                let r = crop.unwrap_or_default();
                if crop.is_some() {
                    b.arg(&r[0]).arg(&r[1]).arg(&r[2]).arg(&r[3]);
                }
                // SAFETY: matches nv12_to_rgb(_crop); `data` holds the even-pitch NV12 frame; dst
                // is a 3 x oh x ow output frame.
                unsafe { b.launch(cfg) }.map_err(|e| e.to_string())?;
            }
            other => return Err(format!("pooled frame format {other:?}")),
        }
        Ok(())
    }

    /// Serve a hit: convert the clip's frames into consecutive output frames from `dst` (each
    /// 3 x oh x ow) on `stream`, after the clip is ready; record the read.
    pub fn serve(
        &self,
        stream: &Arc<CudaStream>,
        clip: &PooledClip,
        crop: Option<[f32; 4]>,
        dst: u64,
        out: (u32, u32),
    ) -> Result<(), String> {
        stream.wait(&clip.ready).map_err(|e| e.to_string())?;
        let frame_bytes = 3 * out.0 as u64 * out.1 as u64;
        for (k, f) in clip.frames.iter().enumerate() {
            self.convert(stream, f, crop, dst + k as u64 * frame_bytes, out)?;
        }
        let ev = stream.record_event(None).map_err(|e| e.to_string())?;
        *clip.last_read.lock().unwrap() = Some(ev);
        Ok(())
    }
}

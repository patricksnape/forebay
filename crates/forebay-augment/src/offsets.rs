//! `Pipeline.offsets`: for each sample's anchor row, the rows `anchor + delta` clamped to the anchor's group (an
//! episode of contiguous rows), with a padding mask (LeRobot's `delta_timestamps` for non-video keys). The gather
//! runs on the host; GPU batches get it through one pinned upload on the stage's own stream.
use std::sync::Arc;

use cudarc::driver::CudaContext;

use crate::exec_buf::ExecStream;
use crate::{Error, ExecResult as Result};
use forebay_runtime::device::{DType, DeviceTensor, SmallUploads};

/// The rows of a values array `[N, ...]`, `row_bytes` each, and per row its group's `[start, end)`.
pub struct Rows<'a> {
    pub values: &'a [u8],
    pub row_bytes: usize,
    pub start: &'a [i64],
    pub end: &'a [i64],
}

impl Rows<'_> {
    /// The rows at `anchor + delta` for every anchor and delta, clamped to the anchor's group: the values
    /// `[B, K, ...]` (row-major) and the padding mask `[B, K]` (1 where the row fell outside the group).
    pub fn gather(&self, anchors: &[i64], deltas: &[i64]) -> Result<(Vec<u8>, Vec<u8>)> {
        let n = self.start.len();
        let k = deltas.len();
        let mut out = Vec::with_capacity(anchors.len() * k * self.row_bytes);
        let mut pad = Vec::with_capacity(anchors.len() * k);
        for &a in anchors {
            let i = usize::try_from(a)
                .ok()
                .filter(|&i| i < n)
                .ok_or_else(|| Error::Other(format!("offsets: anchor {a} of {n} rows")))?;
            let (lo, hi) = (self.start[i], self.end[i]);
            for &d in deltas {
                let q = a + d;
                pad.push(u8::from(q < lo || q >= hi));
                let r = q.clamp(lo, hi - 1) as usize * self.row_bytes;
                out.extend_from_slice(&self.values[r..r + self.row_bytes]);
            }
        }
        Ok((out, pad))
    }
}

/// Host arrays uploaded to one GPU, each into a device buffer of its own (the consumer may keep it), on the
/// uploader's stream and handed out with a ready event.
pub struct HostUploads {
    ctx: Arc<CudaContext>,
    es: ExecStream,
    small: SmallUploads,
}

impl HostUploads {
    pub fn new(ctx: Arc<CudaContext>) -> Result<Self> {
        ctx.bind_to_thread()?;
        Ok(HostUploads {
            es: ExecStream::new(&ctx)?,
            small: SmallUploads::default(),
            ctx,
        })
    }

    /// `bytes`, a contiguous `shape` of `dtype`, on the GPU.
    pub fn upload(&mut self, bytes: &[u8], shape: Vec<i64>, dtype: DType) -> Result<DeviceTensor> {
        self.ctx.bind_to_thread()?;
        let buf = self.small.upload(&self.ctx, &self.es.stream, bytes)?;
        let ready = self.es.finish(Vec::new())?;
        Ok(self.es.tensor(buf, shape, dtype, ready))
    }
}

#[cfg(test)]
mod tests {
    use super::Rows;

    #[test]
    fn clamps_to_the_group_and_marks_padding() {
        // rows 0..5: groups [0, 2) and [2, 5); one byte per row, its index
        let values: Vec<u8> = (0..5).collect();
        let (start, end) = ([0, 0, 2, 2, 2], [2, 2, 5, 5, 5]);
        let rows = Rows {
            values: &values,
            row_bytes: 1,
            start: &start,
            end: &end,
        };
        let (v, pad) = rows.gather(&[1, 2, 4], &[-1, 0, 1]).unwrap();
        assert_eq!(v, [0, 1, 1, 2, 2, 3, 3, 4, 4]);
        assert_eq!(pad, [0, 0, 1, 1, 0, 0, 0, 0, 1]);
        assert!(rows.gather(&[5], &[0]).is_err());
    }
}

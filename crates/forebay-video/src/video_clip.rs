//! Decode one planned clip from the bytes of its byte range (no demuxer at read time).
use forebay_gpu::{DecodeError, Decoder, Frame};
use forebay_index::{ClipPlan, VideoTrack, annexb};

#[derive(Debug, thiserror::Error)]
pub enum ClipError {
    #[error(transparent)]
    Decode(#[from] DecodeError),
    #[error(transparent)]
    AnnexB(#[from] annexb::AnnexBError),
    #[error("clip produced {got} frames, expected {want}")]
    FrameCount { got: usize, want: usize },
}

/// Feed the video packets of `plan` from `buf` (the bytes of `plan.range`, converted in place) and
/// return the kept frames in display order. Pre-roll frames are decoded but never copied.
pub fn decode_clip(
    dec: &mut Decoder,
    track: &VideoTrack,
    plan: &ClipPlan,
    buf: &mut [u8],
) -> Result<Vec<Frame>, ClipError> {
    dec.set_keep(Some(plan.keep.clone()));
    dec.feed(&track.param_sets, None)?;
    let mut tmp = Vec::new();
    for &(pi, off) in &plan.video {
        let pkt = &mut buf[off as usize..off as usize + track.packets.size[pi] as usize];
        let pts = Some(track.packets.pts[pi]);
        match track.nal_length_size {
            0 => dec.feed(pkt, pts)?,
            4 => {
                annexb::convert_in_place(pkt)?;
                dec.feed(pkt, pts)?
            }
            n => {
                tmp.clear();
                annexb::append(&mut tmp, pkt, n)?;
                dec.feed(&tmp, pts)?
            }
        }
    }
    dec.finish()?;
    let mut out = Vec::new();
    while let Some(f) = dec.next_frame() {
        out.push(f);
    }
    let want = track
        .packets
        .pts
        .iter()
        .filter(|p| plan.keep.contains(p))
        .count();
    if out.len() != want {
        return Err(ClipError::FrameCount {
            got: out.len(),
            want,
        });
    }
    Ok(out)
}

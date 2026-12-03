//! Ingest a local media file: its packets and codec configuration, read in-process with the bundled FFmpeg
//! libraries (the `libav` feature), then the container fix-ups and a check that every video packet parses.
use crate::annexb::AnnexBError;
use crate::{AudioTrack, MediaIndex, VideoTrack, annexb};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// What the demuxer reads: the container's format name, size and duration, the first video track and every
/// audio track, with their packets.
pub(crate) struct Demuxed {
    pub format: String,
    pub size: u64,
    pub duration_s: f64,
    pub video: Option<VideoTrack>,
    pub audio: Vec<AudioTrack>,
}

#[derive(Debug, thiserror::Error)]
pub enum IngestError {
    #[error("reading the file: {0}")]
    Io(#[from] std::io::Error),
    #[error("demuxing: {0}")]
    Demux(String),
    #[error("unexpected media: {0}")]
    Parse(String),
    #[error(
        "indexing media needs the FFmpeg libraries: this build of forebay-index has no `libav` feature"
    )]
    Unavailable,
    #[error("codec config: {0}")]
    Config(#[from] AnnexBError),
    #[error("matroska: {0}")]
    Matroska(#[from] crate::matroska::BlockError),
    #[error("video packet {index} at byte {pos} is not a valid length-prefixed packet")]
    BadPacket { index: usize, pos: u64 },
}

#[derive(Clone, Copy, Debug)]
pub struct IngestOptions {
    /// Read every video packet back from the file and check it parses (local files only).
    pub validate: bool,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self { validate: true }
    }
}

/// Index a local media file (first video track and all audio tracks).
pub fn ingest(path: impl AsRef<Path>) -> Result<MediaIndex, IngestError> {
    ingest_with(path, IngestOptions::default())
}

pub fn ingest_with(path: impl AsRef<Path>, opts: IngestOptions) -> Result<MediaIndex, IngestError> {
    let path = path.as_ref();
    let Demuxed {
        format: format_name,
        size,
        duration_s,
        mut video,
        mut audio,
    } = demux(path)?;
    if format_name.contains("matroska") || format_name.contains("webm") {
        let mut f = std::fs::File::open(path)?;
        if let Some(v) = video.as_mut() {
            crate::matroska::fix_positions(&mut f, &mut v.packets)?;
        }
        for a in audio.iter_mut() {
            crate::matroska::fix_positions(&mut f, &mut a.packets)?;
        }
    }
    if opts.validate
        && let Some(v) = &video
        && v.nal_length_size > 0
    {
        let mut f = std::fs::File::open(path)?;
        let mut buf = Vec::new();
        for i in 0..v.packets.len() {
            buf.resize(v.packets.size[i] as usize, 0);
            f.seek(SeekFrom::Start(v.packets.pos[i]))?;
            f.read_exact(&mut buf)?;
            let mut out = Vec::with_capacity(buf.len() + 16);
            annexb::append(&mut out, &buf, v.nal_length_size).map_err(|_| {
                IngestError::BadPacket {
                    index: i,
                    pos: v.packets.pos[i],
                }
            })?;
        }
    }
    Ok(MediaIndex {
        format: format_name,
        size,
        duration_s,
        video,
        audio,
    })
}

#[cfg(feature = "libav")]
fn demux(path: &Path) -> Result<Demuxed, IngestError> {
    crate::libav::demux(path)
}

#[cfg(not(feature = "libav"))]
fn demux(_: &Path) -> Result<Demuxed, IngestError> {
    Err(IngestError::Unavailable)
}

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
    /// The first [`Self::HEAD`] video packets, to compare with the file's bytes at their positions.
    pub head: Vec<Vec<u8>>,
}

#[cfg(feature = "libav")]
impl Demuxed {
    pub const HEAD: usize = 8;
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
    #[error(
        "the video packets of its {0} container cannot be read in place; rewrite it as MP4 without re-encoding: \
         ffmpeg -i in.ts -c copy out.mp4"
    )]
    NotInPlace(String),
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
    finish(demux(path)?, opts, || std::fs::File::open(path))
}

/// Index a whole media file held in memory, as [`ingest`] indexes a file: the packets' positions are offsets
/// into `data`.
pub fn ingest_bytes(data: &[u8]) -> Result<MediaIndex, IngestError> {
    finish(demux_bytes(data)?, IngestOptions::default(), || {
        Ok(std::io::Cursor::new(data))
    })
}

/// The container fix-ups and the packet check of a demuxed file, reading it again through `open`.
fn finish<R: Read + Seek>(
    demuxed: Demuxed,
    opts: IngestOptions,
    open: impl Fn() -> std::io::Result<R>,
) -> Result<MediaIndex, IngestError> {
    let Demuxed {
        format: format_name,
        size,
        duration_s,
        mut video,
        mut audio,
        head,
    } = demuxed;
    if format_name.contains("matroska") || format_name.contains("webm") {
        let mut f = open()?;
        if let Some(v) = video.as_mut() {
            crate::matroska::fix_positions(&mut f, &mut v.packets)?;
        }
        for a in audio.iter_mut() {
            crate::matroska::fix_positions(&mut f, &mut a.packets)?;
        }
    }
    if let Some(v) = &video {
        let mut f = open()?;
        let mut buf = Vec::new();
        for (packet, &pos) in head.iter().zip(&v.packets.pos) {
            f.seek(SeekFrom::Start(pos))?;
            buf.clear();
            f.by_ref().take(packet.len() as u64).read_to_end(&mut buf)?;
            if buf != *packet {
                return Err(IngestError::NotInPlace(format_name));
            }
        }
    }
    if opts.validate
        && let Some(v) = &video
        && v.nal_length_size > 0
    {
        let mut f = open()?;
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

#[cfg(feature = "libav")]
fn demux_bytes(data: &[u8]) -> Result<Demuxed, IngestError> {
    crate::libav::demux_bytes(data)
}

#[cfg(not(feature = "libav"))]
fn demux_bytes(_: &[u8]) -> Result<Demuxed, IngestError> {
    Err(IngestError::Unavailable)
}

//! Compact, versioned binary encoding of a [`MediaIndex`] (stored per row as a small blob).
//!
//! Packet columns are stored separately, each as zigzag varints of deltas from the previous value
//! (positions, timestamps) or raw varints (sizes), with flags packed as bits. Typical cost is
//! ~5-8 bytes per packet.
use crate::{AudioTrack, Chroma, MediaIndex, Packets, TimeBase, VideoCodec, VideoTrack};

const MAGIC: &[u8; 4] = b"FBIX";
const VERSION: u8 = 3;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum CodecError {
    #[error("not a forebay index (bad magic)")]
    Magic,
    #[error("another version of forebay wrote it (format {0}): index the videos again")]
    Version(u8),
    #[error("index is truncated or corrupt")]
    Corrupt,
}

struct W(Vec<u8>);
impl W {
    fn u(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push((v as u8) | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
    fn i(&mut self, v: i64) {
        self.u(((v << 1) ^ (v >> 63)) as u64)
    }
    fn bytes(&mut self, b: &[u8]) {
        self.u(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    fn deltas(&mut self, v: &[i64]) {
        let mut prev = 0i64;
        for &x in v {
            self.i(x.wrapping_sub(prev));
            prev = x;
        }
    }
    fn bits(&mut self, v: &[bool]) {
        for chunk in v.chunks(8) {
            self.0.push(
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u8, |a, (i, &b)| a | ((b as u8) << i)),
            );
        }
    }
}

struct R<'a>(&'a [u8]);
impl R<'_> {
    fn u(&mut self) -> Result<u64, CodecError> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = self.0.split_first().ok_or(CodecError::Corrupt)?;
            self.0 = rest;
            v |= ((b & 0x7f) as u64) << shift;
            if b < 0x80 {
                return Ok(v);
            }
        }
        Err(CodecError::Corrupt)
    }
    fn i(&mut self) -> Result<i64, CodecError> {
        let z = self.u()?;
        Ok(((z >> 1) as i64) ^ -((z & 1) as i64))
    }
    fn take(&mut self, n: usize) -> Result<&[u8], CodecError> {
        if self.0.len() < n {
            return Err(CodecError::Corrupt);
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn bytes(&mut self) -> Result<Vec<u8>, CodecError> {
        let n = self.u()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn f64(&mut self) -> Result<f64, CodecError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn deltas(&mut self, n: usize) -> Result<Vec<i64>, CodecError> {
        let mut out = Vec::with_capacity(n);
        let mut prev = 0i64;
        for _ in 0..n {
            prev = prev.wrapping_add(self.i()?);
            out.push(prev);
        }
        Ok(out)
    }
    fn bits(&mut self, n: usize) -> Result<Vec<bool>, CodecError> {
        let b = self.take(n.div_ceil(8))?;
        Ok((0..n).map(|i| b[i / 8] >> (i % 8) & 1 == 1).collect())
    }
}

fn put_packets(w: &mut W, p: &Packets) {
    w.u(p.len() as u64);
    w.deltas(&p.pts);
    w.deltas(&p.dts);
    w.deltas(&p.duration);
    w.deltas(&p.pos.iter().map(|&x| x as i64).collect::<Vec<_>>());
    for &s in &p.size {
        w.u(s as u64);
    }
    w.bits(&p.key);
    w.bits(&p.discard);
    let skips: Vec<(usize, u32)> = p
        .skip_start
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, s)| s != 0)
        .collect();
    w.u(skips.len() as u64);
    for (i, s) in skips {
        w.u(i as u64);
        w.u(s as u64);
    }
    w.u(p.sample_start.len() as u64);
    w.deltas(&p.sample_start);
}

fn get_packets(r: &mut R) -> Result<Packets, CodecError> {
    let n = r.u()? as usize;
    if n > r.0.len() * 8 {
        return Err(CodecError::Corrupt); // every packet costs at least a few bytes
    }
    let pts = r.deltas(n)?;
    let dts = r.deltas(n)?;
    let duration = r.deltas(n)?;
    let pos = r.deltas(n)?.into_iter().map(|x| x as u64).collect();
    let size = (0..n)
        .map(|_| r.u().map(|v| v as u32))
        .collect::<Result<_, _>>()?;
    let key = r.bits(n)?;
    let discard = r.bits(n)?;
    let mut skip_start = vec![0u32; n];
    for _ in 0..r.u()? {
        let i = r.u()? as usize;
        *skip_start.get_mut(i).ok_or(CodecError::Corrupt)? = r.u()? as u32;
    }
    let ns = r.u()? as usize;
    if ns != 0 && ns != n {
        return Err(CodecError::Corrupt);
    }
    let sample_start = r.deltas(ns)?;
    Ok(Packets {
        pts,
        dts,
        duration,
        pos,
        size,
        key,
        discard,
        skip_start,
        sample_start,
    })
}

/// A video codec's code in the index (fixed: an index keeps its meaning whatever the enum's order).
fn codec_code(c: VideoCodec) -> u64 {
    match c {
        VideoCodec::H264 => 0,
        VideoCodec::Hevc => 1,
        VideoCodec::Vp9 => 2,
        VideoCodec::Av1 => 3,
        VideoCodec::Other => 4,
        VideoCodec::Mpeg4 => 5,
        VideoCodec::Vp8 => 6,
    }
}

fn codec_of(code: u64) -> VideoCodec {
    match code {
        0 => VideoCodec::H264,
        1 => VideoCodec::Hevc,
        2 => VideoCodec::Vp9,
        3 => VideoCodec::Av1,
        5 => VideoCodec::Mpeg4,
        6 => VideoCodec::Vp8,
        _ => VideoCodec::Other,
    }
}

/// A chroma sampling's code in the index (fixed, as [`codec_code`]).
fn chroma_code(c: Chroma) -> u64 {
    match c {
        Chroma::Unknown => 0,
        Chroma::Yuv420 => 1,
        Chroma::Yuv422 => 2,
        Chroma::Yuv444 => 3,
        Chroma::Other => 4,
    }
}

fn chroma_of(code: u64) -> Chroma {
    match code {
        0 => Chroma::Unknown,
        1 => Chroma::Yuv420,
        2 => Chroma::Yuv422,
        3 => Chroma::Yuv444,
        _ => Chroma::Other,
    }
}

fn put_tb(w: &mut W, tb: TimeBase) {
    w.i(tb.num);
    w.i(tb.den);
}
fn get_tb(r: &mut R) -> Result<TimeBase, CodecError> {
    Ok(TimeBase {
        num: r.i()?,
        den: r.i()?,
    })
}

impl MediaIndex {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = W(Vec::with_capacity(64));
        w.0.extend_from_slice(MAGIC);
        w.0.push(VERSION);
        w.bytes(self.format.as_bytes());
        w.u(self.size);
        w.f64(self.duration_s);
        match &self.video {
            None => w.u(0),
            Some(v) => {
                w.u(1);
                w.u(v.stream_index as u64);
                w.u(codec_code(v.codec));
                w.u(v.width as u64);
                w.u(v.height as u64);
                w.u(v.turn as u64);
                w.u(v.bits as u64);
                w.u(chroma_code(v.chroma));
                put_tb(&mut w, v.time_base);
                w.bytes(&v.extradata);
                w.u(v.nal_length_size as u64);
                w.bytes(&v.param_sets);
                put_packets(&mut w, &v.packets);
            }
        }
        w.u(self.audio.len() as u64);
        for a in &self.audio {
            w.u(a.stream_index as u64);
            w.bytes(a.codec.as_bytes());
            w.u(a.sample_rate as u64);
            w.u(a.channels as u64);
            put_tb(&mut w, a.time_base);
            w.bytes(&a.extradata);
            w.u(a.initial_padding as u64);
            w.f64(a.start_time_s);
            put_packets(&mut w, &a.packets);
        }
        w.0
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, CodecError> {
        if b.len() < 5 || &b[..4] != MAGIC {
            return Err(CodecError::Magic);
        }
        if b[4] != VERSION {
            return Err(CodecError::Version(b[4]));
        }
        let mut r = R(&b[5..]);
        let s = |v: Vec<u8>| String::from_utf8(v).map_err(|_| CodecError::Corrupt);
        let format = s(r.bytes()?)?;
        let size = r.u()?;
        let duration_s = r.f64()?;
        let video = match r.u()? {
            0 => None,
            1 => Some(VideoTrack {
                stream_index: r.u()? as u32,
                codec: codec_of(r.u()?),
                width: r.u()? as u32,
                height: r.u()? as u32,
                turn: r.u()? as u8 & 3,
                bits: r.u()? as u8,
                chroma: chroma_of(r.u()?),
                time_base: get_tb(&mut r)?,
                extradata: r.bytes()?,
                nal_length_size: r.u()? as u8,
                param_sets: r.bytes()?,
                packets: get_packets(&mut r)?,
            }),
            _ => return Err(CodecError::Corrupt),
        };
        let n_audio = r.u()? as usize;
        let mut audio = Vec::new();
        for _ in 0..n_audio {
            audio.push(AudioTrack {
                stream_index: r.u()? as u32,
                codec: s(r.bytes()?)?,
                sample_rate: r.u()? as u32,
                channels: r.u()? as u32,
                time_base: get_tb(&mut r)?,
                extradata: r.bytes()?,
                initial_padding: r.u()? as u32,
                start_time_s: r.f64()?,
                packets: get_packets(&mut r)?,
            });
        }
        if !r.0.is_empty() {
            return Err(CodecError::Corrupt);
        }
        Ok(MediaIndex {
            format,
            size,
            duration_s,
            video,
            audio,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_codec_codes_are_fixed() {
        use VideoCodec::*;
        let all = [H264, Hevc, Vp9, Av1, Other, Mpeg4, Vp8];
        let codes: Vec<u64> = all.iter().map(|&c| codec_code(c)).collect();
        assert_eq!(codes, [0, 1, 2, 3, 4, 5, 6]);
        assert!(all.iter().all(|&c| codec_of(codec_code(c)) == c));
        assert_eq!(codec_of(99), Other);
        for (i, c) in [
            Chroma::Unknown,
            Chroma::Yuv420,
            Chroma::Yuv422,
            Chroma::Yuv444,
            Chroma::Other,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!((chroma_code(c), chroma_of(i as u64)), (i as u64, c));
        }
    }
}

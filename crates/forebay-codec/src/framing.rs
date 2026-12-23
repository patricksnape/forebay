//! Whether an MP3 or Ogg file is whole, from its framing alone.
//!
//! Decoders look for the next frame past damaged bytes and go on from there, so what they return is shorter than the
//! file's audio and everything after the damage is early. Both formats show it: an MP3 frame says where the next one
//! starts, and an Ogg page has a number and a checksum.

/// Err, saying where, when `bytes` is an MP3 or Ogg file with a part missing or unreadable. Other formats pass.
pub(crate) fn check(bytes: &[u8]) -> Result<(), String> {
    if bytes.starts_with(b"OggS") {
        return ogg(bytes);
    }
    let start = id3v2(bytes);
    match bytes.get(start..).and_then(frame) {
        // (two frames in a row: a sync code alone also starts other files)
        Some(f) if start > 0 || bytes.get(start + f.len..).and_then(frame).is_some() => {
            mp3(bytes, start)
        }
        _ => Ok(()),
    }
}

/// The bytes of the ID3v2 tag `b` starts with (0 without one).
fn id3v2(b: &[u8]) -> usize {
    match b {
        [b'I', b'D', b'3', _, _, flags, a, b, c, d, ..] => {
            let n = [a, b, c, d]
                .iter()
                .fold(0usize, |n, &&x| n << 7 | usize::from(x & 0x7f));
            // (a footer repeats the header)
            10 + n + if flags & 0x10 != 0 { 10 } else { 0 }
        }
        _ => 0,
    }
}

/// An MPEG layer III frame's header.
struct Frame {
    len: usize,
    /// Where a Xing or Info header would be in it.
    info: usize,
}

/// The layer III frame `b` starts with. None for a free-format one, whose length its header does not say.
fn frame(b: &[u8]) -> Option<Frame> {
    const RATES: [[usize; 14]; 2] = [
        [
            32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
        ],
        [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    ];
    let &[0xff, b1, b2, b3, ..] = b else {
        return None;
    };
    // (the rest of the sync code, and layer III)
    if b1 & 0xe6 != 0xe2 {
        return None;
    }
    let (shift, v1) = match b1 >> 3 & 3 {
        0 => (2, false),
        2 => (1, false),
        3 => (0, true),
        _ => return None,
    };
    let hz = *[44_100usize, 48_000, 32_000].get(usize::from(b2 >> 2 & 3))? >> shift;
    let kbps = *RATES[usize::from(!v1)].get(usize::from(b2 >> 4).checked_sub(1)?)?;
    let mono = b3 >> 6 == 3;
    Some(Frame {
        len: if v1 { 144_000 } else { 72_000 } * kbps / hz + usize::from(b2 >> 1 & 1),
        info: 4 + match (v1, mono) {
            (true, false) => 32,
            (false, true) => 9,
            _ => 17,
        },
    })
}

/// Each frame of the MP3 file starts where the one before it ends, and there are as many as its Info header says.
fn mp3(bytes: &[u8], start: usize) -> Result<(), String> {
    let mut at = start;
    let (mut frames, mut stated) = (0u32, None);
    while let Some(rest) = bytes.get(at..).filter(|r| !r.is_empty()) {
        if let Some(f) = frame(rest) {
            if frames == 0
                && let Some(i) = rest.get(f.info..f.info + 12)
                && matches!(&i[..4], b"Xing" | b"Info")
                && i[7] & 1 == 1
            {
                // (it is not one of the frames it counts)
                stated = Some(u32::from_be_bytes([i[8], i[9], i[10], i[11]]) + 1);
            }
            frames += 1;
            at += f.len;
            continue;
        }
        at += match rest {
            [b'I', b'D', b'3', ..] => id3v2(rest),
            // (tags at the end, and padding)
            [b'T', b'A', b'G', ..] | [b'A', b'P', b'E', b'T', ..] | [b'L', b'Y', b'R', ..] => break,
            r if r.iter().all(|&x| x == 0) => break,
            // (what follows the last frame, when no other one does)
            r if (1..r.len()).all(|i| frame(&r[i..]).is_none_or(|f| f.len + i > r.len())) => break,
            _ => {
                return Err(format!(
                    "no MP3 frame starts at byte {at}, where one should"
                ));
            }
        };
    }
    match stated {
        Some(n) if frames < n => Err(format!("it states {n} MP3 frames and holds {frames}")),
        _ => Ok(()),
    }
}

/// The Ogg file's pages follow each other, each with its checksum, and none is missing.
fn ogg(bytes: &[u8]) -> Result<(), String> {
    let mut at = 0;
    // (each logical stream numbers its own pages)
    let mut next: Vec<(u32, u32)> = Vec::new();
    while at < bytes.len() {
        let broken = || format!("no whole Ogg page starts at byte {at}, where one should");
        let page = &bytes[at..];
        let head = page
            .get(..27)
            .filter(|h| h.starts_with(b"OggS"))
            .ok_or_else(broken)?;
        let word = |i: usize| u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]);
        let segments = page
            .get(27..27 + usize::from(head[26]))
            .ok_or_else(broken)?;
        let len = 27 + segments.len() + segments.iter().map(|&n| usize::from(n)).sum::<usize>();
        let page = page.get(..len).ok_or_else(broken)?;
        let sum = crc(crc(crc(0, &page[..22]), &[0; 4]), &page[26..]);
        if sum != word(22) {
            return Err(format!(
                "the Ogg page at byte {at} does not match its checksum"
            ));
        }
        let (stream, number) = (word(14), word(18));
        match next.iter_mut().find(|(s, _)| *s == stream) {
            Some((_, n)) if *n != number => {
                return Err(format!("Ogg page {n} is missing at byte {at}"));
            }
            Some((_, n)) => *n = n.wrapping_add(1),
            None => next.push((stream, number.wrapping_add(1))),
        }
        at += len;
    }
    Ok(())
}

/// Ogg's CRC-32 of `bytes`, going on from `sum`.
fn crc(sum: u32, bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = (i as u32) << 24;
            let mut k = 0;
            while k < 8 {
                c = if c >> 31 == 1 {
                    c << 1 ^ 0x04c1_1db7
                } else {
                    c << 1
                };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    bytes.iter().fold(sum, |c, &b| {
        c << 8 ^ TABLE[(c >> 24) as usize ^ usize::from(b)]
    })
}

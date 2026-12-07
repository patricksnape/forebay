//! penstock: one file per manifest version, a ZIP archive with a fixed structure.
//!
//! A penstock is a valid ZIP (`unzip`, Python's `zipfile` and other ZIP tools read it) with these rules:
//!
//! 1. Every member is **stored** (no ZIP compression). The Arrow files inside compress their own buffers, so a
//!    member is one contiguous byte range: memory-mapped, or fetched with one ranged read, and decoded zero-copy.
//! 2. The **first member is `penstock`**, with no extra field, holding [`MARKER`] (`penstock 1\n`). Its bytes
//!    therefore start at offset 38, so a penstock is recognisable from its first 49 bytes after a rename.
//! 3. Every other member's data is **aligned to 64 bytes** (a zipalign-style padding extra field, ID `0xD935`, in
//!    its local header), as Arrow needs for zero-copy decoding.
//! 4. Each central directory entry carries a **penstock extra field** (ID [`OFFSET_ID`]) with the absolute offset
//!    of its member's data, so a reader locates every member from the central directory alone.
//! 5. The file always ends with the ZIP64 end-of-central-directory record, its locator and the end-of-central-
//!    directory record, and no ZIP comment: its last [`TAIL`] bytes. Opening a penstock is two ranged reads (the
//!    tail, then the central directory), whatever its size.
//!
//! Member names are unique; readers ignore members they do not know.

use std::io::{self, Read, Write};

/// The first member's name.
pub const MARKER_NAME: &str = "penstock";
/// The first member's content: the container version.
pub const MARKER: &[u8] = b"penstock 1\n";
/// Where the marker's content starts: the 30-byte local header plus the 8-byte name.
pub const MARKER_OFFSET: u64 = 30 + MARKER_NAME.len() as u64;
/// Member data alignment.
pub const ALIGN: u64 = 64;
/// The bytes at the end of every penstock: ZIP64 end of central directory (56), its locator (20), end of central
/// directory (22).
pub const TAIL: u64 = 56 + 20 + 22;
/// The central directory extra field that carries a member's data offset (`u64`).
pub const OFFSET_ID: u16 = 0x7370; // "ps"
/// zipalign's padding extra field.
const PAD_ID: u16 = 0xD935;
const ZIP64_ID: u16 = 0x0001;

const LOCAL_SIG: u32 = 0x0403_4b50;
const CD_SIG: u32 = 0x0201_4b50;
const EOCD64_SIG: u32 = 0x0606_4b50;
const LOC64_SIG: u32 = 0x0706_4b50;
const EOCD_SIG: u32 = 0x0605_4b50;
const U32_MAX: u64 = 0xFFFF_FFFF;
/// UTF-8 names.
const FLAGS: u16 = 0x0800;
/// 1980-01-01 00:00 in DOS date/time: fixed, so a penstock's bytes depend only on its members.
const DOS_TIME: u16 = 0;
const DOS_DATE: u16 = (1 << 5) | 1;

#[derive(Debug, thiserror::Error)]
pub enum PenstockError {
    #[error("io: {0}")]
    Io(#[from] io::Error),
    #[error("not a penstock: {0}")]
    Invalid(String),
}

/// One member: its name and where its data is in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    /// Absolute offset of the member's data.
    pub offset: u64,
    pub len: u64,
    pub crc32: u32,
}

struct Pending {
    name: String,
    header: u64,
    offset: u64,
    len: u64,
    crc32: u32,
}

/// Writes a penstock member by member to any `Write`; [`Writer::finish`] writes the central directory.
pub struct Writer<W: Write> {
    w: W,
    pos: u64,
    entries: Vec<Pending>,
}

fn put16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

/// The local file header of a stored member whose header starts at `at`, padded so its data is `ALIGN`-aligned
/// (`align: false` only for the marker).
fn local_header(name: &str, len: u64, crc32: u32, at: u64, align: bool) -> Vec<u8> {
    let zip64 = len >= U32_MAX;
    let mut extra = Vec::new();
    if zip64 {
        put16(&mut extra, ZIP64_ID);
        put16(&mut extra, 16);
        put64(&mut extra, len);
        put64(&mut extra, len);
    }
    let base = at + 30 + name.len() as u64 + extra.len() as u64;
    if align && !base.is_multiple_of(ALIGN) {
        let pad = (ALIGN - (base + 6) % ALIGN) % ALIGN;
        put16(&mut extra, PAD_ID);
        put16(&mut extra, 2 + pad as u16);
        put16(&mut extra, ALIGN as u16);
        extra.extend(std::iter::repeat_n(0u8, pad as usize));
    }
    let size = if zip64 { U32_MAX as u32 } else { len as u32 };
    let mut h = Vec::with_capacity(30 + name.len() + extra.len());
    put32(&mut h, LOCAL_SIG);
    put16(&mut h, if zip64 { 45 } else { 10 });
    put16(&mut h, FLAGS);
    put16(&mut h, 0); // stored
    put16(&mut h, DOS_TIME);
    put16(&mut h, DOS_DATE);
    put32(&mut h, crc32);
    put32(&mut h, size);
    put32(&mut h, size);
    put16(&mut h, name.len() as u16);
    put16(&mut h, extra.len() as u16);
    h.extend_from_slice(name.as_bytes());
    h.extend_from_slice(&extra);
    h
}

impl<W: Write> Writer<W> {
    /// Start a penstock: writes the marker member.
    pub fn new(mut w: W) -> io::Result<Self> {
        let crc = crc32fast::hash(MARKER);
        let h = local_header(MARKER_NAME, MARKER.len() as u64, crc, 0, false);
        w.write_all(&h)?;
        w.write_all(MARKER)?;
        let pos = (h.len() + MARKER.len()) as u64;
        debug_assert_eq!(h.len() as u64, MARKER_OFFSET);
        Ok(Self {
            w,
            pos,
            entries: vec![Pending {
                name: MARKER_NAME.into(),
                header: 0,
                offset: MARKER_OFFSET,
                len: MARKER.len() as u64,
                crc32: crc,
            }],
        })
    }

    /// Bytes written so far.
    pub fn position(&self) -> u64 {
        self.pos
    }

    fn check_name(&self, name: &str) -> io::Result<()> {
        if name.is_empty()
            || name.len() > u16::MAX as usize
            || self.entries.iter().any(|e| e.name == name)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("penstock member name {name:?} is empty, too long or already used"),
            ));
        }
        Ok(())
    }

    /// Add a member.
    pub fn add(&mut self, name: &str, data: &[u8]) -> io::Result<()> {
        self.add_from(
            name,
            data.len() as u64,
            crc32fast::hash(data),
            &mut &data[..],
        )
    }

    /// Add a member of `len` bytes read from `r`, whose CRC-32 the caller already knows.
    pub fn add_from(
        &mut self,
        name: &str,
        len: u64,
        crc32: u32,
        r: &mut dyn Read,
    ) -> io::Result<()> {
        self.check_name(name)?;
        let h = local_header(name, len, crc32, self.pos, true);
        self.w.write_all(&h)?;
        let header = self.pos;
        let offset = self.pos + h.len() as u64;
        let copied = io::copy(&mut r.take(len), &mut self.w)?;
        if copied != len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("penstock member {name}: {copied} of {len} bytes"),
            ));
        }
        self.pos = offset + len;
        self.entries.push(Pending {
            name: name.into(),
            header,
            offset,
            len,
            crc32,
        });
        Ok(())
    }

    /// Write the central directory and the end records; returns the writer and the file's length.
    pub fn finish(mut self) -> io::Result<(W, u64)> {
        let cd_offset = self.pos;
        let mut cd = Vec::new();
        for e in &self.entries {
            let big_len = e.len >= U32_MAX;
            let big_off = e.header >= U32_MAX;
            let mut extra = Vec::new();
            if big_len || big_off {
                let n = 8 * (2 * big_len as u16 + big_off as u16);
                put16(&mut extra, ZIP64_ID);
                put16(&mut extra, n);
                if big_len {
                    put64(&mut extra, e.len);
                    put64(&mut extra, e.len);
                }
                if big_off {
                    put64(&mut extra, e.header);
                }
            }
            put16(&mut extra, OFFSET_ID);
            put16(&mut extra, 8);
            put64(&mut extra, e.offset);
            let size = if big_len {
                U32_MAX as u32
            } else {
                e.len as u32
            };
            put32(&mut cd, CD_SIG);
            put16(&mut cd, (3 << 8) | 45); // made by: Unix, ZIP 4.5
            put16(&mut cd, if big_len || big_off { 45 } else { 10 });
            put16(&mut cd, FLAGS);
            put16(&mut cd, 0);
            put16(&mut cd, DOS_TIME);
            put16(&mut cd, DOS_DATE);
            put32(&mut cd, e.crc32);
            put32(&mut cd, size);
            put32(&mut cd, size);
            put16(&mut cd, e.name.len() as u16);
            put16(&mut cd, extra.len() as u16);
            put16(&mut cd, 0); // comment
            put16(&mut cd, 0); // disk
            put16(&mut cd, 0); // internal attributes
            put32(&mut cd, 0o100644 << 16); // external attributes: a regular file, rw-r--r--
            put32(
                &mut cd,
                if big_off {
                    U32_MAX as u32
                } else {
                    e.header as u32
                },
            );
            cd.extend_from_slice(e.name.as_bytes());
            cd.extend_from_slice(&extra);
        }
        let n = self.entries.len() as u64;
        let cd_len = cd.len() as u64;
        let eocd64 = cd_offset + cd_len;
        put32(&mut cd, EOCD64_SIG);
        put64(&mut cd, 44);
        put16(&mut cd, (3 << 8) | 45);
        put16(&mut cd, 45);
        put32(&mut cd, 0);
        put32(&mut cd, 0);
        put64(&mut cd, n);
        put64(&mut cd, n);
        put64(&mut cd, cd_len);
        put64(&mut cd, cd_offset);
        put32(&mut cd, LOC64_SIG);
        put32(&mut cd, 0);
        put64(&mut cd, eocd64);
        put32(&mut cd, 1);
        put32(&mut cd, EOCD_SIG);
        put16(&mut cd, 0);
        put16(&mut cd, 0);
        let n16 = if n >= 0xFFFF { 0xFFFF } else { n as u16 };
        put16(&mut cd, n16);
        put16(&mut cd, n16);
        put32(&mut cd, cd_len.min(U32_MAX) as u32);
        put32(&mut cd, cd_offset.min(U32_MAX) as u32);
        put16(&mut cd, 0); // no comment: the tail has a fixed length
        self.w.write_all(&cd)?;
        self.w.flush()?;
        let len = cd_offset + cd.len() as u64;
        Ok((self.w, len))
    }
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

/// Where the central directory is, from a penstock's last [`TAIL`] bytes and its length: `(offset, length)`.
pub fn central_directory(tail: &[u8], file_len: u64) -> Result<(u64, u64), PenstockError> {
    let bad = |m: &str| PenstockError::Invalid(m.into());
    if tail.len() as u64 != TAIL || file_len < TAIL + MARKER_OFFSET + MARKER.len() as u64 {
        return Err(bad("too short"));
    }
    if u32_at(tail, 76) != EOCD_SIG || u16_at(tail, 96) != 0 {
        return Err(bad(
            "no end of central directory record at the end (or a ZIP comment)",
        ));
    }
    if u32_at(tail, 56) != LOC64_SIG
        || u64_at(tail, 64) != file_len - TAIL
        || u32_at(tail, 0) != EOCD64_SIG
    {
        return Err(bad("no ZIP64 end records before the end"));
    }
    let (cd_len, cd_offset) = (u64_at(tail, 40), u64_at(tail, 48));
    if cd_offset.checked_add(cd_len) != Some(file_len - TAIL) {
        return Err(bad(
            "central directory does not end where the end records start",
        ));
    }
    Ok((cd_offset, cd_len))
}

/// The members listed in a penstock's central directory. The first must be the marker.
pub fn entries(cd: &[u8]) -> Result<Vec<Entry>, PenstockError> {
    let bad = |m: String| PenstockError::Invalid(m);
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < cd.len() {
        if cd.len() - i < 46 || u32_at(cd, i) != CD_SIG {
            return Err(bad(format!("bad central directory entry at {i}")));
        }
        let method = u16_at(cd, i + 10);
        let crc32 = u32_at(cd, i + 16);
        let (csize, usize_) = (u32_at(cd, i + 20) as u64, u32_at(cd, i + 24) as u64);
        let (nl, xl, cl) = (
            u16_at(cd, i + 28) as usize,
            u16_at(cd, i + 30) as usize,
            u16_at(cd, i + 32) as usize,
        );
        let end = i + 46 + nl + xl + cl;
        if end > cd.len() {
            return Err(bad(format!(
                "central directory entry at {i} runs past its end"
            )));
        }
        let name = std::str::from_utf8(&cd[i + 46..i + 46 + nl])
            .map_err(|_| bad("a member name is not UTF-8".into()))?
            .to_string();
        if method != 0 || csize != usize_ {
            return Err(bad(format!(
                "member {name} is compressed (penstock members are stored)"
            )));
        }
        let mut len = usize_;
        let mut offset = None;
        let mut x = i + 46 + nl;
        while x + 4 <= i + 46 + nl + xl {
            let (id, sz) = (u16_at(cd, x), u16_at(cd, x + 2) as usize);
            let body = &cd[x + 4..(x + 4 + sz).min(cd.len())];
            if id == ZIP64_ID && usize_ == U32_MAX && body.len() >= 8 {
                len = u64_at(body, 0);
            } else if id == OFFSET_ID && body.len() == 8 {
                offset = Some(u64_at(body, 0));
            }
            x += 4 + sz;
        }
        let offset =
            offset.ok_or_else(|| bad(format!("member {name} has no penstock offset field")))?;
        out.push(Entry {
            name,
            offset,
            len,
            crc32,
        });
        i = end;
    }
    match out.first() {
        Some(e)
            if e.name == MARKER_NAME
                && e.offset == MARKER_OFFSET
                && e.len == MARKER.len() as u64 =>
        {
            Ok(out)
        }
        _ => Err(bad("the first member is not the penstock marker".into())),
    }
}

/// Whether `head` (a file's first bytes, at least 49) starts like a penstock.
pub fn is_penstock(head: &[u8]) -> bool {
    let m = MARKER_OFFSET as usize;
    head.len() >= m + MARKER.len()
        && u32_at(head, 0) == LOCAL_SIG
        && &head[30..m] == MARKER_NAME.as_bytes()
        && &head[m..m + MARKER.len()] == MARKER
}

/// A penstock's members, read through `read(offset, len)` from a file of `file_len` bytes: the tail, the
/// central directory and the marker, three ranged reads.
pub fn index(
    file_len: u64,
    mut read: impl FnMut(u64, u64) -> io::Result<Vec<u8>>,
) -> Result<Vec<Entry>, PenstockError> {
    if file_len < TAIL + MARKER_OFFSET + MARKER.len() as u64 {
        return Err(PenstockError::Invalid("too short".into()));
    }
    let tail = read(file_len - TAIL, TAIL)?;
    let (cd_offset, cd_len) = central_directory(&tail, file_len)?;
    let out = entries(&read(cd_offset, cd_len)?)?;
    if !is_penstock(&read(0, MARKER_OFFSET + MARKER.len() as u64)?) {
        return Err(PenstockError::Invalid(
            "no penstock marker at the start".into(),
        ));
    }
    Ok(out)
}

/// [`index`] of a local file.
pub fn index_file(path: &std::path::Path) -> Result<Vec<Entry>, PenstockError> {
    use std::io::{Seek, SeekFrom};
    let mut f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    index(len, |o, n| {
        let mut v = vec![0u8; n as usize];
        f.seek(SeekFrom::Start(o))?;
        f.read_exact(&mut v)?;
        Ok(v)
    })
}

/// The member called `name`.
pub fn find<'a>(entries: &'a [Entry], name: &str) -> Option<&'a Entry> {
    entries.iter().find(|e| e.name == name)
}

/// Write a penstock of `members` to a byte vector.
pub fn encode<'a>(members: impl IntoIterator<Item = (&'a str, &'a [u8])>) -> io::Result<Vec<u8>> {
    let mut w = Writer::new(Vec::new())?;
    for (name, data) in members {
        w.add(name, data)?;
    }
    Ok(w.finish()?.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_vec(v: &[u8]) -> impl FnMut(u64, u64) -> io::Result<Vec<u8>> + '_ {
        |o, n| Ok(v[o as usize..(o + n) as usize].to_vec())
    }

    #[test]
    fn round_trip_alignment_and_marker() {
        let a: Vec<u8> = (0..1000u32).map(|i| i as u8).collect();
        let b = b"x".to_vec();
        let file = encode([
            ("rows.arrow", &a[..]),
            ("meta.arrow", &b[..]),
            ("index/part-00000.arrow", &[][..]),
        ])
        .unwrap();
        assert!(is_penstock(&file));
        assert_eq!(
            &file[MARKER_OFFSET as usize..MARKER_OFFSET as usize + MARKER.len()],
            MARKER
        );
        let es = index(file.len() as u64, read_vec(&file)).unwrap();
        assert_eq!(
            es.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            [
                "penstock",
                "rows.arrow",
                "meta.arrow",
                "index/part-00000.arrow"
            ]
        );
        for (e, want) in es[1..].iter().zip([&a[..], &b[..], &[][..]]) {
            assert!(e.offset.is_multiple_of(ALIGN), "{} aligned", e.name);
            assert_eq!(&file[e.offset as usize..(e.offset + e.len) as usize], want);
            assert_eq!(e.crc32, crc32fast::hash(want));
        }
    }

    #[test]
    fn rejects_duplicate_names_and_other_zips() {
        let mut w = Writer::new(Vec::new()).unwrap();
        w.add("a", b"1").unwrap();
        assert!(w.add("a", b"2").is_err());
        assert!(w.add(MARKER_NAME, b"2").is_err());
        let mut file = encode([("a", &b"1"[..])]).unwrap();
        file[MARKER_OFFSET as usize] = b'P';
        assert!(index(file.len() as u64, read_vec(&file)).is_err());
        assert!(index(10, |_, _| Ok(vec![])).is_err());
    }

    /// A member past 4 GiB: ZIP64 sizes and header offsets, without writing the bytes (a sink that keeps only the
    /// end of the file).
    #[test]
    fn zip64_offsets_and_sizes() {
        struct Tail {
            pos: u64,
            keep_from: u64,
            kept: Vec<u8>,
        }
        impl Write for Tail {
            fn write(&mut self, b: &[u8]) -> io::Result<usize> {
                let end = self.pos + b.len() as u64;
                if end > self.keep_from {
                    let s = self.keep_from.saturating_sub(self.pos) as usize;
                    self.kept.extend_from_slice(&b[s..]);
                }
                self.pos = end;
                Ok(b.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let big = (1u64 << 32) + 100;
        let mut zeros = io::repeat(0).take(big);
        let mut w = Writer::new(Tail {
            pos: 0,
            keep_from: big,
            kept: Vec::new(),
        })
        .unwrap();
        w.add_from("big", big, 0, &mut zeros).unwrap(); // (CRC not checked here)
        w.add("after", b"tail member").unwrap();
        let (t, len) = w.finish().unwrap();
        let read = |o: u64, n: u64| -> io::Result<Vec<u8>> {
            if o < t.keep_from {
                // the marker, from a fresh header
                let head = encode([]).unwrap();
                return Ok(head[o as usize..(o + n) as usize].to_vec());
            }
            let s = (o - t.keep_from) as usize;
            Ok(t.kept[s..s + n as usize].to_vec())
        };
        let es = index(len, read).unwrap();
        let big_e = find(&es, "big").unwrap();
        assert_eq!(big_e.len, big);
        let after = find(&es, "after").unwrap();
        assert!(after.offset > U32_MAX && after.offset.is_multiple_of(ALIGN));
        let s = (after.offset - t.keep_from) as usize;
        assert_eq!(&t.kept[s..s + after.len as usize], b"tail member");
    }
}

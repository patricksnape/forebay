//! Deflate-compressed zip members, decoded on read. An indexer that finds a member stored deflated
//! (zip's method 8) gives it a virtual object name `<zip>#deflate@<offset>+<length>` (the member's
//! compressed bytes in the zip) and rows that address its *uncompressed* bytes from 0. Wrapped
//! around a lane's transport, [`InflateTransport`] serves those reads by fetching the compressed
//! range from the real zip, inflating it, and copying out the requested part; every other object
//! passes straight through (zero copy, streamed as before). The last inflated member is kept, so a
//! lane reading one member in chunks inflates it once.
use std::sync::{Arc, Mutex};
use std::time::Instant;

use forebay_core::BufMut;
use forebay_core::arena::Arena;
use futures::future::BoxFuture;

use crate::transport::{
    ChunkSink, Error, ErrorKind, Failed, Filled, GetResult, StreamDone, StreamFailed, StreamResult,
    Transport,
};

/// `(zip object, compressed offset, compressed length)` of a virtual deflated-member object.
pub fn parse(object: &str) -> Option<(&str, u64, u64)> {
    // (a byte scan first: every read asks, and nearly every object is a plain one)
    if !object.as_bytes().contains(&b'#') {
        return None;
    }
    let (base, rest) = object.rsplit_once("#deflate@")?;
    let (off, len) = rest.split_once('+')?;
    Some((base, off.parse().ok()?, len.parse().ok()?))
}

type Cache = Arc<Mutex<Option<(Arc<str>, Arc<Vec<u8>>)>>>;

pub struct InflateTransport {
    inner: Arc<dyn Transport>,
    cache: Cache,
}

impl InflateTransport {
    pub fn new(inner: Arc<dyn Transport>) -> Self {
        InflateTransport {
            inner,
            cache: Arc::new(Mutex::new(None)),
        }
    }
}

/// The member's uncompressed bytes (from the cache or fetched + inflated).
async fn member(
    inner: Arc<dyn Transport>,
    cache: Cache,
    object: Arc<str>,
) -> Result<Arc<Vec<u8>>, Error> {
    if let Some((k, v)) = cache.lock().unwrap().as_ref()
        && *k == object
    {
        return Ok(v.clone());
    }
    let (base, off, len) =
        parse(&object).ok_or_else(|| Error::new(ErrorKind::Fatal, "not a deflated member"))?;
    let arena = Arena::heap(len.max(1) as usize);
    let buf = arena
        .alloc(len as usize)
        .await
        .map_err(|e| Error::new(ErrorKind::Fatal, e.to_string()))?;
    let got = inner
        .get(Arc::from(base), off, buf)
        .await
        .map_err(|f| f.err)?;
    let raw = miniz_oxide::inflate::decompress_to_vec(&got.buf)
        .map_err(|e| Error::new(ErrorKind::Fatal, format!("{object}: inflate failed: {e:?}")))?;
    let raw = Arc::new(raw);
    *cache.lock().unwrap() = Some((object, raw.clone()));
    Ok(raw)
}

fn copy_out(raw: &[u8], object: &str, offset: u64, dst: &mut BufMut) -> Result<(), Error> {
    let (a, b) = (offset as usize, offset as usize + dst.len());
    if b > raw.len() {
        return Err(Error::new(
            ErrorKind::Fatal,
            format!(
                "{object}: read [{a}, {b}) past the member's {} bytes",
                raw.len()
            ),
        ));
    }
    dst.copy_from_slice(&raw[a..b]);
    Ok(())
}

impl Transport for InflateTransport {
    fn get(&self, object: Arc<str>, offset: u64, mut dst: BufMut) -> BoxFuture<'static, GetResult> {
        if parse(&object).is_none() {
            return self.inner.get(object, offset, dst);
        }
        let (inner, cache) = (self.inner.clone(), self.cache.clone());
        Box::pin(async move {
            let t0 = Instant::now();
            let raw = match member(inner, cache, object.clone()).await {
                Ok(r) => r,
                Err(e) => return Err(Failed::new(e, Some(dst))),
            };
            match copy_out(&raw, &object, offset, &mut dst) {
                Ok(()) => Ok(Filled {
                    buf: dst,
                    ttfb: t0.elapsed(),
                }),
                Err(e) => Err(Failed::new(e, Some(dst))),
            }
        })
    }

    fn get_inline(
        &self,
        object: Arc<str>,
        offset: u64,
        dst: BufMut,
    ) -> BoxFuture<'static, GetResult> {
        if parse(&object).is_none() {
            return self.inner.get_inline(object, offset, dst);
        }
        self.get(object, offset, dst)
    }

    fn get_cancellable(
        &self,
        object: Arc<str>,
        offset: u64,
        dst: BufMut,
        cancel: crate::transport::Cancel,
    ) -> BoxFuture<'static, GetResult> {
        if parse(&object).is_none() {
            return self.inner.get_cancellable(object, offset, dst, cancel);
        }
        self.get(object, offset, dst)
    }

    fn name(&self) -> &str {
        self.inner.name()
    }
    fn latency_signals_congestion(&self) -> bool {
        self.inner.latency_signals_congestion()
    }
    fn remote(&self) -> bool {
        self.inner.remote()
    }
    fn coalesce_gap(&self) -> u64 {
        self.inner.coalesce_gap()
    }

    fn streams(&self) -> bool {
        self.inner.streams()
    }

    fn get_stream(
        &self,
        object: Arc<str>,
        mut sink: ChunkSink,
    ) -> BoxFuture<'static, StreamResult> {
        if parse(&object).is_none() {
            return self.inner.get_stream(object, sink);
        }
        let (inner, cache) = (self.inner.clone(), self.cache.clone());
        Box::pin(async move {
            let t0 = Instant::now();
            let raw = match member(inner, cache, object.clone()).await {
                Ok(r) => r,
                Err(e) => return Err(StreamFailed::new(e, sink)),
            };
            let (a, b) = (sink.offset() as usize, sink.end() as usize);
            if b > raw.len() {
                let e = Error::new(ErrorKind::Fatal, format!("{object}: read past the member"));
                return Err(StreamFailed::new(e, sink));
            }
            if let Err(e) = sink.write(&raw[a..b]).await {
                return Err(StreamFailed::new(e, sink));
            }
            if let Err(e) = sink.finish() {
                return Err(StreamFailed::new(e, sink));
            }
            Ok(StreamDone { ttfb: t0.elapsed() })
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn parse_names() {
        assert_eq!(
            super::parse("data/a.zip#deflate@120+4000"),
            Some(("data/a.zip", 120, 4000))
        );
        assert_eq!(super::parse("data/a.zip"), None);
        assert_eq!(super::parse("x#deflate@a+1"), None);
    }
}

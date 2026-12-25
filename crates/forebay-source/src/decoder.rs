//! The extension point for a lane that decodes each item on the CPU.
//!
//! **Unstable.** This interface may change in any release until forebay 0.1 freezes it. Decoders are linked into
//! forebay's own build and registered by name; there is no plugin ABI.
//!
//! A decoder turns one item's bytes (one row's value of one blob column) into the item's slots of a batch's
//! outputs. It declares its outputs once, when it is opened ([`CpuDecoder::outputs`]): each has a dtype, a shape per
//! sample that is fixed or ragged (a variable number of rows of one shape), and whether a sample can be null. The
//! engine does everything else: it plans the steps, reads the bytes, runs the decoder on its threads, replaces a
//! failed example with another example of its batch, and delivers, resumes and previews the batches.
//!
//! The engine allocates each output once per batch and hands every item its own slice of it, so a decoder writes in
//! place and allocates nothing per item. A ragged output's slice has the rows [`CpuDecoder::measure`] reported for
//! the item, which reads only what it needs to count them (a header).
//!
//! A ragged output arrives as its rows concatenated over the batch, `values` of shape `(rows, *row)`, beside
//! `offsets` (`B + 1` int64 values from 0: sample `i` is `values[offsets[i]:offsets[i + 1]]`) and lengths (`B` int64
//! row counts).
//!
//! [`decode_batch`] is the batch step on its own: an extension's tests run it on bytes they make, with no engine.
use std::collections::BTreeMap;

/// The element type of an output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DType {
    U8,
    I16,
    U16,
    I32,
    I64,
    F32,
    F64,
    Bool,
}

impl DType {
    /// The NumPy name (`"float32"`, `"bool"`, ...).
    pub fn name(self) -> &'static str {
        match self {
            DType::U8 => "uint8",
            DType::I16 => "int16",
            DType::U16 => "uint16",
            DType::I32 => "int32",
            DType::I64 => "int64",
            DType::F32 => "float32",
            DType::F64 => "float64",
            DType::Bool => "bool",
        }
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            DType::U8 | DType::Bool => 1,
            DType::I16 | DType::U16 => 2,
            DType::I32 | DType::F32 => 4,
            DType::I64 | DType::F64 => 8,
        }
    }

    /// The dtype of NumPy name `name`.
    pub fn parse(name: &str) -> Option<DType> {
        [
            DType::U8,
            DType::I16,
            DType::U16,
            DType::I32,
            DType::I64,
            DType::F32,
            DType::F64,
            DType::Bool,
        ]
        .into_iter()
        .find(|d| d.name() == name)
    }
}

/// How a column's bytes decode: the codec of its [`Kind`] (Python's `forebay.Codec`, by the same wire names).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Codec {
    Opaque,
    Auto,
    Jpeg,
    Png,
    Webp,
    Avif,
    Tiff,
    Jpeg2000,
    Fbzc,
    Raw,
    Npy,
    H264,
    Hevc,
    Flac,
    Wav,
    Aac,
    Utf8,
    ShuffleZstd,
    Volume,
    Zarr,
    /// A row's images, each with the sizes a processor resizes it to (`forebay.ingest.tokenize`).
    Images,
}

impl Codec {
    /// Every codec.
    pub const ALL: [Codec; 21] = [
        Codec::Opaque,
        Codec::Auto,
        Codec::Jpeg,
        Codec::Png,
        Codec::Webp,
        Codec::Avif,
        Codec::Tiff,
        Codec::Jpeg2000,
        Codec::Fbzc,
        Codec::Raw,
        Codec::Npy,
        Codec::H264,
        Codec::Hevc,
        Codec::Flac,
        Codec::Wav,
        Codec::Aac,
        Codec::Utf8,
        Codec::ShuffleZstd,
        Codec::Volume,
        Codec::Zarr,
        Codec::Images,
    ];

    /// The wire name, as a manifest records it (`"raw"`, `"npy"`, ...).
    pub fn name(self) -> &'static str {
        match self {
            Codec::Opaque => "opaque",
            Codec::Auto => "auto",
            Codec::Jpeg => "jpeg",
            Codec::Png => "png",
            Codec::Webp => "webp",
            Codec::Avif => "avif",
            Codec::Tiff => "tiff",
            Codec::Jpeg2000 => "jpeg2000",
            Codec::Fbzc => "fbzc",
            Codec::Raw => "raw",
            Codec::Npy => "npy",
            Codec::H264 => "h264",
            Codec::Hevc => "hevc",
            Codec::Flac => "flac",
            Codec::Wav => "wav",
            Codec::Aac => "aac",
            Codec::Utf8 => "utf8",
            Codec::ShuffleZstd => "shuffle-zstd",
            Codec::Volume => "volume",
            Codec::Zarr => "zarr",
            Codec::Images => "images",
        }
    }

    /// The codec of wire name `name`.
    pub fn parse(name: &str) -> Option<Codec> {
        Codec::ALL.into_iter().find(|c| c.name() == name)
    }
}

/// What a blob column holds, as its dataset's manifest records it: Python's `forebay.kinds.Kind` without the role.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Kind {
    pub codec: Codec,
    /// A raw tensor's element type, by NumPy name (`"float32"`); `None`: variable or decoded.
    pub dtype: Option<String>,
    /// A raw tensor's shape; an axis is `None` when each row has its own length there (the first: ragged rows;
    /// another: the writer records each row's lengths beside it). `None`: variable or decoded.
    pub shape: Option<Vec<Option<usize>>>,
}

impl Kind {
    /// The kind of `column`.
    pub fn new(
        _column: &str,
        codec: Codec,
        dtype: Option<String>,
        shape: Option<Vec<Option<usize>>>,
    ) -> Result<Kind, String> {
        Ok(Kind {
            codec,
            dtype,
            shape,
        })
    }
}

/// A kind's shape as Python writes it: `(None, 16)`.
pub fn shape_text(s: &[Option<usize>]) -> String {
    let parts: Vec<String> = s
        .iter()
        .map(|d| d.map_or_else(|| "None".to_string(), |d| d.to_string()))
        .collect();
    match parts.len() {
        1 => format!("({},)", parts[0]),
        _ => format!("({})", parts.join(", ")),
    }
}

/// The shape of one sample of an output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Shape {
    /// Every sample has this shape: the output is `(B, *dims)`.
    Fixed(Vec<usize>),
    /// Each sample has its own number of rows of this shape: the output is the rows of every sample,
    /// `(rows, *row)`, with offsets and lengths beside it.
    Ragged(Vec<usize>),
}

/// One output of a decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Output {
    /// Its batch key.
    pub name: String,
    pub dtype: DType,
    pub shape: Shape,
    /// Whether a sample can be null ([`Slots::set_null`]): the batch then carries a bool mask, True at each null.
    /// A null sample's values are zero (a ragged one has no rows).
    pub nullable: bool,
}

impl Output {
    /// An output of shape `dims` per sample.
    pub fn fixed(name: impl Into<String>, dtype: DType, dims: &[usize]) -> Self {
        Output {
            name: name.into(),
            dtype,
            shape: Shape::Fixed(dims.to_vec()),
            nullable: false,
        }
    }

    /// An output of a variable number of rows of shape `row` per sample.
    pub fn ragged(name: impl Into<String>, dtype: DType, row: &[usize]) -> Self {
        Output {
            name: name.into(),
            dtype,
            shape: Shape::Ragged(row.to_vec()),
            nullable: false,
        }
    }

    /// This output, with null samples.
    pub fn nullable(mut self) -> Self {
        self.nullable = true;
        self
    }

    /// Elements per sample (fixed) or per row (ragged).
    pub fn elements(&self) -> usize {
        match &self.shape {
            Shape::Fixed(d) | Shape::Ragged(d) => d.iter().product(),
        }
    }

    pub fn is_ragged(&self) -> bool {
        matches!(self.shape, Shape::Ragged(_))
    }
}

/// An option value of a decoder's spec.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Value {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Ints(Vec<i64>),
}

/// What a pipeline asks a decoder for: its blob column, its options and the column's kind. The spec decides the
/// data, so a decoder keeps every choice that changes its output here; speed knobs belong to the engine's tuning.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Spec {
    pub column: String,
    pub options: BTreeMap<String, Value>,
    /// The column's kind as the dataset's manifest records it (the engine fills it in before it opens the
    /// decoder); `None` when the manifest records none.
    pub kind: Option<Kind>,
}

impl Spec {
    pub fn new(column: impl Into<String>) -> Self {
        Spec {
            column: column.into(),
            options: BTreeMap::new(),
            kind: None,
        }
    }

    /// This spec with the column's kind.
    pub fn with_kind(mut self, kind: Option<Kind>) -> Self {
        self.kind = kind;
        self
    }

    /// This spec with option `key` set.
    pub fn with(mut self, key: &str, v: Value) -> Self {
        self.options.insert(key.to_string(), v);
        self
    }

    /// An error unless every option is one of `known`.
    pub fn only(&self, known: &[&str]) -> Result<(), String> {
        match self.options.keys().find(|k| !known.contains(&k.as_str())) {
            Some(k) => Err(format!("unknown option {k:?} (options: {known:?})")),
            None => Ok(()),
        }
    }

    fn get<T>(
        &self,
        key: &str,
        default: T,
        what: &str,
        f: impl Fn(&Value) -> Option<T>,
    ) -> Result<T, String> {
        match self.options.get(key) {
            None => Ok(default),
            Some(v) => f(v).ok_or_else(|| format!("option {key:?}: {v:?} is not {what}")),
        }
    }

    pub fn bool(&self, key: &str, default: bool) -> Result<bool, String> {
        self.get(key, default, "a bool", |v| match v {
            Value::Bool(b) => Some(*b),
            _ => None,
        })
    }

    pub fn int(&self, key: &str, default: i64) -> Result<i64, String> {
        self.get(key, default, "an integer", |v| match v {
            Value::Int(i) => Some(*i),
            _ => None,
        })
    }

    pub fn str(&self, key: &str, default: &str) -> Result<String, String> {
        self.get(key, default.to_string(), "a string", |v| match v {
            Value::Str(s) => Some(s.clone()),
            _ => None,
        })
    }

    /// Option `key` as a float: a whole number (Python's `1`) is one too.
    pub fn float(&self, key: &str, default: f64) -> Result<f64, String> {
        self.get(key, default, "a number", |v| match v {
            Value::Float(x) => Some(*x),
            Value::Int(i) => Some(*i as f64),
            _ => None,
        })
    }

    pub fn ints(&self, key: &str, default: &[i64]) -> Result<Vec<i64>, String> {
        self.get(key, default.to_vec(), "a list of integers", |v| match v {
            Value::Ints(i) => Some(i.clone()),
            _ => None,
        })
    }
}

/// One item to decode.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Item<'a> {
    /// The item's bytes: the row's value of the decoder's column (empty for a row without one).
    pub bytes: &'a [u8],
    /// The dataset row.
    pub row: u64,
    /// The use's draw key: the only source of randomness a decoder may use, so a sample is the same on any thread,
    /// rank layout or resume.
    pub draw: u64,
    /// The span of its row the sample covers, under `Plan(units=forebay.Spans(seconds=))`: every source of the
    /// sample covers this span, so a decoder of a time-indexed format cuts it. `None` under other units.
    pub span: Option<Span>,
}

impl<'a> Item<'a> {
    pub fn new(bytes: &'a [u8], row: u64, draw: u64) -> Self {
        Item {
            bytes,
            row,
            draw,
            span: None,
        }
    }

    /// This item, covering `span` of its row.
    pub fn with_span(mut self, span: Option<Span>) -> Self {
        self.span = span;
        self
    }
}

/// The part of its row a sample covers, in seconds from the row's start.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Span {
    pub start: f64,
    pub seconds: f64,
}

impl Span {
    pub fn new(start: f64, seconds: f64) -> Self {
        Span { start, seconds }
    }
}

/// Why an item did not decode.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    /// The item is corrupt: the engine replaces its whole example with another example of the batch and counts
    /// it in `batch["failures"]`.
    Corrupt(String),
    /// The decoder cannot go on (a bug, such as asking for a slot of the wrong dtype): the batch fails.
    Fatal(String),
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::Corrupt(m) => write!(f, "corrupt item: {m}"),
            DecodeError::Fatal(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for DecodeError {}

pub type Outcome = Result<(), DecodeError>;

// --8<-- [start:trait]
/// A decoder of one item at a time, on the CPU.
///
/// The engine calls it from several threads at once, so it holds no per-item state. Both methods are pure
/// functions of the item and the spec the decoder was opened with.
pub trait CpuDecoder: Send + Sync {
    /// The outputs, fixed when the decoder is opened: the batch keys, in order.
    fn outputs(&self) -> &[Output];

    /// Set `rows[k]` to the rows the item gives ragged output `k` (`rows` has one entry per output; fixed outputs'
    /// are ignored). Read only what counting needs, and bound the count by the item's bytes: the engine allocates
    /// what it reports. The default reports no rows.
    fn measure(&self, item: &Item<'_>, rows: &mut [usize]) -> Outcome {
        let _ = (item, rows);
        Ok(())
    }

    /// Decode the item into its slots: `out.get::<T>(k)` is output `k`'s slice for this item, zeroed, of
    /// [`Output::elements`] values (fixed) or `rows[k] * elements` values (ragged).
    fn decode(&self, item: &Item<'_>, out: &mut Slots<'_>) -> Outcome;
}
// --8<-- [end:trait]

/// Opens a decoder of type `D` for a spec, or says why the spec is wrong.
pub type Open<D> = fn(&Spec) -> Result<D, String>;

/// A decoder as forebay's build lists it: the name a pipeline asks for, a one-line description and its opener. The
/// opener returns the decoder's own type, so the engine that runs it is compiled for that type: every per-item call
/// is a direct call. Build one with [`Registration::new`].
#[non_exhaustive]
pub struct Registration<D> {
    pub name: &'static str,
    pub about: &'static str,
    pub open: Open<D>,
}

impl<D> Registration<D> {
    pub const fn new(name: &'static str, about: &'static str, open: Open<D>) -> Self {
        Registration { name, about, open }
    }
}

impl<D> Clone for Registration<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D> Copy for Registration<D> {}

impl<D> std::fmt::Debug for Registration<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Registration({:?})", self.name)
    }
}

/// An output's values for a whole batch.
#[derive(Debug)]
pub enum Values {
    U8(Vec<u8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Bool(Vec<bool>),
    /// Values in memory the engine lends ([`Buffers`]), such as a GPU lane's pinned staging.
    Lent(Lent),
}

/// Values of one dtype at the start of a region the engine lends: the region goes back to the engine when the
/// values are dropped.
pub struct Lent {
    dtype: DType,
    len: usize,
    mem: Box<dyn forebay_core::Region>,
}

impl Lent {
    /// `n` zeros of `dtype` at the start of `mem`; `mem` back when it is too small or not aligned for `dtype`.
    pub fn zeros(
        dtype: DType,
        n: usize,
        mem: Box<dyn forebay_core::Region>,
    ) -> Result<Lent, Box<dyn forebay_core::Region>> {
        let fits = n.checked_mul(dtype.size()).is_some_and(|b| b <= mem.len());
        if !fits || !(mem.as_ptr() as usize).is_multiple_of(dtype.size()) {
            return Err(mem);
        }
        let mut l = Lent { dtype, len: n, mem };
        l.bytes_mut().fill(0);
        Ok(l)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the region holds at least len * size bytes (checked when lent) and lives as long as self.
        unsafe { std::slice::from_raw_parts(self.mem.as_ptr(), self.len * self.dtype.size()) }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `bytes`; the region is lent to this value alone.
        unsafe { std::slice::from_raw_parts_mut(self.mem.as_ptr(), self.len * self.dtype.size()) }
    }

    /// The values as one typed slice.
    fn slot(&mut self) -> SlotMut<'_> {
        let (p, n) = (self.mem.as_ptr(), self.len);
        macro_rules! arm {
            ($($v:ident: $t:ty),*) => {
                // SAFETY: the region holds n values of the dtype, aligned for it (checked when lent), zeroed or
                // written through slices of this type only (every bit pattern of the numeric types is a value;
                // bools are written as bools).
                match self.dtype { $(DType::$v => SlotMut::$v(unsafe { std::slice::from_raw_parts_mut(p as *mut $t, n) }),)* }
            };
        }
        arm!(U8: u8, I16: i16, U16: u16, I32: i32, I64: i64, F32: f32, F64: f64, Bool: bool)
    }
}

impl std::fmt::Debug for Lent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Lent({}, {} values, {})",
            self.dtype.name(),
            self.len,
            self.mem.kind()
        )
    }
}

impl Clone for Values {
    /// A copy in host memory (lent values are copied out of the engine's region).
    fn clone(&self) -> Values {
        macro_rules! arm {
            ($($v:ident),*) => {
                match self {
                    $(Values::$v(x) => Values::$v(x.clone()),)*
                    Values::Lent(_) => {
                        let mut v = Values::zeros(self.dtype(), self.len());
                        v.as_bytes_mut().copy_from_slice(self.as_bytes());
                        v
                    }
                }
            };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }
}

impl PartialEq for Values {
    /// The same dtype and values, wherever they live (lent values compare by their bytes).
    fn eq(&self, other: &Values) -> bool {
        macro_rules! arm {
            ($($v:ident),*) => {
                match (self, other) {
                    $((Values::$v(a), Values::$v(b)) => a == b,)*
                    _ => self.dtype() == other.dtype() && self.as_bytes() == other.as_bytes(),
                }
            };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }
}

/// One item's slice of an output.
#[derive(Debug)]
pub enum SlotMut<'a> {
    U8(&'a mut [u8]),
    I16(&'a mut [i16]),
    U16(&'a mut [u16]),
    I32(&'a mut [i32]),
    I64(&'a mut [i64]),
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
    Bool(&'a mut [bool]),
}

macro_rules! each_dtype {
    ($m:ident) => {
        $m!(U8, u8);
        $m!(I16, i16);
        $m!(U16, u16);
        $m!(I32, i32);
        $m!(I64, i64);
        $m!(F32, f32);
        $m!(F64, f64);
        $m!(Bool, bool);
    };
}

mod sealed {
    pub trait Sealed {}
}

/// An element type an output can hold.
pub trait Element: sealed::Sealed + Copy + Default + Send + Sync + 'static {
    const DTYPE: DType;
    #[doc(hidden)]
    fn of(slot: SlotMut<'_>) -> Option<&mut [Self]>;
}

macro_rules! element {
    ($v:ident, $t:ty) => {
        impl sealed::Sealed for $t {}
        impl Element for $t {
            const DTYPE: DType = DType::$v;
            fn of(slot: SlotMut<'_>) -> Option<&mut [Self]> {
                match slot {
                    SlotMut::$v(s) => Some(s),
                    _ => None,
                }
            }
        }
    };
}
each_dtype!(element);

impl Values {
    /// `n` zeros of `dtype`.
    pub fn zeros(dtype: DType, n: usize) -> Values {
        match dtype {
            DType::U8 => Values::U8(vec![0; n]),
            DType::I16 => Values::I16(vec![0; n]),
            DType::U16 => Values::U16(vec![0; n]),
            DType::I32 => Values::I32(vec![0; n]),
            DType::I64 => Values::I64(vec![0; n]),
            DType::F32 => Values::F32(vec![0.0; n]),
            DType::F64 => Values::F64(vec![0.0; n]),
            DType::Bool => Values::Bool(vec![false; n]),
        }
    }

    /// These values' memory as `n` zeros (same dtype): it allocates only when the capacity is short (lent values
    /// then become host values).
    pub fn rezero(&mut self, n: usize) {
        macro_rules! arm {
            ($($v:ident),*) => {
                match self {
                    $(Values::$v(x) => { x.clear(); x.resize(n, Default::default()); })*
                    Values::Lent(l) if n * l.dtype.size() <= l.mem.len() => {
                        l.len = n;
                        l.bytes_mut().fill(0);
                    }
                    Values::Lent(l) => *self = Values::zeros(l.dtype, n),
                }
            };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }

    /// Elements the values hold room for without allocating.
    pub fn capacity(&self) -> usize {
        macro_rules! arm {
            ($($v:ident),*) => {
                match self {
                    $(Values::$v(x) => x.capacity(),)*
                    Values::Lent(l) => l.mem.len() / l.dtype.size(),
                }
            };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }

    pub fn dtype(&self) -> DType {
        macro_rules! arm {
            ($($v:ident),*) => { match self { $(Values::$v(_) => DType::$v,)* Values::Lent(l) => l.dtype } };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }

    /// Elements.
    pub fn len(&self) -> usize {
        macro_rules! arm {
            ($($v:ident),*) => { match self { $(Values::$v(x) => x.len(),)* Values::Lent(l) => l.len } };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the values live in page-locked memory (lent by a GPU lane), which a GPU copies from directly.
    pub fn is_pinned(&self) -> bool {
        matches!(self, Values::Lent(l) if l.mem.is_pinned())
    }

    /// The values' memory, for handing them to another language: `len() * dtype().size()` bytes.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        macro_rules! arm {
            ($($v:ident),*) => {
                match self { $(Values::$v(x) => x.as_mut_ptr() as *mut u8,)* Values::Lent(l) => l.mem.as_ptr() }
            };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }

    /// The values' bytes, little-endian (bools as 0 / 1).
    pub fn as_bytes(&self) -> &[u8] {
        fn of<T>(x: &[T]) -> &[u8] {
            // SAFETY: the element types are plain numbers and bools: no padding, every byte initialised.
            unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), std::mem::size_of_val(x)) }
        }
        macro_rules! arm {
            ($($v:ident),*) => { match self { $(Values::$v(x) => of(x),)* Values::Lent(l) => l.bytes() } };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }

    /// The values' bytes, to write in place. Private: a bool may only be written as 0 or 1, which every caller
    /// does by copying the bytes of other values of the same dtype.
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        fn of<T>(x: &mut [T]) -> &mut [u8] {
            // SAFETY: as in `as_bytes`; callers write valid values of the type.
            unsafe {
                std::slice::from_raw_parts_mut(
                    x.as_mut_ptr().cast::<u8>(),
                    std::mem::size_of_val(x),
                )
            }
        }
        macro_rules! arm {
            ($($v:ident),*) => {
                match self { $(Values::$v(x) => of(x),)* Values::Lent(l) => l.bytes_mut() }
            };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }

    /// The values as a slice of `T`, to write in place (None: they hold another dtype).
    pub fn as_mut<T: Element>(&mut self) -> Option<&mut [T]> {
        T::of(self.slot())
    }

    /// The values as one typed slice.
    fn slot(&mut self) -> SlotMut<'_> {
        macro_rules! arm {
            ($($v:ident),*) => { match self { $(Values::$v(x) => SlotMut::$v(x),)* Values::Lent(l) => l.slot() } };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }

    /// One slot per entry of `lens`, in order, each `lens[i]` elements long (they must sum to at most `len()`).
    fn split(&mut self, lens: &[usize]) -> Vec<SlotMut<'_>> {
        fn cut<'a, T>(
            mut rest: &'a mut [T],
            lens: &[usize],
            f: fn(&'a mut [T]) -> SlotMut<'a>,
        ) -> Vec<SlotMut<'a>> {
            lens.iter()
                .map(|&n| {
                    let (a, b) = std::mem::take(&mut rest).split_at_mut(n);
                    rest = b;
                    f(a)
                })
                .collect()
        }
        macro_rules! arm {
            ($($v:ident),*) => { match self.slot() { $(SlotMut::$v(x) => cut(x, lens, SlotMut::$v),)* } };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }

    /// The elements of `ranges`, concatenated, in values from `buffers`.
    fn gather<B: Buffers + ?Sized>(
        &self,
        ranges: &[std::ops::Range<usize>],
        buffers: &B,
    ) -> Values {
        let size = self.dtype().size();
        let mut out = buffers.zeros(self.dtype(), ranges.iter().map(|r| r.len()).sum());
        let (src, dst) = (self.as_bytes(), out.as_bytes_mut());
        let mut at = 0;
        for r in ranges {
            let n = r.len() * size;
            dst[at..at + n].copy_from_slice(&src[r.start * size..r.end * size]);
            at += n;
        }
        out
    }
}

impl SlotMut<'_> {
    /// The same slice, borrowed for a shorter time.
    fn reborrow(&mut self) -> SlotMut<'_> {
        macro_rules! arm {
            ($($v:ident),*) => { match self { $(SlotMut::$v(x) => SlotMut::$v(&mut **x),)* } };
        }
        arm!(U8, I16, U16, I32, I64, F32, F64, Bool)
    }
}

/// An item's slots, whatever the lifetime of the batch's columns they cut.
trait SlotSource {
    fn slot(&mut self, k: usize) -> SlotMut<'_>;
}

struct Chunk<'g, 'c>(&'g mut [SlotMut<'c>]);

impl SlotSource for Chunk<'_, '_> {
    fn slot(&mut self, k: usize) -> SlotMut<'_> {
        self.0[k].reborrow()
    }
}

/// One item's slots of every output, as [`CpuDecoder::decode`] receives them.
pub struct Slots<'a> {
    outputs: &'a [Output],
    slots: &'a mut (dyn SlotSource + 'a),
    rows: &'a [usize],
    nulls: &'a mut [bool],
}

impl Slots<'_> {
    /// Output `k`'s slice for this item.
    ///
    /// # Errors
    /// [`DecodeError::Fatal`] when output `k` does not exist or its dtype is not `T`.
    pub fn get<T: Element>(&mut self, k: usize) -> Result<&mut [T], DecodeError> {
        let o = self
            .outputs
            .get(k)
            .ok_or_else(|| DecodeError::Fatal(format!("no output {k}")))?;
        let name = &o.name;
        T::of(self.slots.slot(k)).ok_or_else(|| {
            DecodeError::Fatal(format!(
                "output {name:?} holds {}, not {}",
                o.dtype.name(),
                T::DTYPE.name()
            ))
        })
    }

    /// The rows of ragged output `k` for this item, as measured (1 for a fixed output).
    pub fn rows(&self, k: usize) -> usize {
        match self.outputs.get(k) {
            Some(o) if o.is_ragged() => self.rows[k],
            _ => 1,
        }
    }

    /// Mark this item's sample of output `k` null (its output must be declared nullable).
    ///
    /// # Errors
    /// [`DecodeError::Fatal`] when output `k` is not nullable.
    pub fn set_null(&mut self, k: usize) -> Outcome {
        match self.outputs.get(k) {
            Some(o) if o.nullable => {
                self.nulls[k] = true;
                Ok(())
            }
            _ => Err(DecodeError::Fatal(format!(
                "output {k} is not declared nullable"
            ))),
        }
    }
}

/// One output of a decoded batch.
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    /// Fixed: `(B, *dims)`; ragged: the rows of every sample, `(sum(rows), *row)`.
    pub values: Values,
    /// The rows of each sample (ragged outputs; empty for fixed ones).
    pub rows: Vec<usize>,
    /// True at each null sample (nullable outputs; empty for others).
    pub nulls: Vec<bool>,
}

impl Column {
    /// Each sample's offsets into the rows: `B + 1` values from 0 (ragged outputs).
    pub fn offsets(&self) -> Vec<i64> {
        let mut o = Vec::with_capacity(self.rows.len() + 1);
        let mut at = 0i64;
        o.push(0);
        for &r in &self.rows {
            at += r as i64;
            o.push(at);
        }
        o
    }
}

/// A decoded batch: one column per output, and which items failed.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    pub columns: Vec<Column>,
    /// Why each item failed (`None`: it decoded).
    pub failed: Vec<Option<String>>,
}

impl Decoded {
    /// Give every failed item no rows, zero values and no null (after [`decode_items`]; [`decode_batch`] does it).
    /// An output that loses rows is copied into values from `buffers`.
    pub fn clear_failed<B: Buffers + ?Sized>(&mut self, outputs: &[Output], buffers: &B) {
        if self.failed.iter().all(Option::is_none) {
            return;
        }
        let fail: Vec<bool> = self.failures();
        let n = fail.len();
        for (c, o) in self.columns.iter_mut().zip(outputs) {
            let e = o.elements();
            if o.is_ragged() {
                // (a failed item's rows go, unless it measured none)
                if fail.iter().zip(&c.rows).any(|(&f, &r)| f && r > 0) {
                    let off = c.offsets();
                    let ranges: Vec<_> = (0..n)
                        .filter(|&i| !fail[i])
                        .map(|i| off[i] as usize * e..off[i + 1] as usize * e)
                        .collect();
                    c.values = c.values.gather(&ranges, buffers);
                }
                for (r, &f) in c.rows.iter_mut().zip(&fail) {
                    if f {
                        *r = 0;
                    }
                }
            } else {
                let z = Values::zeros(o.dtype, e);
                for (i, _) in fail.iter().enumerate().filter(|(_, f)| **f) {
                    c.values.overwrite(i * e, &z);
                }
            }
            for (nl, &f) in c.nulls.iter_mut().zip(&fail) {
                if f {
                    *nl = false;
                }
            }
        }
    }

    /// Items that failed.
    pub fn failures(&self) -> Vec<bool> {
        self.failed.iter().map(Option::is_some).collect()
    }

    /// Make slot `i` of every output a copy of slot `src[i]` (a failed example replaced by another, whole), in
    /// values from `buffers`.
    pub fn substitute<B: Buffers + ?Sized>(
        &mut self,
        outputs: &[Output],
        src: &[usize],
        buffers: &B,
    ) {
        for (c, o) in self.columns.iter_mut().zip(outputs) {
            if !c.nulls.is_empty() {
                c.nulls = src.iter().map(|&j| c.nulls[j]).collect();
            }
            let e = o.elements();
            if o.is_ragged() {
                let off = c.offsets();
                let ranges: Vec<_> = src
                    .iter()
                    .map(|&j| off[j] as usize * e..off[j + 1] as usize * e)
                    .collect();
                c.values = c.values.gather(&ranges, buffers);
                c.rows = src.iter().map(|&j| c.rows[j]).collect();
            } else {
                let ranges: Vec<_> = src.iter().map(|&j| j * e..(j + 1) * e).collect();
                c.values = c.values.gather(&ranges, buffers);
            }
        }
    }
}

/// How [`decode_batch`] spreads a batch's items over threads.
pub trait Parallel: Sync {
    /// Call `f(i, &mut work[i])` for every element of `work`, on any threads; return when every call has.
    fn for_each<T: Send, F: Fn(usize, &mut T) + Sync>(&self, work: &mut [T], f: F);
}

/// Every item on the calling thread.
pub struct Sequential;

impl Parallel for Sequential {
    fn for_each<T: Send, F: Fn(usize, &mut T) + Sync>(&self, work: &mut [T], f: F) {
        work.iter_mut().enumerate().for_each(|(i, w)| f(i, w));
    }
}

/// Where a batch step takes the values of its outputs: `n` zeros of a dtype, from a new allocation ([`Fresh`]), a
/// buffer an earlier batch gave back, or memory the engine lends ([`Values::Lent`]: a GPU lane's pinned staging,
/// which its upload copies from directly).
pub trait Buffers: Sync {
    fn zeros(&self, dtype: DType, n: usize) -> Values;
}

/// Every output's values newly allocated.
pub struct Fresh;

impl Buffers for Fresh {
    fn zeros(&self, dtype: DType, n: usize) -> Values {
        Values::zeros(dtype, n)
    }
}

/// What an item's call reports: nothing, a corrupt item (replaced) or a fatal error (the batch fails).
fn noted(e: DecodeError, failed: &mut Option<String>, fatal: &mut Option<String>) {
    match e {
        DecodeError::Corrupt(m) => *failed = Some(m),
        DecodeError::Fatal(m) => *fatal = Some(m),
    }
}

/// A decoder's step on one item, its panic a corrupt item.
fn caught(f: impl FnOnce() -> Outcome) -> Outcome {
    forebay_core::caught(f).unwrap_or_else(|m| Err(DecodeError::Corrupt(m)))
}

/// Decode a batch: measure every item, allocate each output once, decode each item into its slots.
///
/// `items[i]` is `None` for an item whose bytes could not be read; it fails like a corrupt one. A failed item's
/// slots stay zero and it has no rows: the caller replaces it ([`Decoded::substitute`]).
///
/// `D` and `P` are type parameters, so each decoder's batch step is compiled for it: every per-item call is direct.
///
/// # Errors
/// A [`DecodeError::Fatal`] of an item (the first by position).
pub fn decode_batch<D: CpuDecoder + ?Sized, P: Parallel>(
    dec: &D,
    items: &[Option<Item<'_>>],
    par: &P,
) -> Result<Decoded, String> {
    let mut d = decode_items(dec, items, par)?;
    d.clear_failed(dec.outputs(), &Fresh);
    Ok(d)
}

/// [`decode_batch`], but a failed item keeps the rows it measured and whatever it wrote: for a caller that replaces
/// every failed item ([`Decoded::substitute`] from items that decoded), which then copies the outputs once. Any other
/// caller clears the failed items first ([`Decoded::clear_failed`]).
///
/// # Errors
/// A [`DecodeError::Fatal`] of an item (the first by position).
pub fn decode_items<D: CpuDecoder + ?Sized, P: Parallel>(
    dec: &D,
    items: &[Option<Item<'_>>],
    par: &P,
) -> Result<Decoded, String> {
    decode_items_in(dec, items, par, &Fresh)
}

/// [`decode_items`], each output's values taken from `buffers` (zeroed).
///
/// # Errors
/// A [`DecodeError::Fatal`] of an item (the first by position).
pub fn decode_items_in<D: CpuDecoder + ?Sized, P: Parallel, B: Buffers + ?Sized>(
    dec: &D,
    items: &[Option<Item<'_>>],
    par: &P,
    buffers: &B,
) -> Result<Decoded, String> {
    let outs = dec.outputs();
    let (n, k) = (items.len(), outs.len());
    if k == 0 {
        return Err("the decoder declares no outputs".into());
    }
    let mut failed: Vec<Option<String>> = vec![None; n];
    let mut fatal: Vec<Option<String>> = vec![None; n];
    let first_fatal = |fatal: &mut Vec<Option<String>>| fatal.iter_mut().find_map(Option::take);
    // Rows of each (item, output), item-major, measured on the threads.
    let mut flat = vec![0usize; n * k];
    {
        let mut work: Vec<(&mut [usize], &mut Option<String>, &mut Option<String>)> = flat
            .chunks_mut(k)
            .zip(failed.iter_mut().zip(fatal.iter_mut()))
            .map(|(r, (f, x))| (r, f, x))
            .collect();
        par.for_each(&mut work, |i, (r, f, x)| match &items[i] {
            None => **f = Some("unreadable".into()),
            Some(it) => {
                if let Err(e) = caught(|| dec.measure(it, r)) {
                    r.fill(0);
                    noted(e, f, x);
                }
            }
        });
    }
    if let Some(m) = first_fatal(&mut fatal) {
        return Err(m);
    }
    let rows: Vec<&[usize]> = flat.chunks(k).collect();
    let mut columns: Vec<Column> = outs
        .iter()
        .enumerate()
        .map(|(j, o)| {
            let e = o.elements();
            let (len, rws) = if o.is_ragged() {
                let rws: Vec<usize> = rows.iter().map(|r| r[j]).collect();
                (rws.iter().sum::<usize>() * e, rws)
            } else {
                (n * e, vec![])
            };
            Column {
                values: buffers.zeros(o.dtype, len),
                rows: rws,
                nulls: if o.nullable { vec![false; n] } else { vec![] },
            }
        })
        .collect();
    let mut nulls = vec![false; n * k];
    {
        // Every item's slots, item-major: item i's are slots[i * k..(i + 1) * k].
        let mut per: Vec<Vec<SlotMut<'_>>> = columns
            .iter_mut()
            .zip(outs)
            .map(|(c, o)| {
                let e = o.elements();
                let lens: Vec<usize> = if o.is_ragged() {
                    c.rows.iter().map(|r| r * e).collect()
                } else {
                    vec![e; n]
                };
                c.values.split(&lens)
            })
            .collect();
        let mut slots: Vec<SlotMut<'_>> = Vec::with_capacity(n * k);
        let mut its: Vec<_> = per.iter_mut().map(|v| v.drain(..)).collect();
        for _ in 0..n {
            for it in its.iter_mut() {
                slots.push(it.next().expect("one slot per item"));
            }
        }
        drop(its);
        type Work<'w, 'c> = (
            &'w mut [SlotMut<'c>],
            &'w mut [bool],
            &'w mut Option<String>,
            &'w mut Option<String>,
        );
        let mut work: Vec<Work<'_, '_>> = slots
            .chunks_mut(k)
            .zip(nulls.chunks_mut(k))
            .zip(failed.iter_mut().zip(fatal.iter_mut()))
            .map(|((s, nl), (f, x))| (s, nl, f, x))
            .collect();
        par.for_each(&mut work, |i, (s, nl, f, x)| {
            let Some(it) = &items[i] else { return };
            if f.is_some() {
                return;
            }
            let mut chunk = Chunk(s);
            let mut out = Slots {
                outputs: outs,
                slots: &mut chunk,
                rows: rows[i],
                nulls: nl,
            };
            if let Err(e) = caught(|| dec.decode(it, &mut out)) {
                noted(e, f, x);
            }
        });
    }
    if let Some(m) = first_fatal(&mut fatal) {
        return Err(m);
    }
    for (j, c) in columns.iter_mut().enumerate() {
        if !c.nulls.is_empty() {
            for i in 0..n {
                c.nulls[i] = nulls[i * k + j];
            }
        }
    }
    Ok(Decoded { columns, failed })
}

impl Values {
    /// Overwrite the elements from `at` with `v`'s (same dtype).
    fn overwrite(&mut self, at: usize, v: &Values) {
        debug_assert_eq!(self.dtype(), v.dtype(), "overwrite: dtypes differ");
        let size = self.dtype().size();
        let src = v.as_bytes();
        self.as_bytes_mut()[at * size..at * size + src.len()].copy_from_slice(src);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A test decoder: an item is `count` (one byte) then `count` little-endian u16s; output 0 is ragged u16 rows,
    /// output 1 the count as one i64, nullable: an empty item is null. A first byte of 255 is corrupt; one of 254
    /// measures one row and fails after writing it, and one of 253 or 252 panics when measured or decoded.
    struct Toy(Vec<Output>);

    impl Toy {
        fn new() -> Self {
            Toy(vec![
                Output::ragged("v", DType::U16, &[]),
                Output::fixed("n", DType::I64, &[1]).nullable(),
            ])
        }
    }

    impl CpuDecoder for Toy {
        fn outputs(&self) -> &[Output] {
            &self.0
        }

        fn measure(&self, item: &Item<'_>, rows: &mut [usize]) -> Outcome {
            match item.bytes.first() {
                None => Ok(()),
                Some(255) => Err(DecodeError::Corrupt("255".into())),
                Some(253) => panic!("measured 253"),
                Some(254 | 252) => {
                    rows[0] = 1;
                    Ok(())
                }
                Some(&c) if 1 + 2 * c as usize > item.bytes.len() => {
                    Err(DecodeError::Corrupt("short".into()))
                }
                Some(&c) => {
                    rows[0] = c as usize;
                    Ok(())
                }
            }
        }

        fn decode(&self, item: &Item<'_>, out: &mut Slots<'_>) -> Outcome {
            if item.bytes.is_empty() {
                return out.set_null(1);
            }
            let v = out.get::<u16>(0)?;
            assert_ne!(item.bytes[0], 252, "decoded 252");
            if item.bytes[0] == 254 {
                v[0] = 7;
                return Err(DecodeError::Corrupt("254, after writing".into()));
            }
            for (i, x) in v.iter_mut().enumerate() {
                *x = u16::from_le_bytes([item.bytes[1 + 2 * i], item.bytes[2 + 2 * i]]);
            }
            out.get::<i64>(1)?[0] = v.len() as i64;
            Ok(())
        }
    }

    fn enc(v: &[u16]) -> Vec<u8> {
        let mut b = vec![v.len() as u8];
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    fn items(bufs: &[Vec<u8>]) -> Vec<Option<Item<'_>>> {
        bufs.iter()
            .enumerate()
            .map(|(i, b)| Some(Item::new(b, i as u64, 0)))
            .collect()
    }

    #[test]
    fn ragged_rows_are_placed_end_to_end_with_offsets() {
        let bufs = vec![enc(&[1, 2, 3]), enc(&[]), enc(&[7]), vec![]];
        let d = decode_batch(&Toy::new(), &items(&bufs), &Sequential).unwrap();
        assert_eq!(d.columns[0].values, Values::U16(vec![1, 2, 3, 7]));
        assert_eq!(d.columns[0].rows, vec![3, 0, 1, 0]);
        assert_eq!(d.columns[0].offsets(), vec![0, 3, 3, 4, 4]);
        assert_eq!(d.columns[1].values, Values::I64(vec![3, 0, 1, 0]));
        assert_eq!(d.columns[1].nulls, vec![false, false, false, true]);
        assert!(d.failed.iter().all(Option::is_none));
    }

    #[test]
    fn a_failed_item_has_no_rows_and_substitution_copies_whole_examples() {
        let mut bad = enc(&[5, 6]);
        bad.truncate(3); // (claims two values, holds one)
        let bufs = vec![enc(&[1, 2]), bad, vec![255], enc(&[9])];
        let mut its = items(&bufs);
        its.push(None);
        let mut d = decode_batch(&Toy::new(), &its, &Sequential).unwrap();
        assert_eq!(
            d.failures(),
            vec![false, true, true, false, true],
            "{:?}",
            d.failed
        );
        assert_eq!(d.columns[0].values, Values::U16(vec![1, 2, 9]));
        assert_eq!(d.columns[0].rows, vec![2, 0, 0, 1, 0]);
        let outs = Toy::new().0;
        d.substitute(&outs, &[0, 3, 3, 3, 0], &Fresh);
        assert_eq!(d.columns[0].values, Values::U16(vec![1, 2, 9, 9, 9, 1, 2]));
        assert_eq!(d.columns[0].offsets(), vec![0, 2, 3, 4, 5, 7]);
        assert_eq!(d.columns[1].values, Values::I64(vec![2, 1, 1, 1, 2]));
    }

    #[test]
    fn a_panic_fails_its_item_alone() {
        let bufs = vec![enc(&[1, 2]), vec![253], vec![252], enc(&[9])];
        let d = decode_batch(&Toy::new(), &items(&bufs), &Sequential).unwrap();
        assert_eq!(d.failures(), vec![false, true, true, false]);
        assert_eq!(d.columns[0].values, Values::U16(vec![1, 2, 9]));
        let why = d.failed[1].as_deref().unwrap();
        assert!(why.contains("measured 253"), "{why}");
        assert!(d.failed[2].as_deref().unwrap().contains("decoded 252"));
    }

    /// Every output's values in a region of their own (as a GPU lane lends its pinned staging).
    struct Lending;

    impl Buffers for Lending {
        fn zeros(&self, dtype: DType, n: usize) -> Values {
            let mem = Box::new(forebay_core::HeapRegion::new(n * dtype.size()));
            Values::Lent(Lent::zeros(dtype, n, mem).ok().unwrap())
        }
    }

    #[test]
    fn values_in_lent_memory_equal_values_on_the_heap() {
        let bufs = vec![enc(&[1, 2]), vec![254], enc(&[9]), vec![], vec![255]];
        let outs = Toy::new().0;
        let src = [0, 2, 2, 3, 0];
        let mut heap = decode_items(&Toy::new(), &items(&bufs), &Sequential).unwrap();
        let mut lent = decode_items_in(&Toy::new(), &items(&bufs), &Sequential, &Lending).unwrap();
        assert!(matches!(lent.columns[0].values, Values::Lent(_)));
        assert_eq!(lent, heap);
        let mut cleared = lent.clone();
        cleared.clear_failed(&outs, &Lending);
        assert_eq!(
            cleared,
            decode_batch(&Toy::new(), &items(&bufs), &Sequential).unwrap()
        );
        lent.substitute(&outs, &src, &Lending);
        heap.substitute(&outs, &src, &Fresh);
        assert!(matches!(lent.columns[0].values, Values::Lent(_)));
        assert_eq!(lent.columns, heap.columns);
        assert_eq!(
            lent.columns[0].values.as_bytes(),
            heap.columns[0].values.as_bytes()
        );
        // (a copy lives on the heap)
        assert!(matches!(lent.clone().columns[0].values, Values::U16(_)));
    }

    #[test]
    fn lent_memory_too_small_is_refused_and_outgrown_values_move_to_the_heap() {
        let mem = Box::new(forebay_core::HeapRegion::new(4096));
        let Err(mem) = Lent::zeros(DType::F64, 513, mem) else {
            panic!("513 f64 fit in 4096 bytes")
        };
        let mut v = Values::Lent(Lent::zeros(DType::F64, 512, mem).ok().unwrap());
        assert_eq!(v.capacity(), 512);
        v.rezero(600);
        assert!(matches!(v, Values::F64(ref x) if x.len() == 600));
    }

    #[test]
    fn a_replacement_from_the_unsettled_batch_equals_one_from_the_cleared_batch() {
        let bufs = vec![enc(&[1, 2]), vec![254], enc(&[9]), vec![], vec![255]];
        let outs = Toy::new().0;
        let src = [0, 2, 2, 3, 0];
        let mut cleared = decode_batch(&Toy::new(), &items(&bufs), &Sequential).unwrap();
        let mut raw = decode_items(&Toy::new(), &items(&bufs), &Sequential).unwrap();
        assert_eq!(raw.columns[0].rows, vec![2, 1, 1, 0, 0]);
        assert_eq!(cleared.columns[0].values, Values::U16(vec![1, 2, 9]));
        cleared.substitute(&outs, &src, &Fresh);
        raw.substitute(&outs, &src, &Fresh);
        assert_eq!(raw.columns, cleared.columns);
        let mut again = decode_items(&Toy::new(), &items(&bufs), &Sequential).unwrap();
        again.clear_failed(&outs, &Fresh);
        assert_eq!(
            again,
            decode_batch(&Toy::new(), &items(&bufs), &Sequential).unwrap()
        );
    }

    struct Wrong(Vec<Output>);

    impl CpuDecoder for Wrong {
        fn outputs(&self) -> &[Output] {
            &self.0
        }
        fn decode(&self, _: &Item<'_>, out: &mut Slots<'_>) -> Outcome {
            out.get::<f32>(0)?;
            Ok(())
        }
    }

    #[test]
    fn a_slot_of_the_wrong_dtype_fails_the_batch() {
        let w = Wrong(vec![Output::fixed("x", DType::I32, &[2])]);
        let bufs = vec![vec![0u8]];
        let e = decode_batch(&w, &items(&bufs), &Sequential).unwrap_err();
        assert!(e.contains("holds int32, not float32"), "{e}");
    }

    #[test]
    fn spec_options_are_typed_and_checked() {
        let s = Spec::new("c")
            .with("on", Value::Bool(true))
            .with("dims", Value::Ints(vec![2, 3]));
        assert_eq!(s.bool("on", false), Ok(true));
        assert_eq!(s.bool("off", false), Ok(false));
        assert_eq!(s.ints("dims", &[]), Ok(vec![2, 3]));
        assert!(s.int("on", 0).unwrap_err().contains("not an integer"));
        assert!(
            s.only(&["on"])
                .unwrap_err()
                .contains("unknown option \"dims\"")
        );
        assert_eq!(DType::parse("float32"), Some(DType::F32));
        assert_eq!(DType::parse("f32"), None);
    }

    #[test]
    fn a_kind_varies_on_any_axis() {
        for c in Codec::ALL {
            assert_eq!(Codec::parse(c.name()), Some(c));
        }
        assert_eq!(Codec::parse("NPY"), None);
        let k = Kind::new(
            "emb",
            Codec::Raw,
            Some("float32".into()),
            Some(vec![None, Some(16)]),
        )
        .unwrap();
        assert_eq!(k.shape, Some(vec![None, Some(16)]));
        assert!(Kind::new("x", Codec::Raw, None, Some(vec![Some(4), Some(2)])).is_ok());
        let k = Kind::new("lat", Codec::Raw, None, Some(vec![Some(16), None, None])).unwrap();
        assert_eq!(shape_text(k.shape.as_deref().unwrap()), "(16, None, None)");
        assert_eq!(shape_text(&[None]), "(None,)");
    }
}

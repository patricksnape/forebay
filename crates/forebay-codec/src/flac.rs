//! Native FLAC (RFC 9639) to interleaved f32, a whole file at a time.
//!
//! [`decode`] takes the files encoders write: one stream of up to 24 bits a sample, intact from its first frame to
//! the end of the file. It returns `None` for anything else (tags around the stream, a frame whose checksum is wrong,
//! a format that changes midway), and [`crate::audio::decode_file`] then decodes the file with Symphonia, and
//! refuses it when some of its audio is missing.
use crate::audio::Audio;

/// The most channels a FLAC stream has.
const CHANNELS: usize = 8;

/// CRC-16 (polynomial 0x8005, most significant bit first) of a byte followed by 0 to 7 zero bytes.
const CRC16: [[u16; 256]; 8] = {
    let mut t = [[0u16; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u16) << 8;
        let mut b = 0;
        while b < 8 {
            c = if c & 0x8000 != 0 {
                (c << 1) ^ 0x8005
            } else {
                c << 1
            };
            b += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut i = 0;
        while i < 256 {
            let c = t[k - 1][i];
            t[k][i] = (c << 8) ^ t[0][(c >> 8) as usize];
            i += 1;
        }
        k += 1;
    }
    t
};

fn crc16(bytes: &[u8]) -> u16 {
    let (eights, rest) = bytes.as_chunks::<8>();
    let mut c = 0u16;
    for e in eights {
        let [a, b] = c.to_be_bytes();
        c = CRC16[7][(e[0] ^ a) as usize]
            ^ CRC16[6][(e[1] ^ b) as usize]
            ^ CRC16[5][e[2] as usize]
            ^ CRC16[4][e[3] as usize]
            ^ CRC16[3][e[4] as usize]
            ^ CRC16[2][e[5] as usize]
            ^ CRC16[1][e[6] as usize]
            ^ CRC16[0][e[7] as usize];
    }
    for &b in rest {
        c = (c << 8) ^ CRC16[0][((c >> 8) as u8 ^ b) as usize];
    }
    c
}

/// Bits of `bytes`, most significant first. Past the end it reads zeros: [`Bits::past_end`] tells.
struct Bits<'a> {
    bytes: &'a [u8],
    /// The next bits, from the most significant down: `held` of them (the ones below are not all counted).
    next: u64,
    held: u32,
    /// The first byte not counted in `held`.
    at: usize,
}

impl<'a> Bits<'a> {
    fn new(bytes: &'a [u8], at: usize) -> Self {
        Bits {
            bytes,
            next: 0,
            held: 0,
            at,
        }
    }

    /// At least 56 bits held.
    #[inline(always)]
    fn fill(&mut self) {
        let word = match self.bytes.get(self.at..self.at + 8) {
            Some(b) => u64::from_be_bytes(b.try_into().unwrap()),
            None => self.last(),
        };
        self.next |= word >> self.held;
        self.at += (63 - self.held as usize) >> 3;
        self.held |= 56;
    }

    #[cold]
    fn last(&self) -> u64 {
        let mut b = [0u8; 8];
        let rest = self.bytes.get(self.at..).unwrap_or(&[]);
        b[..rest.len()].copy_from_slice(rest);
        u64::from_be_bytes(b)
    }

    #[inline(always)]
    fn skip(&mut self, n: u32) {
        self.next <<= n;
        self.held -= n;
    }

    /// `n` bits (0 to 32).
    #[inline(always)]
    fn take(&mut self, n: u32) -> u32 {
        self.fill();
        let v = ((self.next >> 1) >> (63 - n)) as u32;
        self.skip(n);
        v
    }

    /// `n` bits (1 to 32) as a two's complement number.
    #[inline(always)]
    fn signed(&mut self, n: u32) -> i32 {
        self.fill();
        let v = ((self.next as i64) >> (64 - n)) as i32;
        self.skip(n);
        v
    }

    /// The zeros before the next one bit, both read. `None` past the end.
    #[inline(always)]
    fn unary(&mut self) -> Option<u32> {
        let mut n = 0;
        loop {
            self.fill();
            let z = self.next.leading_zeros();
            if z < self.held {
                self.skip(z + 1);
                return Some(n + z);
            }
            n += self.held;
            self.next = 0;
            self.held = 0;
            if self.at > self.bytes.len() {
                return None;
            }
        }
    }

    /// The bits read so far, from the start of `bytes`.
    fn position(&self) -> usize {
        8 * self.at - self.held as usize
    }

    fn past_end(&self) -> bool {
        self.position() > 8 * self.bytes.len()
    }
}

struct Info {
    block_max: usize,
    rate: u32,
    channels: usize,
    bits: u32,
    /// Samples per channel (0: not known).
    total: u64,
}

/// The stream's description, and where its first frame starts.
fn header(bytes: &[u8]) -> Option<(Info, usize)> {
    if bytes.get(..4)? != b"fLaC" {
        return None;
    }
    let mut info = None;
    let mut at = 4;
    loop {
        let h = bytes.get(at..at + 4)?;
        let len = u32::from_be_bytes([0, h[1], h[2], h[3]]) as usize;
        let body = bytes.get(at + 4..at + 4 + len)?;
        if h[0] & 0x7f == 0 {
            let x = u64::from_be_bytes(body.get(10..18)?.try_into().unwrap());
            info = Some(Info {
                block_max: u16::from_be_bytes([body[2], body[3]]) as usize,
                rate: (x >> 44) as u32,
                channels: (x >> 41 & 7) as usize + 1,
                bits: (x >> 36 & 31) as u32 + 1,
                total: x & ((1 << 36) - 1),
            });
        }
        at += 4 + len;
        if h[0] & 0x80 != 0 {
            return Some((info?, at));
        }
    }
}

/// Undo the prediction of `x[N..]`, which holds the residual: each sample is its residual plus the last `N` samples'
/// product with `coefs` (the oldest first), shifted right. `$sum` holds the products' sum.
macro_rules! predict {
    ($name:ident, $sum:ty) => {
        #[inline(always)]
        fn $name<const N: usize>(x: &mut [i32], coefs: &[i32], shift: u32) {
            let coefs: &[i32; N] = coefs.try_into().unwrap();
            let mut past: [$sum; N] = std::array::from_fn(|i| x[i] as $sum);
            for r in &mut x[N..] {
                let mut sum: $sum = 0;
                for (&c, &p) in coefs.iter().zip(&past) {
                    sum = sum.wrapping_add((c as $sum).wrapping_mul(p));
                }
                *r = r.wrapping_add((sum >> shift) as i32);
                past.copy_within(1.., 0);
                past[N - 1] = *r as $sum;
            }
        }
    };
}
predict!(predict32, i32);
predict!(predict64, i64);

fn linear(x: &mut [i32], coefs: &[i32], shift: u32, wide: bool) {
    macro_rules! by_order {
        ($($n:literal)*) => {
            match (coefs.len(), wide) {
                $(($n, false) => predict32::<$n>(x, coefs, shift),
                  ($n, true) => predict64::<$n>(x, coefs, shift),)*
                _ => unreachable!("orders are 1 to 32"),
            }
        };
    }
    by_order!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32)
}

/// The residual of a block into `x[order..]`.
fn residual(b: &mut Bits, x: &mut [i32], order: usize) -> Option<()> {
    let (width, escape) = match b.take(2) {
        0 => (4, 15),
        1 => (5, 31),
        _ => return None,
    };
    let partitions = 1usize << b.take(4);
    let each = x.len() / partitions;
    if !x.len().is_multiple_of(partitions) || each < order {
        return None;
    }
    let mut from = order;
    for p in 1..=partitions {
        let part = &mut x[from..p * each];
        from = p * each;
        let k = b.take(width);
        if k == escape {
            match b.take(5) {
                0 => part.fill(0),
                n => part.iter_mut().for_each(|r| *r = b.signed(n)),
            }
            continue;
        }
        for r in part {
            b.fill();
            let z = b.next.leading_zeros();
            let u = if z + 1 + k <= 56 {
                let low = (b.next << z << 1 >> 1) >> (63 - k);
                b.skip(z + 1 + k);
                (z as u64) << k | low
            } else {
                (b.unary()? as u64) << k | b.take(k) as u64
            };
            let u = u32::try_from(u).ok()?;
            *r = (u >> 1) as i32 ^ -((u & 1) as i32);
        }
    }
    Some(())
}

/// One channel's block of `bits`-bit samples into `x`.
fn subframe(b: &mut Bits, bits: u32, x: &mut [i32]) -> Option<()> {
    let h = b.take(8);
    if h & 0x80 != 0 {
        return None;
    }
    let wasted = match h & 1 {
        0 => 0,
        _ => b.unary()? + 1,
    };
    let bits = bits.checked_sub(wasted).filter(|&n| n > 0)?;
    let kind = (h >> 1 & 0x3f) as usize;
    match kind {
        0 => {
            let v = b.signed(bits);
            x.fill(v);
        }
        1 => x.iter_mut().for_each(|v| *v = b.signed(bits)),
        8..=12 | 32.. => {
            let order = if kind < 32 { kind - 8 } else { kind - 31 };
            x.get_mut(..order)?
                .iter_mut()
                .for_each(|v| *v = b.signed(bits));
            if kind < 32 {
                residual(b, x, order)?;
                // (the fixed predictors: the differences of order 1 to 4)
                match order {
                    0 => {}
                    1 => predict32::<1>(x, &[1], 0),
                    2 => predict32::<2>(x, &[-1, 2], 0),
                    3 => predict32::<3>(x, &[1, -3, 3], 0),
                    _ => predict32::<4>(x, &[-1, 4, -6, 4], 0),
                }
            } else {
                let precision = b.take(4) + 1;
                let shift = b.signed(5);
                if precision == 16 || shift < 0 {
                    return None;
                }
                let mut coefs = [0i32; 32];
                let coefs = &mut coefs[..order];
                coefs
                    .iter_mut()
                    .rev()
                    .for_each(|c| *c = b.signed(precision));
                residual(b, x, order)?;
                // (the largest the products' sum gets)
                let most = coefs.iter().map(|c| c.unsigned_abs() as u64).sum::<u64>() << (bits - 1);
                linear(x, coefs, shift as u32, most > i32::MAX as u64);
            }
        }
        _ => return None,
    }
    if wasted > 0 {
        x.iter_mut().for_each(|v| *v <<= wasted);
    }
    (!b.past_end()).then_some(())
}

/// The frame at `bytes[at..]` into `blocks`: (samples per channel, where the next frame starts).
fn frame(bytes: &[u8], at: usize, info: &Info, blocks: &mut [Vec<i32>]) -> Option<(usize, usize)> {
    let b = &mut Bits::new(bytes, at);
    // (the sync code and a reserved bit, then the blocking strategy)
    if b.take(16) >> 1 != 0xfff8 >> 1 {
        return None;
    }
    let (block, rate, assignment, size, reserved) =
        (b.take(4), b.take(4), b.take(4), b.take(3), b.take(1));
    // The frame's or first sample's number, coded as in UTF-8.
    let more = (b.take(8) as u8).leading_ones();
    if more == 1 || more > 7 {
        return None;
    }
    (1..more).for_each(|_| _ = b.take(8));
    let block = match block {
        1 => 192,
        n @ 2..=5 => 576 << (n - 2),
        6 => b.take(8) + 1,
        7 => b.take(16) + 1,
        n @ 8.. => 256 << (n - 8),
        _ => return None,
    } as usize;
    let rate = match rate {
        0 => info.rate,
        n @ 1..=11 => [
            88_200, 176_400, 192_000, 8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000,
        ][n as usize - 1],
        12 => b.take(8) * 1000,
        13 => b.take(16),
        14 => b.take(16) * 10,
        _ => return None,
    };
    let bits = match size {
        0 => info.bits,
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        _ => return None,
    };
    let channels = match assignment {
        n @ 0..=7 => n as usize + 1,
        8..=10 => 2,
        _ => return None,
    };
    if (rate, bits, channels) != (info.rate, info.bits, info.channels)
        || reserved != 0
        || block > info.block_max
    {
        return None;
    }
    b.take(8); // (the header's CRC-8: the frame's checksum covers the header)
    for (c, x) in blocks.iter_mut().enumerate() {
        // (the difference of two channels takes a bit more)
        let side = matches!((assignment, c), (8 | 10, 1) | (9, 0));
        subframe(b, bits + side as u32, &mut x[..block])?;
    }
    let end = b.position().div_ceil(8);
    let sum = bytes.get(end..end + 2)?;
    if crc16(&bytes[at..end]) != u16::from_be_bytes([sum[0], sum[1]]) {
        return None;
    }
    if let (8..=10, [a, b]) = (assignment, blocks) {
        let pairs = a[..block].iter_mut().zip(&mut b[..block]);
        match assignment {
            8 => pairs.for_each(|(left, side)| *side = left.wrapping_sub(*side)),
            9 => pairs.for_each(|(side, right)| *side = side.wrapping_add(*right)),
            _ => pairs.for_each(|(mid, side)| {
                let m = *mid << 1 | *side & 1;
                (*mid, *side) = (m.wrapping_add(*side) >> 1, m.wrapping_sub(*side) >> 1);
            }),
        }
    }
    Some((block, end + 2))
}

/// (sample rate, samples per channel) that the FLAC file `bytes` states, or `None` when it states none.
pub(crate) fn stated(bytes: &[u8]) -> Option<(u32, u64)> {
    let (info, _) = header(bytes)?;
    (info.rate > 0 && info.total > 0).then_some((info.rate, info.total))
}

/// The samples of the FLAC file `bytes`, or `None` when Symphonia has to decode it (see the module).
pub(crate) fn decode(bytes: &[u8]) -> Option<Audio> {
    let (info, mut at) = header(bytes)?;
    if info.bits > 24 || info.rate == 0 || info.channels > CHANNELS {
        return None;
    }
    let mut blocks = vec![vec![0i32; info.block_max]; info.channels];
    // (`total` is the file's word: no more is set aside than files of its size usually hold)
    let expected = (info.total as usize).saturating_mul(info.channels);
    let mut samples: Vec<f32> = Vec::with_capacity(expected.min(bytes.len() * 4));
    let scale = 1.0 / (1u32 << (info.bits - 1)) as f32;
    while at < bytes.len() {
        let (n, next) = frame(bytes, at, &info, &mut blocks)?;
        at = next;
        match &blocks[..] {
            [one] => samples.extend(one[..n].iter().map(|&v| v as f32 * scale)),
            [a, b] => {
                samples.extend(
                    a[..n]
                        .iter()
                        .zip(&b[..n])
                        .flat_map(|(&a, &b)| [a as f32 * scale, b as f32 * scale]),
                );
            }
            all => {
                (0..n).for_each(|i| samples.extend(all.iter().map(|x| x[i] as f32 * scale)));
            }
        }
    }
    Some(Audio {
        sample_rate: info.rate,
        channels: info.channels as u32,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::decode_any;

    #[derive(Default)]
    struct Writer {
        bytes: Vec<u8>,
        bits: usize,
    }

    impl Writer {
        fn put(&mut self, v: i64, n: u32) {
            for i in (0..n).rev() {
                if self.bits.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                *self.bytes.last_mut().unwrap() |= ((v >> i & 1) as u8) << (7 - self.bits % 8);
                self.bits += 1;
            }
        }

        fn rice(&mut self, v: i32, k: u32) {
            let u = (v << 1 ^ v >> 31) as u32;
            (0..u >> k).for_each(|_| self.put(0, 1));
            self.put(1, 1);
            self.put(u as i64, k);
        }
    }

    /// How the test's encoder predicts a channel's block.
    #[derive(Clone, Copy)]
    enum Kind {
        Constant,
        Verbatim,
        Fixed(usize),
        /// (order, precision)
        Linear(usize, u32),
    }

    fn write_residual(w: &mut Writer, r: &[i32], order: usize, escape: bool) {
        w.put(1, 2);
        w.put(1, 4); // (two partitions)
        let half = (r.len() + order) / 2 - order;
        for part in [&r[..half], &r[half..]] {
            if escape {
                w.put(31, 5);
                w.put(28, 5);
                part.iter().for_each(|&v| w.put(v as i64, 28));
            } else {
                let mean =
                    part.iter().map(|v| v.unsigned_abs() as u64).sum::<u64>() / part.len() as u64;
                let k = (mean + 1).ilog2().saturating_sub(3); // (small, for long unary codes)
                w.put(k as i64, 5);
                part.iter().for_each(|&v| w.rice(v, k));
            }
        }
    }

    fn write_channel(w: &mut Writer, x: &[i32], bits: u32, kind: Kind, wasted: u32, escape: bool) {
        let head = |w: &mut Writer, kind: usize| {
            w.put((kind << 1) as i64 | (wasted > 0) as i64, 8);
            if wasted > 0 {
                w.put(1, wasted);
            }
        };
        let bits = bits - wasted;
        let x: Vec<i32> = x.iter().map(|v| v >> wasted).collect();
        let predicted = |i: usize, coefs: &[i32], shift: u32| {
            let sum: i64 = coefs
                .iter()
                .enumerate()
                .map(|(j, &c)| c as i64 * x[i - 1 - j] as i64)
                .sum();
            (sum >> shift) as i32
        };
        let (order, coefs, shift) = match kind {
            Kind::Constant => {
                head(w, 0);
                return w.put(x[0] as i64, bits);
            }
            Kind::Verbatim => {
                head(w, 1);
                return x.iter().for_each(|&v| w.put(v as i64, bits));
            }
            Kind::Fixed(n) => {
                head(w, 8 + n);
                let c: [&[i32]; 5] = [&[], &[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]];
                (n, c[n].to_vec(), 0)
            }
            Kind::Linear(n, precision) => {
                head(w, 31 + n);
                // (about 0.9 of the last sample, and a little of the others)
                let one = 1 << (precision - 2);
                let c = (0..n as i32).map(|j| {
                    if j == 0 {
                        one * 9 / 10
                    } else {
                        (j % 3 - 1) * one / 40
                    }
                });
                (n, c.collect(), precision - 2)
            }
        };
        x[..order].iter().for_each(|&v| w.put(v as i64, bits));
        if let Kind::Linear(_, precision) = kind {
            w.put(precision as i64 - 1, 4);
            w.put(shift as i64, 5);
            coefs.iter().for_each(|&c| w.put(c as i64, precision));
        }
        let r: Vec<i32> = (order..x.len())
            .map(|i| x[i] - predicted(i, &coefs, shift))
            .collect();
        write_residual(w, &r, order, escape);
    }

    fn crc8(bytes: &[u8]) -> u8 {
        bytes.iter().fold(0, |c, b| {
            (0..8).fold(c ^ b, |c, _| c << 1 ^ if c & 0x80 != 0 { 7 } else { 0 })
        })
    }

    /// A FLAC file of `x` (a vector per channel); `assignment` 8 to 10 stores two channels as a difference.
    fn encode(
        x: &[Vec<i32>],
        bits: u32,
        kind: Kind,
        assignment: usize,
        wasted: u32,
        escape: bool,
    ) -> Vec<u8> {
        const BLOCK: usize = 576;
        let mut w = Writer::default();
        w.bytes.extend(b"fLaC");
        w.bits = 32;
        w.put(0x80, 8);
        w.put(34, 24);
        w.put(BLOCK as i64, 16);
        w.put(BLOCK as i64, 16);
        w.put(0, 48);
        w.put(16_000, 20);
        w.put(x.len() as i64 - 1, 3);
        w.put(bits as i64 - 1, 5);
        w.put(x[0].len() as i64, 36);
        w.put(0, 64);
        w.put(0, 64);
        for (i, from) in (0..x[0].len()).step_by(BLOCK).enumerate() {
            let to = (from + BLOCK).min(x[0].len());
            let start = w.bytes.len();
            w.put(0xfff8, 16);
            w.put(7, 4);
            w.put(5, 4);
            w.put(assignment as i64, 4);
            w.put(
                match bits {
                    8 => 1,
                    16 => 4,
                    20 => 5,
                    _ => 6,
                },
                3,
            );
            w.put(0, 1);
            assert!(i < 128);
            w.put(i as i64, 8);
            w.put((to - from) as i64 - 1, 16);
            let c = crc8(&w.bytes[start..]);
            w.put(c as i64, 8);
            let at = |c: usize| x[c][from..to].to_vec();
            let of =
                |f: fn(i32, i32) -> i32| at(0).iter().zip(&at(1)).map(|(&a, &b)| f(a, b)).collect();
            let side: fn(i32, i32) -> i32 = |a, b| a - b;
            let coded: Vec<(Vec<i32>, u32)> = match assignment {
                8 => vec![(at(0), bits), (of(side), bits + 1)],
                9 => vec![(of(side), bits + 1), (at(1), bits)],
                10 => vec![(of(|a, b| (a + b) >> 1), bits), (of(side), bits + 1)],
                _ => (0..x.len()).map(|c| (at(c), bits)).collect(),
            };
            coded
                .iter()
                .for_each(|(x, bits)| write_channel(&mut w, x, *bits, kind, wasted, escape));
            w.bits = 8 * w.bytes.len();
            let c = crc16(&w.bytes[start..]);
            w.put(c as i64, 16);
        }
        w.bytes
    }

    /// Two tones and some noise, near full scale.
    fn signal(n: usize, channels: usize, bits: u32) -> Vec<Vec<i32>> {
        let full = (1i64 << (bits - 1)) as f64;
        let mut noise = 1u32;
        (0..channels)
            .map(|c| {
                (0..n)
                    .map(|i| {
                        noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let t = i as f64 * (0.01 + 0.003 * c as f64);
                        let v = 0.6 * t.sin()
                            + 0.35 * (7.3 * t).sin()
                            + 0.04 * (noise as f64 / 4e9 - 0.5);
                        (v * full) as i32
                    })
                    .collect()
            })
            .collect()
    }

    fn check(x: &[Vec<i32>], bits: u32, file: &[u8]) {
        let got = decode(file).expect("a plain file");
        assert_eq!((got.sample_rate, got.channels as usize), (16_000, x.len()));
        assert_eq!(got.frames(), x[0].len());
        let scale = (1i64 << (bits - 1)) as f32;
        for (i, s) in got.samples.iter().enumerate() {
            assert_eq!(*s, x[i % x.len()][i / x.len()] as f32 / scale, "sample {i}");
        }
        assert_eq!(got, decode_any(file).unwrap());
    }

    #[test]
    fn every_kind_of_block_decodes_to_its_samples() {
        for bits in [8, 16, 20, 24] {
            let x = signal(1500, 1, bits);
            check(&x, bits, &encode(&x, bits, Kind::Verbatim, 0, 0, false));
            for escape in [false, true] {
                for n in 0..=4 {
                    check(&x, bits, &encode(&x, bits, Kind::Fixed(n), 0, 0, escape));
                }
                for n in 1..=32 {
                    for precision in [6, 12, 15] {
                        check(
                            &x,
                            bits,
                            &encode(&x, bits, Kind::Linear(n, precision), 0, 0, escape),
                        );
                    }
                }
            }
        }
        let x = vec![vec![-77; 700]];
        check(&x, 16, &encode(&x, 16, Kind::Constant, 0, 0, false));
    }

    #[test]
    fn channels_stored_as_differences_and_wasted_bits() {
        for bits in [16, 24] {
            let x = signal(1300, 2, bits);
            for assignment in [1, 8, 9, 10] {
                check(
                    &x,
                    bits,
                    &encode(&x, bits, Kind::Linear(8, 14), assignment, 0, false),
                );
                check(
                    &x,
                    bits,
                    &encode(&x, bits, Kind::Fixed(2), assignment, 0, false),
                );
            }
            let x: Vec<Vec<i32>> = signal(1300, 6, bits)
                .iter()
                .map(|c| c.iter().map(|v| v >> 3 << 3).collect())
                .collect();
            check(
                &x,
                bits,
                &encode(&x, bits, Kind::Linear(4, 12), 5, 3, false),
            );
        }
    }

    #[test]
    fn a_damaged_file_is_left_to_symphonia() {
        let x = signal(3000, 1, 16);
        let good = encode(&x, 16, Kind::Linear(8, 14), 0, 0, false);
        assert!(decode(&good).is_some());
        let mut seed = 7u32;
        for _ in 0..3000 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let mut bad = good.clone();
            // (past the stream's description, which no checksum covers)
            let at = 42 + (seed >> 8) as usize % (bad.len() - 42);
            bad[at] ^= 1 << (seed >> 5 & 7);
            assert!(decode(&bad).is_none(), "byte {at}");
        }
        for cut in (43..good.len()).step_by(7) {
            let whole = decode(&good[..cut]).map_or(0, |a| a.frames());
            assert!(whole.is_multiple_of(576), "cut at {cut}");
        }
        assert!(decode(&[&good[..], &[0; 128]].concat()).is_none());
        assert!(decode(b"RIFF").is_none());
    }

    #[test]
    fn any_bytes_are_read_without_a_panic() {
        let x = signal(1200, 2, 16);
        let good = encode(&x, 16, Kind::Linear(12, 15), 10, 0, false);
        let mut seed = 3u32;
        for _ in 0..3000 {
            let mut bad = good.clone();
            for _ in 0..4 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let at = 4 + (seed >> 8) as usize % 200;
                bad[at] = seed as u8;
            }
            let (info, at) = match header(&bad) {
                Some(h) if h.0.block_max > 0 => h,
                _ => continue,
            };
            let mut blocks = vec![vec![0; info.block_max]; info.channels];
            frame(&bad, at, &info, &mut blocks);
            decode(&bad);
        }
    }
}

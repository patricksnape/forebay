//! Length-prefixed ("AVCC", as in MP4/MKV) <-> Annex-B conversion for H.264/HEVC.

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum AnnexBError {
    #[error("codec configuration record is truncated or malformed")]
    BadConfig,
    #[error("NAL length prefix runs past the end of the packet")]
    BadPacket,
}

/// Parsed codec configuration: NAL length size (0 = already Annex-B) and parameter sets as Annex-B.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodecConfig {
    pub nal_length_size: u8,
    pub param_sets: Vec<u8>,
}

const START: [u8; 4] = [0, 0, 0, 1];

fn is_annexb(b: &[u8]) -> bool {
    b.starts_with(&[0, 0, 1]) || b.starts_with(&START)
}

struct Rd<'a>(&'a [u8]);
impl<'a> Rd<'a> {
    fn u8(&mut self) -> Result<u8, AnnexBError> {
        let (&v, rest) = self.0.split_first().ok_or(AnnexBError::BadConfig)?;
        self.0 = rest;
        Ok(v)
    }
    fn u16(&mut self) -> Result<u16, AnnexBError> {
        Ok(u16::from_be_bytes([self.u8()?, self.u8()?]))
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], AnnexBError> {
        if self.0.len() < n {
            return Err(AnnexBError::BadConfig);
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
}

/// Parse an `avcC` (AVCDecoderConfigurationRecord) box payload.
pub fn parse_avcc(ex: &[u8]) -> Result<CodecConfig, AnnexBError> {
    if ex.is_empty() || is_annexb(ex) {
        return Ok(CodecConfig {
            nal_length_size: 0,
            param_sets: ex.to_vec(),
        });
    }
    let mut r = Rd(ex);
    r.take(4)?; // version, profile, compat, level
    let nls = (r.u8()? & 3) + 1;
    let mut ps = Vec::new();
    let n_sps = r.u8()? & 0x1f;
    for _ in 0..n_sps {
        let n = r.u16()? as usize;
        ps.extend_from_slice(&START);
        ps.extend_from_slice(r.take(n)?);
    }
    let n_pps = r.u8()?;
    for _ in 0..n_pps {
        let n = r.u16()? as usize;
        ps.extend_from_slice(&START);
        ps.extend_from_slice(r.take(n)?);
    }
    Ok(CodecConfig {
        nal_length_size: nls,
        param_sets: ps,
    })
}

/// Parse an `hvcC` (HEVCDecoderConfigurationRecord) box payload.
pub fn parse_hvcc(ex: &[u8]) -> Result<CodecConfig, AnnexBError> {
    if ex.is_empty() || is_annexb(ex) {
        return Ok(CodecConfig {
            nal_length_size: 0,
            param_sets: ex.to_vec(),
        });
    }
    let mut r = Rd(ex);
    r.take(21)?;
    let nls = (r.u8()? & 3) + 1;
    let mut ps = Vec::new();
    for _ in 0..r.u8()? {
        r.u8()?; // completeness + NAL type
        for _ in 0..r.u16()? {
            let n = r.u16()? as usize;
            ps.extend_from_slice(&START);
            ps.extend_from_slice(r.take(n)?);
        }
    }
    Ok(CodecConfig {
        nal_length_size: nls,
        param_sets: ps,
    })
}

/// Convert a length-prefixed packet to Annex-B in place. Only valid for 4-byte prefixes (the
/// common case), where each prefix is overwritten by a 4-byte start code.
pub fn convert_in_place(pkt: &mut [u8]) -> Result<(), AnnexBError> {
    let mut i = 0usize;
    while i < pkt.len() {
        let len_bytes: [u8; 4] = pkt
            .get(i..i + 4)
            .ok_or(AnnexBError::BadPacket)?
            .try_into()
            .unwrap();
        let n = u32::from_be_bytes(len_bytes) as usize;
        if i + 4 + n > pkt.len() {
            return Err(AnnexBError::BadPacket);
        }
        pkt[i..i + 4].copy_from_slice(&START);
        i += 4 + n;
    }
    Ok(())
}

/// Append a length-prefixed packet (any prefix size 1-4) to `out` as Annex-B.
pub fn append(out: &mut Vec<u8>, pkt: &[u8], nal_length_size: u8) -> Result<(), AnnexBError> {
    if nal_length_size == 0 {
        out.extend_from_slice(pkt);
        return Ok(());
    }
    let ls = nal_length_size as usize;
    let mut i = 0usize;
    while i < pkt.len() {
        let pre = pkt.get(i..i + ls).ok_or(AnnexBError::BadPacket)?;
        let n = pre.iter().fold(0usize, |a, &b| (a << 8) | b as usize);
        let nal = pkt.get(i + ls..i + ls + n).ok_or(AnnexBError::BadPacket)?;
        out.extend_from_slice(&START);
        out.extend_from_slice(nal);
        i += ls + n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avcc_roundtrip() {
        // version 1, profile 100, compat 0, level 31, 0xff (nls 4), 0xe1 (1 SPS), SPS len 3, PPS 1 x len 2
        let ex = [
            1, 100, 0, 31, 0xff, 0xe1, 0, 3, 0x67, 1, 2, 1, 0, 2, 0x68, 9,
        ];
        let c = parse_avcc(&ex).unwrap();
        assert_eq!(c.nal_length_size, 4);
        assert_eq!(
            c.param_sets,
            vec![0, 0, 0, 1, 0x67, 1, 2, 0, 0, 0, 1, 0x68, 9]
        );
        assert_eq!(parse_avcc(&ex[..9]), Err(AnnexBError::BadConfig));
    }

    #[test]
    fn packet_conversion() {
        let mut pkt = vec![0, 0, 0, 2, 0x65, 7, 0, 0, 0, 1, 0x06];
        let mut out = Vec::new();
        append(&mut out, &pkt, 4).unwrap();
        convert_in_place(&mut pkt).unwrap();
        assert_eq!(pkt, vec![0, 0, 0, 1, 0x65, 7, 0, 0, 0, 1, 0x06]);
        assert_eq!(out, pkt);
        let mut short = vec![0, 0, 0, 9, 1];
        assert_eq!(convert_in_place(&mut short), Err(AnnexBError::BadPacket));
        let mut out2 = Vec::new();
        append(&mut out2, &[0, 2, 0x65, 7], 2).unwrap();
        assert_eq!(out2, vec![0, 0, 0, 1, 0x65, 7]);
    }
}

/// First bytes of each NAL unit of an access unit: length-prefixed (`nal_length_size` 1-4) or
/// Annex-B (0). Stops at the first malformed length.
fn nal_heads(au: &[u8], nal_length_size: u8) -> impl Iterator<Item = u8> + '_ {
    let ls = nal_length_size as usize;
    let mut i = 0usize;
    std::iter::from_fn(move || {
        if ls == 0 {
            // Next start code (00 00 01; a 4-byte code ends the same way).
            while i + 3 <= au.len() {
                if au[i] == 0 && au[i + 1] == 0 && au[i + 2] == 1 {
                    i += 3;
                    return au.get(i).copied();
                }
                i += 1;
            }
            return None;
        }
        let pre = au.get(i..i + ls)?;
        let n = pre.iter().fold(0usize, |a, &b| (a << 8) | b as usize);
        let head = au.get(i + ls).copied();
        i += ls + n;
        head
    })
}

/// First two bytes of each NAL unit (HEVC NAL headers are two bytes), as [`nal_heads`].
fn nal_heads2(au: &[u8], nal_length_size: u8) -> impl Iterator<Item = (u8, u8)> + '_ {
    let ls = nal_length_size as usize;
    let mut i = 0usize;
    std::iter::from_fn(move || {
        if ls == 0 {
            while i + 3 <= au.len() {
                if au[i] == 0 && au[i + 1] == 0 && au[i + 2] == 1 {
                    i += 3;
                    return Some((*au.get(i)?, *au.get(i + 1)?));
                }
                i += 1;
            }
            return None;
        }
        let pre = au.get(i..i + ls)?;
        let n = pre.iter().fold(0usize, |a, &b| (a << 8) | b as usize);
        let head = (*au.get(i + ls)?, *au.get(i + ls + 1)?);
        i += ls + n;
        Some(head)
    })
}

/// The highest HEVC TemporalId a stream may use: `sps_max_sub_layers_minus1` of the first SPS in
/// Annex-B parameter sets (None without one).
pub fn hevc_max_temporal_id(param_sets: &[u8]) -> Option<u8> {
    let mut i = 0usize;
    while i + 5 <= param_sets.len() {
        if param_sets[i] == 0 && param_sets[i + 1] == 0 && param_sets[i + 2] == 1 {
            let (h0, b) = (param_sets[i + 3], param_sets[i + 5]);
            if (h0 >> 1) & 0x3f == 33 {
                // sps_video_parameter_set_id (4 bits), sps_max_sub_layers_minus1 (3 bits).
                return Some((b >> 1) & 0x7);
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    None
}

/// Whether an HEVC access unit is a picture nothing references: a sub-layer non-reference picture
/// (VCL type TRAIL_N, TSA_N, STSA_N, RADL_N, RASL_N or reserved RSV_VCL_N10/12/14) in the stream's
/// highest temporal sub-layer `max_tid`. (A sub-layer non-reference picture can still be referenced
/// from a higher sub-layer, so lower-layer ones are kept.) A reader that does not output it can
/// skip decoding it.
pub fn hevc_non_reference(au: &[u8], nal_length_size: u8, max_tid: u8) -> bool {
    for (h0, h1) in nal_heads2(au, nal_length_size) {
        let kind = (h0 >> 1) & 0x3f;
        if kind < 32 {
            let tid = (h1 & 0x7).saturating_sub(1);
            return kind % 2 == 0 && kind <= 14 && tid == max_tid;
        }
    }
    false
}

/// Whether an H.264 access unit is a non-reference picture (its slices have nal_ref_idc 0): no other
/// picture depends on it, so a reader that does not output it can skip decoding it.
pub fn h264_non_reference(au: &[u8], nal_length_size: u8) -> bool {
    for h in nal_heads(au, nal_length_size) {
        match h & 0x1f {
            1 => return h & 0x60 == 0, // non-IDR slice
            5 => return false,         // IDR slice: always a reference
            _ => {}                    // AUD, SEI, parameter sets, ...
        }
    }
    false
}

#[cfg(test)]
mod hevc_non_reference_tests {
    use super::{hevc_max_temporal_id, hevc_non_reference};

    fn nal(kind: u8, tid: u8) -> Vec<u8> {
        vec![0, 0, 0, 3, kind << 1, tid + 1, 0xaf]
    }

    #[test]
    fn detects_sub_layer_non_reference_at_the_top_layer() {
        // AUD (35) then a slice; length-prefixed.
        let au = |kind, tid| [nal(35, 0), nal(kind, tid)].concat();
        assert!(hevc_non_reference(&au(0, 0), 4, 0), "TRAIL_N, single layer");
        assert!(!hevc_non_reference(&au(1, 0), 4, 0), "TRAIL_R");
        assert!(!hevc_non_reference(&au(19, 0), 4, 0), "IDR_W_RADL");
        assert!(hevc_non_reference(&au(8, 0), 4, 0), "RASL_N");
        // With two sub-layers, a TRAIL_N in layer 0 may be referenced by layer 1: keep it.
        assert!(!hevc_non_reference(&au(0, 0), 4, 1));
        assert!(hevc_non_reference(&au(0, 1), 4, 1));
        // Annex-B.
        let ab = [vec![0, 0, 1, 0, 1, 0xaa], vec![0, 0, 1, 2, 1, 0xbb]].concat();
        assert!(hevc_non_reference(&ab, 0, 0));
    }

    #[test]
    fn reads_max_sub_layers_from_the_sps() {
        // VPS (32), SPS (33) with sps_max_sub_layers_minus1 = 2, PPS (34).
        let ps = [
            vec![0, 0, 0, 1, 32 << 1, 1, 0x0c],
            vec![0, 0, 0, 1, 33 << 1, 1, 0x05],
            vec![0, 0, 0, 1, 34 << 1, 1, 0xc1],
        ]
        .concat();
        assert_eq!(hevc_max_temporal_id(&ps), Some(2));
        assert_eq!(hevc_max_temporal_id(&[0, 0, 1, 34 << 1, 1, 0]), None);
    }
}

#[cfg(test)]
mod non_reference_tests {
    use super::h264_non_reference;

    #[test]
    fn detects_nal_ref_idc() {
        // length-prefixed: SEI (6) then a non-IDR slice with nal_ref_idc 0 / 2.
        let au = |ref_idc: u8| {
            let mut v = vec![0, 0, 0, 2, 0x06, 0xff];
            v.extend_from_slice(&[0, 0, 0, 2, (ref_idc << 5) | 1, 0x88]);
            v
        };
        assert!(h264_non_reference(&au(0), 4));
        assert!(!h264_non_reference(&au(2), 4));
        // Annex-B IDR.
        assert!(!h264_non_reference(&[0, 0, 0, 1, 0x65, 0x88], 0));
        assert!(h264_non_reference(
            &[0, 0, 1, 0x09, 0xf0, 0, 0, 1, 0x01, 0x9a],
            0
        ));
    }
}

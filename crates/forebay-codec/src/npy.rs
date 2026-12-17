//! NumPy `.npy` headers: the magic, the version, and the header dict that gives the array's dtype, shape and order.
//! The data follows the header, `data_offset` bytes into the file.

/// A `.npy` file's header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    /// The dtype as the header writes it: `<f4`, `|u1`, `>i8`, ...
    pub descr: String,
    pub shape: Vec<usize>,
    pub fortran_order: bool,
    /// Where the array's data starts: the magic, the version, the header length and the header dict.
    pub data_offset: usize,
}

/// Why bytes are not a `.npy` header.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HeaderError {
    /// The bytes end inside the header, which needs `need` bytes in all.
    #[error("npy header truncated: it needs {need} bytes")]
    Truncated { need: usize },
    #[error("{0}")]
    Invalid(String),
}

fn invalid(m: impl Into<String>) -> HeaderError {
    HeaderError::Invalid(m.into())
}

/// The value of `key` in a header dict: the text after `'key':` up to the next `,` or `}` outside parentheses.
fn field<'h>(header: &'h str, key: &str) -> Result<&'h str, HeaderError> {
    let quoted = |q: char| {
        let mut s = String::with_capacity(key.len() + 3);
        s.push(q);
        s.push_str(key);
        s.push(q);
        s.push(':');
        header.find(&s).map(|at| at + s.len())
    };
    let at = quoted('\'')
        .or_else(|| quoted('"'))
        .ok_or_else(|| invalid(format!("npy header has no {key}")))?;
    let rest = header[at..].trim_start();
    let mut depth = 0;
    for (i, ch) in rest.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' | '}' if depth == 0 => return Ok(rest[..i].trim()),
            _ => {}
        }
    }
    Ok(rest.trim())
}

impl Header {
    /// The bytes the header takes, data offset included, from the first 12 bytes of a file (10 for version 1).
    pub fn len(b: &[u8]) -> Result<usize, HeaderError> {
        if b.len() < 10 {
            return Err(HeaderError::Truncated { need: 12 });
        }
        if &b[..6] != b"\x93NUMPY" {
            return Err(invalid("not a .npy array (no \\x93NUMPY magic)"));
        }
        match b[6] {
            1 => Ok(10 + u16::from_le_bytes([b[8], b[9]]) as usize),
            2 | 3 if b.len() >= 12 => {
                Ok(12 + u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize)
            }
            2 | 3 => Err(HeaderError::Truncated { need: 12 }),
            v => Err(invalid(format!("npy version {v}"))),
        }
    }

    /// The header at the start of `b` (the file, or at least its first [`Header::len`] bytes).
    pub fn parse(b: &[u8]) -> Result<Header, HeaderError> {
        let end = Header::len(b)?;
        let start = if b[6] == 1 { 10 } else { 12 };
        let raw = b
            .get(start..end)
            .ok_or(HeaderError::Truncated { need: end })?;
        let header = std::str::from_utf8(raw).map_err(|_| invalid("npy header is not text"))?;
        let descr = field(header, "descr")?
            .trim_matches(|c| c == '\'' || c == '"')
            .to_string();
        let shape = field(header, "shape")?
            .trim_matches(|c| c == '(' || c == ')')
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.trim_end_matches('L')
                    .parse::<usize>()
                    .map_err(|_| invalid(format!("npy shape item {s:?}")))
            })
            .collect::<Result<Vec<usize>, _>>()?;
        let fortran_order = match field(header, "fortran_order")? {
            "False" => false,
            "True" => true,
            v => return Err(invalid(format!("npy fortran_order {v:?}"))),
        };
        Ok(Header {
            descr,
            shape,
            fortran_order,
            data_offset: end,
        })
    }

    /// The NumPy name of the dtype (`"float32"`) when its bytes are little-endian or single bytes; `None` for a
    /// big-endian dtype or one with no fixed-size number type (strings, objects, records, complex).
    pub fn dtype(&self) -> Option<&'static str> {
        let (order, code) = self.descr.split_at_checked(1)?;
        let name = match code {
            "b1" => "bool",
            "i1" => "int8",
            "u1" => "uint8",
            "i2" => "int16",
            "u2" => "uint16",
            "i4" => "int32",
            "u4" => "uint32",
            "i8" => "int64",
            "u8" => "uint64",
            "f2" => "float16",
            "f4" => "float32",
            "f8" => "float64",
            _ => return None,
        };
        let single = code.ends_with('1');
        match order {
            "<" => Some(name),
            "|" if single => Some(name),
            "=" if cfg!(target_endian = "little") || single => Some(name),
            ">" if single => Some(name),
            _ => None,
        }
    }

    /// Whether the dtype is stored big-endian (`>`, or `=` on a big-endian host) with elements of several bytes.
    pub fn big_endian(&self) -> bool {
        let multi = !self.descr.ends_with('1');
        multi
            && (self.descr.starts_with('>')
                || (self.descr.starts_with('=') && cfg!(target_endian = "big")))
    }

    /// Bytes per element of [`Header::dtype`]'s dtype.
    pub fn itemsize(&self) -> Option<usize> {
        self.dtype()?;
        self.descr[2..].parse().ok()
    }

    /// The array's data bytes: its elements times their size (`None` without a fixed-size dtype, or on overflow).
    pub fn data_len(&self) -> Option<usize> {
        self.shape
            .iter()
            .try_fold(self.itemsize()?, |n, &d| n.checked_mul(d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `.npy` file of version `v` (1, 2 or 3) with header dict `dict`, padded as NumPy pads it.
    pub(crate) fn npy(v: u8, dict: &str, data: &[u8]) -> Vec<u8> {
        let pre = if v == 1 { 10 } else { 12 };
        let mut h = dict.to_string();
        while !(pre + h.len() + 1).is_multiple_of(64) {
            h.push(' ');
        }
        h.push('\n');
        let mut b = b"\x93NUMPY".to_vec();
        b.extend_from_slice(&[v, 0]);
        if v == 1 {
            b.extend_from_slice(&(h.len() as u16).to_le_bytes());
        } else {
            b.extend_from_slice(&(h.len() as u32).to_le_bytes());
        }
        b.extend_from_slice(h.as_bytes());
        b.extend_from_slice(data);
        b
    }

    #[test]
    fn versions_one_two_and_three_parse() {
        for v in [1, 2, 3] {
            let b = npy(
                v,
                "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 16), }",
                &[0; 192],
            );
            let h = Header::parse(&b).unwrap();
            assert_eq!(
                (h.descr.as_str(), h.shape.clone(), h.fortran_order),
                ("<f4", vec![3, 16], false)
            );
            assert_eq!(h.data_offset, 128);
            assert_eq!(h.data_offset, Header::len(&b[..12]).unwrap());
            assert_eq!((h.dtype(), h.data_len()), (Some("float32"), Some(192)));
        }
        let scalar = npy(
            1,
            "{'descr': '|u1', 'fortran_order': True, 'shape': (), }",
            &[7],
        );
        let h = Header::parse(&scalar).unwrap();
        assert_eq!(
            (h.shape.len(), h.fortran_order, h.dtype()),
            (0, true, Some("uint8"))
        );
        assert_eq!(h.data_len(), Some(1));
        let one = npy(
            1,
            "{'descr': '<i8', 'fortran_order': False, 'shape': (5,), }",
            &[],
        );
        assert_eq!(Header::parse(&one).unwrap().shape, vec![5]);
    }

    #[test]
    fn byte_order_and_dtypes() {
        let h = |d: &str| {
            Header::parse(&npy(
                1,
                &format!("{{'descr': '{d}', 'fortran_order': False, 'shape': (2,), }}"),
                &[],
            ))
            .unwrap()
        };
        assert_eq!((h(">f8").dtype(), h(">f8").big_endian()), (None, true));
        assert_eq!(
            (h("|b1").dtype(), h("|b1").big_endian()),
            (Some("bool"), false)
        );
        assert_eq!(
            (h("<u2").dtype(), h("<u2").itemsize()),
            (Some("uint16"), Some(2))
        );
        assert_eq!((h("<c8").dtype(), h("<c8").big_endian()), (None, false));
        assert_eq!(h("|O").data_len(), None);
    }

    #[test]
    fn bad_magic_and_truncated_headers_are_refused() {
        let b = npy(
            1,
            "{'descr': '<f4', 'fortran_order': False, 'shape': (1,), }",
            &[],
        );
        assert!(matches!(
            Header::parse(b"\x89PNG\r\n\x1a\n\0\0\0\0"),
            Err(HeaderError::Invalid(m)) if m.contains("not a .npy")
        ));
        assert_eq!(
            Header::parse(&b[..20]),
            Err(HeaderError::Truncated { need: 128 })
        );
        assert_eq!(
            Header::parse(&b[..4]),
            Err(HeaderError::Truncated { need: 12 })
        );
        let mut v9 = b.clone();
        v9[6] = 9;
        assert!(
            Header::parse(&v9)
                .unwrap_err()
                .to_string()
                .contains("version 9")
        );
        let no_shape = npy(1, "{'descr': '<f4', 'fortran_order': False, }", &[]);
        assert!(
            Header::parse(&no_shape)
                .unwrap_err()
                .to_string()
                .contains("no shape")
        );
    }
}

//! Text ops (forebay.text): per-use caption ops whose draws are keyed by (seed, position, op), like the
//! geometric and colour augmentations, so a caption is the same for any rank layout, thread count or resume.
//! kohya sd-scripts semantics for the tag ops (`shuffle_caption`, `keep_tokens`, `caption_tag_dropout_rate`,
//! `caption_dropout_rate`).

/// One text op.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, from_py_object, module = "forebay._forebay")
)]
pub enum TextOp {
    /// One of the alternatives separated by `sep`, with equal probability.
    Choice { sep: String },
    /// The longest alternative (the first of equal lengths).
    Longest { sep: String },
    /// The tags after the first `keep` in a random order.
    TagShuffle { sep: String, keep: usize },
    /// Each tag after the first `keep` dropped with probability `p`.
    TagDropout { p: f64, sep: String, keep: usize },
    /// The whole text replaced by `replacement` with probability `p`.
    CaptionDropout { p: f64, replacement: String },
}

/// U[0, 1) for draw `k` of text op `op` (its index in the op list) of the use at `pos`. The op sits above any
/// draw index (a tag op draws once per tag), clear of the augmentations' op codes.
fn uniform(seed: u64, pos: u64, op: usize, k: usize) -> f64 {
    crate::augment::uniform(seed, pos, (0x100 + op as u32) << 24, k as u32)
}

/// The non-blank alternatives of `text` (the whole text when there are none).
fn alternatives<'a>(text: &'a str, sep: &str) -> Vec<&'a str> {
    let alts: Vec<&str> = text.split(sep).filter(|a| !a.trim().is_empty()).collect();
    if alts.is_empty() { vec![text] } else { alts }
}

/// The tags of `text`, trimmed (none for an empty text).
fn tags<'a>(text: &'a str, sep: &str) -> Vec<&'a str> {
    if text.is_empty() {
        return Vec::new();
    }
    text.split(sep).map(str::trim).collect()
}

/// Apply `ops`, in order, to one use's `text`.
pub fn apply(text: &str, ops: &[TextOp], seed: u64, pos: u64) -> String {
    let mut text = text.to_string();
    for (i, o) in ops.iter().enumerate() {
        let u = |k: usize| uniform(seed, pos, i, k);
        text = match o {
            TextOp::Choice { sep } => {
                let alts = alternatives(&text, sep);
                let j = ((u(0) * alts.len() as f64) as usize).min(alts.len() - 1);
                alts[j].trim().to_string()
            }
            TextOp::Longest { sep } => {
                let alts = alternatives(&text, sep);
                // (the first of the longest, by characters)
                let best = alts
                    .iter()
                    .enumerate()
                    .max_by_key(|&(j, a)| (a.chars().count(), std::cmp::Reverse(j)))
                    .map(|(_, a)| *a)
                    .unwrap_or("");
                best.trim().to_string()
            }
            TextOp::TagShuffle { sep, keep } => {
                let mut t = tags(&text, sep);
                let head = (*keep).min(t.len());
                let tail = &mut t[head..];
                // (Fisher-Yates, one draw per position)
                for j in (1..tail.len()).rev() {
                    let r = ((u(j) * (j + 1) as f64) as usize).min(j);
                    tail.swap(j, r);
                }
                t.join(&format!("{sep} "))
            }
            TextOp::TagDropout { p, sep, keep } => tags(&text, sep)
                .into_iter()
                .enumerate()
                .filter(|&(j, _)| j < *keep || u(j) >= *p)
                .map(|(_, x)| x)
                .collect::<Vec<_>>()
                .join(&format!("{sep} ")),
            TextOp::CaptionDropout { p, replacement } => {
                if u(0) < *p {
                    replacement.clone()
                } else {
                    text
                }
            }
        };
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(x: &str) -> String {
        x.to_string()
    }

    #[test]
    fn deterministic_per_position_and_seed() {
        let ops = [TextOp::TagShuffle {
            sep: s(","),
            keep: 1,
        }];
        let t = "a, b, c, d, e, f, g, h";
        assert_eq!(apply(t, &ops, 1, 5), apply(t, &ops, 1, 5));
        let all: std::collections::HashSet<String> =
            (0..50).map(|p| apply(t, &ops, 1, p)).collect();
        assert!(all.len() > 10, "positions draw differently");
        for out in &all {
            assert!(out.starts_with("a, "), "{out}");
            let mut v: Vec<&str> = out.split(", ").collect();
            v.sort();
            assert_eq!(v.join(","), "a,b,c,d,e,f,g,h");
        }
    }

    #[test]
    fn choice_longest_and_dropouts() {
        let t = "one\n\nthree words here\n  \ntwo words";
        let picks: std::collections::HashSet<String> = (0..60)
            .map(|p| apply(t, &[TextOp::Choice { sep: s("\n") }], 3, p))
            .collect();
        assert_eq!(picks.len(), 3, "{picks:?}");
        assert_eq!(
            apply(t, &[TextOp::Longest { sep: s("\n") }], 3, 0),
            "three words here"
        );
        assert_eq!(
            apply("ab\ncd", &[TextOp::Longest { sep: s("\n") }], 3, 0),
            "ab"
        );
        let drop_all = [TextOp::TagDropout {
            p: 1.0,
            sep: s(","),
            keep: 2,
        }];
        assert_eq!(apply("a,b , c,d", &drop_all, 0, 0), "a, b");
        let never = [TextOp::CaptionDropout {
            p: 0.0,
            replacement: s(""),
        }];
        assert_eq!(apply("x", &never, 0, 0), "x");
        let always = [TextOp::CaptionDropout {
            p: 1.0,
            replacement: s("-"),
        }];
        assert_eq!(apply("x", &always, 0, 0), "-");
        assert_eq!(
            apply(
                "",
                &[TextOp::TagShuffle {
                    sep: s(","),
                    keep: 0
                }],
                0,
                0
            ),
            ""
        );
        assert_eq!(apply("", &[TextOp::Choice { sep: s("\n") }], 0, 0), "");
    }
}

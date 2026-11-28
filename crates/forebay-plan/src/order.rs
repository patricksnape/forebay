//! Explicit epoch orders: the caller gives each epoch's sequence of units (repeats and omissions
//! allowed) instead of a shuffle and weights. The sequence of epoch `e` must be a pure function of `e`
//! (every data-parallel rank asks for it on its own, and resume asks again), so a plan with an order
//! keeps every other property: steps, ranks, `Last`, lookahead and resume work on it unchanged.
use std::collections::HashMap;
use std::sync::Arc;

/// Each epoch's units in delivery order.
#[derive(Clone)]
pub struct Order(Arc<dyn Fn(u32) -> Arc<Vec<u64>> + Send + Sync>);

impl Order {
    pub fn new(f: impl Fn(u32) -> Arc<Vec<u64>> + Send + Sync + 'static) -> Self {
        Order(Arc::new(f))
    }

    /// A fixed sequence, the same every epoch.
    pub fn fixed(units: Vec<u64>) -> Self {
        let u = Arc::new(units);
        Order::new(move |_| u.clone())
    }

    pub fn epoch(&self, e: u32) -> Arc<Vec<u64>> {
        (self.0)(e)
    }
}

impl std::fmt::Debug for Order {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Order(..)")
    }
}

/// One epoch's sequence with each entry's copy: which repeat of its unit within the epoch (the keys
/// of repeated uses differ, so their augmentation draws do).
#[derive(Debug)]
pub struct EpochSeq {
    pub units: Arc<Vec<u64>>,
    pub copies: Vec<u32>,
}

impl EpochSeq {
    /// The sequence of epoch `e` over `n` units.
    ///
    /// Panics on an empty epoch or a unit out of range (callers validate first; this keeps a bad
    /// order from planning silently wrong items).
    pub fn new(units: Arc<Vec<u64>>, n: u64, e: u32) -> Self {
        assert!(!units.is_empty(), "order: epoch {e} is empty");
        // Uses so far per unit: a flat array when the epoch is not much shorter than the units (one
        // pass, no hashing), a map for short orders over many units.
        let copies = if (units.len() as u64).saturating_mul(4) >= n {
            let mut seen = vec![0u32; n as usize];
            units
                .iter()
                .map(|&u| {
                    assert!(u < n, "order: epoch {e} has unit {u} of {n}");
                    let c = &mut seen[u as usize];
                    *c += 1;
                    *c - 1
                })
                .collect()
        } else {
            let mut seen: HashMap<u64, u32> = HashMap::new();
            units
                .iter()
                .map(|&u| {
                    assert!(u < n, "order: epoch {e} has unit {u} of {n}");
                    let c = seen.entry(u).or_insert(0);
                    *c += 1;
                    *c - 1
                })
                .collect()
        };
        EpochSeq { units, copies }
    }
}

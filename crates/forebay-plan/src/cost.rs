//! Cost rules: how much of a limit each sample takes, and how a batch's samples add up against it.
//!
//! One rule type serves every planner that batches or packs by cost: budgeted audio batches (seconds, [`crate::budget`])
//! and packed documents (tokens, [`crate::packing`]). The planners keep their own grouping algorithms (a bucket's
//! first-in-first-out queue for budgets, best-fit bins for packing), since each fixes its order, epoch tails and rank
//! layout; what they share is the rule: the quantity, the limit (per bucket), whether a batch costs its padded or its
//! packed size, the quadratic term, what happens to a sample larger than the limit, and the checks on all of them.
//! A planner sees a sample only through its cost.
use std::sync::Arc;

/// What a cost counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Quantity {
    /// Seconds of audio.
    Seconds,
    /// Tokens.
    Tokens,
}

impl Quantity {
    pub fn name(self) -> &'static str {
        match self {
            Quantity::Seconds => "seconds",
            Quantity::Tokens => "tokens",
        }
    }
}

/// How a batch's samples add up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fill {
    /// The batch is padded to its largest sample: it costs its samples times the largest cost (Lhotse's
    /// `TimeConstraint`).
    Padded,
    /// The samples lie end to end: the batch costs the sum of their costs.
    Packed,
}

/// What happens to a sample that costs more than the limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Oversized {
    /// It makes a batch of its own.
    Alone,
    /// It is cut to the limit (packing: a document longer than a sample fills one and is cut to it).
    Cut,
}

/// A cost rule: see the module documentation.
#[derive(Debug, Clone, PartialEq)]
pub struct CostRule {
    pub quantity: Quantity,
    /// Most cost per batch.
    pub limit: f64,
    /// Per-bucket limits instead of `limit` (indexed by bucket); empty: `limit` everywhere.
    pub bucket_limits: Arc<Vec<f64>>,
    pub fill: Fill,
    /// With `q`, a sample of quantity `x` costs `x + x^2 / q` (attention's quadratic cost, as Lhotse's
    /// `quadratic_duration`).
    pub quadratic: Option<f64>,
    pub oversized: Oversized,
}

impl CostRule {
    /// A rule of `limit` over `quantity`, checked ([`CostRule::validate`]).
    pub fn new(
        quantity: Quantity,
        limit: f64,
        fill: Fill,
        oversized: Oversized,
    ) -> Result<Self, String> {
        let r = CostRule {
            quantity,
            limit,
            bucket_limits: Arc::new(Vec::new()),
            fill,
            quadratic: None,
            oversized,
        };
        r.validate()?;
        Ok(r)
    }

    /// The rule with per-bucket limits, checked.
    pub fn with_bucket_limits(mut self, limits: Vec<f64>) -> Result<Self, String> {
        self.bucket_limits = Arc::new(limits);
        self.validate()?;
        Ok(self)
    }

    /// The rule with a quadratic term, checked.
    pub fn with_quadratic(mut self, q: Option<f64>) -> Result<Self, String> {
        self.quadratic = q;
        self.validate()?;
        Ok(self)
    }

    /// Whether the rule can be planned: positive finite limits and quadratic term, and cutting only where samples
    /// are packed (a padded batch has no room to cut a sample into).
    pub fn validate(&self) -> Result<(), String> {
        let q = self.quantity.name();
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !positive(self.limit) {
            return Err(format!(
                "a budget of {q} must be a positive number (got {})",
                self.limit
            ));
        }
        if let Some(v) = self.bucket_limits.iter().find(|&&v| !positive(v)) {
            return Err(format!(
                "each bucket's budget of {q} must be a positive number (got {v})"
            ));
        }
        if let Some(v) = self.quadratic.filter(|&v| !positive(v)) {
            return Err(format!(
                "the quadratic term must be a positive number (got {v})"
            ));
        }
        if self.oversized == Oversized::Cut && self.fill != Fill::Packed {
            return Err("a sample can be cut to the budget only when samples are packed".into());
        }
        Ok(())
    }

    /// The cost of a sample of quantity `x`.
    pub fn cost(&self, x: f64) -> f64 {
        self.cost_capped(x, f64::INFINITY)
    }

    /// The cost of a sample of quantity `x` delivered cut to `cap` (audio past its longest clip): the capped
    /// quantity plus the quadratic term of the stored one.
    pub fn cost_capped(&self, x: f64, cap: f64) -> f64 {
        x.min(cap) + self.quadratic.map_or(0.0, |q| x * x / q)
    }

    /// The limit of a batch of `bucket`.
    pub fn limit(&self, bucket: u32) -> f64 {
        self.bucket_limits
            .get(bucket as usize)
            .copied()
            .unwrap_or(self.limit)
    }

    /// The cost of a batch of `n` samples whose largest costs `largest` and whose costs sum to `sum`.
    pub fn batch_cost(&self, n: usize, largest: f64, sum: f64) -> f64 {
        match self.fill {
            Fill::Padded => n as f64 * largest,
            Fill::Packed => sum,
        }
    }

    /// The limit in whole units (tokens).
    pub fn capacity(&self) -> u64 {
        self.limit as u64
    }

    /// The part of a sample of `x` whole units that a batch holds: all of it, or cut to the capacity.
    pub fn kept(&self, x: u64) -> u64 {
        match self.oversized {
            Oversized::Alone => x,
            Oversized::Cut => x.min(self.capacity()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_cost_and_check() {
        let r = CostRule::new(Quantity::Seconds, 30.0, Fill::Padded, Oversized::Alone)
            .unwrap()
            .with_quadratic(Some(15.0))
            .unwrap();
        assert_eq!(r.cost(3.0), 3.0 + 9.0 / 15.0);
        assert_eq!(r.cost_capped(40.0, 30.0), 30.0 + 1600.0 / 15.0);
        assert_eq!(r.batch_cost(4, 5.0, 12.0), 20.0);
        assert_eq!(r.limit(3), 30.0);
        let r = r.with_bucket_limits(vec![10.0, 20.0]).unwrap();
        assert_eq!((r.limit(1), r.limit(2)), (20.0, 30.0));
        let p = CostRule::new(Quantity::Tokens, 1024.0, Fill::Packed, Oversized::Cut).unwrap();
        assert_eq!(
            (
                p.batch_cost(4, 5.0, 12.0),
                p.capacity(),
                p.kept(5000),
                p.kept(7)
            ),
            (12.0, 1024, 1024, 7)
        );
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(CostRule::new(Quantity::Seconds, bad, Fill::Padded, Oversized::Alone).is_err());
        }
        assert!(CostRule::new(Quantity::Tokens, 8.0, Fill::Padded, Oversized::Cut).is_err());
        let s = CostRule::new(Quantity::Seconds, 8.0, Fill::Packed, Oversized::Alone).unwrap();
        assert!(s.clone().with_quadratic(Some(0.0)).is_err());
        assert!(s.with_bucket_limits(vec![1.0, -2.0]).is_err());
    }
}

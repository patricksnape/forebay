//! Which data-parallel replica a global rank belongs to. Ranks that differ only along non-data
//! dimensions (tensor, context, pipeline, expert) must see the same items; ranks that differ along
//! any data dimension (replicate, shard / FSDP, plain dp) must see disjoint items.

/// A device mesh: named dimensions, outermost first (row-major rank layout, as torch's DeviceMesh).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mesh {
    dims: Vec<(String, u64)>,
}

impl Mesh {
    pub fn new(dims: &[(&str, u64)]) -> Self {
        assert!(dims.iter().all(|d| d.1 > 0), "mesh dimensions must be > 0");
        Mesh {
            dims: dims.iter().map(|(n, s)| (n.to_string(), *s)).collect(),
        }
    }

    pub fn world_size(&self) -> u64 {
        self.dims.iter().map(|d| d.1).product()
    }

    /// Coordinates of `rank` along each dimension.
    pub fn coords(&self, rank: u64) -> Vec<u64> {
        assert!(rank < self.world_size(), "rank {rank} outside the mesh");
        let mut r = rank;
        let mut c = vec![0; self.dims.len()];
        for (i, (_, s)) in self.dims.iter().enumerate().rev() {
            c[i] = r % s;
            r /= s;
        }
        c
    }

    /// (dp_size, dp_rank) of `rank`, flattening the named data dimensions (in mesh order). Every
    /// name must be a mesh dimension; no names = one replica.
    pub fn data_parallel(&self, rank: u64, data_dims: &[&str]) -> (u64, u64) {
        for d in data_dims {
            assert!(
                self.dims.iter().any(|(n, _)| n == d),
                "no mesh dimension {d:?}"
            );
        }
        let c = self.coords(rank);
        let (mut size, mut idx) = (1u64, 0u64);
        for (i, (n, s)) in self.dims.iter().enumerate() {
            if data_dims.contains(&n.as_str()) {
                idx = idx * s + c[i];
                size *= s;
            }
        }
        (size, idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_ranks_ignore_model_dims() {
        // pp 2 x dp 3 x tp 4 = 24 ranks.
        let m = Mesh::new(&[("pp", 2), ("dp", 3), ("tp", 4)]);
        assert_eq!(m.world_size(), 24);
        assert_eq!(m.coords(17), vec![1, 1, 1]); // 17 = 1*12 + 1*4 + 1
        let mut groups = std::collections::HashMap::<u64, Vec<u64>>::new();
        for r in 0..24 {
            let (size, idx) = m.data_parallel(r, &["dp"]);
            assert_eq!(size, 3);
            groups.entry(idx).or_default().push(r);
        }
        // Each dp index holds the 8 ranks that differ only in pp/tp.
        assert!(groups.values().all(|g| g.len() == 8));
        // 17 = (pp 1, dp 1, tp 1) and 5 = (pp 0, dp 1, tp 1): same data, different pipeline stage.
        assert_eq!(m.data_parallel(17, &["dp"]), m.data_parallel(5, &["dp"]));
        assert_ne!(m.data_parallel(17, &["dp"]), m.data_parallel(13, &["dp"]));
    }

    #[test]
    fn replicate_and_shard_both_split_data() {
        let m = Mesh::new(&[("replicate", 2), ("shard", 4), ("tp", 2)]);
        let ids: std::collections::HashSet<u64> = (0..16)
            .map(|r| m.data_parallel(r, &["replicate", "shard"]).1)
            .collect();
        assert_eq!(ids.len(), 8);
        assert_eq!(m.data_parallel(0, &[]), (1, 0));
    }
}

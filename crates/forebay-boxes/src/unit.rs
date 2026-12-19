//! Where each sample's box is: a function of its row, its draw keys and the store's index, so every box of the plan
//! is known before any chunk is read.
use std::sync::Arc;

use forebay_plan::ItemKeys;

use crate::store::MAX_AXES;
use crate::volumes::{Centres, PatchDraw, VolumeIndex, draw_patch};
use crate::zarr::WindowSpec;

/// The unit a box engine reads.
pub enum BoxUnit {
    /// Each row is a window of a grid over one array: its origin follows from the row number.
    Grid(WindowSpec),
    /// One box of `size` (D, H, W) per use of a row, centred by the label classes' odds in the row's volume.
    Boxes {
        size: [u32; 3],
        centres: Centres,
        index: Arc<Vec<VolumeIndex>>,
    },
}

/// A sample's box: its first element per axis, and for a drawn box the class and voxel it is centred on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placed {
    pub origin: [i64; MAX_AXES],
    pub class: i32,
    pub centre: [u32; 3],
}

impl BoxUnit {
    /// The box's size along each axis.
    pub fn size(&self) -> Vec<u64> {
        match self {
            BoxUnit::Grid(w) => w.size.clone(),
            BoxUnit::Boxes { size, .. } => size.iter().map(|&s| s as u64).collect(),
        }
    }

    /// What the unit's samples are called in counters: (plural, singular).
    pub fn noun(&self) -> (&'static str, &'static str) {
        match self {
            BoxUnit::Grid(_) => ("windows", "window"),
            BoxUnit::Boxes { .. } => ("patches", "patch"),
        }
    }

    /// The box of a use of `row` with draw keys `keys`.
    pub fn place(&self, row: u64, keys: &ItemKeys) -> Placed {
        let mut origin = [0i64; MAX_AXES];
        match self {
            BoxUnit::Grid(w) => {
                w.origin(row, &mut origin);
                Placed {
                    origin,
                    class: 0,
                    centre: [0; 3],
                }
            }
            BoxUnit::Boxes {
                size,
                centres,
                index,
            } => {
                let PatchDraw {
                    class,
                    centre,
                    start,
                } = draw_patch(centres, *size, &index[row as usize], keys);
                origin[..3].copy_from_slice(&start);
                Placed {
                    origin,
                    class,
                    centre,
                }
            }
        }
    }
}

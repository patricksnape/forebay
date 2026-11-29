# Driving: mmdet3d CBGS on Argoverse 2 (nuScenes stand-in: public, no account)

Canonical (mmdet3d CBGSDataset._get_sample_indices, ported in reference.py): per class the samples
containing it (D in total); every class draws int(D / C) samples with replacement from its own, so a
sample counts once per class it holds.

Data: 4 Argoverse 2 Sensor val logs, `prepare.py`: one row per annotated lidar sweep (628) with the
7 ring cameras' nearest frames, indexed in place, categories (14) as an annotation Tags set.

forebay: `Plan(weights=forebay.Balance("cats", multi=forebay.Multi.SUM), epoch_size=C x int(D / C))`, 7
`.image(column=camera)` lanes, `.offsets(row ids, range(-5, 1), groups=log, key="row",
out="sweeps")`.

Check (`python zoo/av2_cbgs/check.py DATA`, 40 epochs vs 40 CBGS draws):
| | CBGS | forebay |
|---|---|---|
| epoch length | 3,332 | 3,332 |
| uses per sample vs expected (mean abs) | 0.294 (its draws) | 0.068 |
| correlation of uses | | 0.989 |
| class occurrence in the sampled set (TV) | | 0.0008 (rarest 0.6% -> 1.4%) |
| 7 cameras vs the files at the row | | 0.85 uint8 levels |
| previous sweeps within the log | | yes |

Gaps found:
- FIXED (gap H): Balance(multi=forebay.Multi.SUM) (CBGS: per-class shares summed over a sample's classes;
  untagged samples 0). Tag counts per sample now count each tag once.
- OPEN: reading and ego-motion-compensating sweep point clouds (LoadPointsFromMultiSweeps) is a
  .python() stage; forebay gathers the sweep rows. mmdet3d uses fewer sweeps at a log start,
  forebay repeats the first with *_is_pad.
- Different (same expectation): CBGS draws its list once for all epochs; forebay per epoch.
- Camera intrinsics / extrinsics with geometric augmentation (survey: 7 repos) not covered here.

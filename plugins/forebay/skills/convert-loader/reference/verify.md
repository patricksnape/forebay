# Proving a conversion

A conversion is right when the forebay pipeline delivers the same data as the loader it replaces: the same rows
with the same labels and targets, the same pixels up to resampling differences, and the same distribution of
every random choice. [check_example.py](check_example.py) does all of it for a torchvision `ImageFolder` recipe
and runs as written:

```bash
python check_example.py path/to/imagefolder scratch_dir      # SEED=1 for a second seed
```

On the docs' toy images it prints (an RTX 2060 SUPER; every line is a check with its numbers):

```text
PASS  class names  forebay=['cat', 'dog', 'fox', 'owl']  torch=['cat', 'dog', 'fox', 'owl']
PASS  every row once per evaluation epoch  rows=256  files=256
PASS  labels per row  mismatched=0
PASS  evaluation pixels (mean abs diff < 2 levels, PSNR > 30 dB)  mean_levels=0.96  worst_max=5.0  min_psnr_db=44.0
PASS  crop area share (KS, 1% level)  ks=0.013  critical=0.023  n=9984
PASS  crop log aspect (KS, 1% level)  ks=0.017  critical=0.023  n=9984
PASS  flip rate 0.5  rate=0.502  n=9984
```

Copy it, and replace the reference transforms and the forebay pipeline with yours. The parts below say what each
check is for and how to adapt it.

## 1. Rows, labels and targets: exact

- One evaluation pass (`shuffle=forebay.Shuffle.NONE`, `last=forebay.Last.PARTIAL`) must hold every row once.
- `forebay.row_keys(ds)` maps a row to the path or id it was indexed from: compare labels **by key**, not by
  position, so the check does not depend on order. `row_keys` returns absolute paths, while an `ImageFolder`
  built from a relative root holds relative ones: normalise both with `os.path.abspath`.
- Category codes number the **sorted** values. Compare names, and check that
  the original numbers classes the same way (`ImageFolder` sorts folder names, so it does; a hand-written class
  list may not). With a labelled path template (`forebay.index.files(fields_from_path=forebay.index.IMAGE_FOLDER)`) the names are `forebay.attributes(ds).names["class"]`
  (`label` holds the codes); a string `label` column of `index.table` has its names under
  `forebay.attributes(ds).names["label"]`.
- Boxes, masks, points: compare them on the evaluation path (no random geometry) in the same coordinate frame.
  Under random geometry, apply the reference's geometry to forebay's drawn crop (`batch["crop"]`, `batch["flip"]`)
  and compare the targets exactly.
- With weights (`forebay.Balance`, `RepeatFactor`), compare per-class counts over an epoch. forebay's are exact
  expected counts, a torch `WeightedRandomSampler` scatters around them, so test that torch's counts are a plausible
  draw around forebay's (a chi-square or per-class binomial bound), not equality.

## 2. Pixels: within a tolerance

Turn the random ops off on both sides and compare image by image, in 0-255 units after undoing `Normalize`:
mean absolute difference, maximum, and PSNR. Resampling filters differ, so expect about one level of mean
difference, not zero. To match torchvision's antialiased PIL resize closely, use `dct_scaling=False` (no
reduced-scale JPEG decode) and `resize_on=forebay.ResizeOn.CPU`, and match the filter of the sizing transform
(`interpolation=forebay.Interpolation.BICUBIC` for PIL bicubic). On the GPU path the bilinear filter is footprint-averaged and
lands within one to two levels of PIL's.

Good results: mean under 2 levels, PSNR above 30 dB on every image. A mean of 5 or more levels means a different
crop, resize size, channel order or normalisation, not a filter difference: look at the worst image side by side.

**Centre crops sit up to half a pixel apart.** `forebay.CenterCrop` centres exactly; torchvision's `Resize(n)` +
`CenterCrop(m)` rounds the resized size and the crop offset to whole pixels. On real photos about 40% of images
shift by up to half an output pixel, which leaves a mean near 2.4 levels and some images above 5 (ImageNet,
128 px), against about 1 level where the two agree. To tell this from a real mismatch, resample forebay's own
reported box (`batch["crop"]`, source pixels) with PIL and compare: that isolates the filter (0.16 levels on the
same data). Report the shift as a known difference; it does not matter for accuracy.

**Which path to compare.** Compare on the CPU path (`dct_scaling=False`, `resize_on=forebay.ResizeOn.CPU`), where the
filter matches PIL closely. The default fast path (reduced-scale JPEG decode, GPU resize) is also fine for
training and evaluation: it lands within about two levels. Pick the production setting for speed, and keep the
check on the CPU path.

## 3. Random choices: by distribution

forebay draws each sample's randomness from the seed and its draw key (`batch["draw"]`, its position by default); torch from per-worker generators. The draws
cannot match one for one, so compare distributions over about 10k samples:

- **Crop boxes**: `batch["crop"]` is `(x, y, width, height)` in source pixels and `batch["flip"]` the flip, when
  the manifest has `width` and `height` columns. `forebay.index.files` and `index.table` record them for local
  JPEG, PNG and AVIF files; for remote files or WebP, give them per row in `index.table` (otherwise the crops
  come out as NaN). Compare the crop area share and log aspect against the reference's own sampler on the same
  images (`RandomResizedCrop.get_params`), with a two-sample KS test.
- **Op choices and magnitudes** (RandAugment, ColorJitter): record the reference's decisions and compare
  frequencies (total variation) and magnitudes (KS). forebay's own draws for any batch come from
  `forebay.augment.params(ops, batch["draw"], H, W)`, a dict by name: `cj_factors` (brightness,
  contrast, saturation, hue factors per sample) and `cj_order` (the order applied, 4 = skipped), and the same for
  the other ops (`geometric`, `erase`, `gamma`, `sigma`, ...). The uint8 crops behind those draws come from the same
  plan without the `.transform` stage.
- **Pixels of a random op**: apply the reference library's op to forebay's crop with forebay's draws and compare.
  `forebay.augment.reference(x, ops, batch["draw"])` applies them with torchvision v2's functional ops and matches forebay to
  about 1e-4 levels; against v1 on PIL images expect about one level (PIL rounds each step).
- **Rates**: flip, erasing, Mixup or CutMix shares within three binomial standard deviations.

Several tests at the 1% level fail by chance now and then. Rerun with another seed before calling a difference
real: a real one keeps failing, and its distance stays put as `n` grows while the critical value shrinks.

## 4. Shapes, dtypes, devices, keys

Assert what the training loop reads: `batch["image"]` shape, dtype (`uint8` from the source, `float32` after
`.transform(... Normalize)`), device, and `batch["label"]` as `int64`. The batch is a dict: if the training loop
unpacks a tuple, change the loop.

## 5. No silent replacements

An unreadable sample is replaced by another and counted in `batch["failures"]`. Assert it
is 0 on every batch of the check. For evaluation pipelines, use `.to_torch(device, max_failures=0)` (or `to_numpy`) so a
failed sample raises, or `on_failure=forebay.OnFailure.ZERO` with the metric masked by `batch["valid"]`.
`pipe.failed_samples()` lists each failed row, its file and the reason.

## Determinism and resume

Two more properties are cheap to assert and catch plan mistakes:

- The same seed gives the same rows: two fresh iterations of epoch 0 deliver identical `batch["row"]` arrays.
- Resume: take `k` steps of `pipe.epoch(0)`, save `pipe.state_dict()`, build the same pipeline again,
  `load_state_dict`, run `pipe.epoch(0)` again (it continues from the saved step) and compare its rows with an
  uninterrupted epoch.

## Other modalities

- **Video**: compare frame indices and timestamps per clip (`batch["frame"]`, `batch["start"]`) against the
  reference's sampled indices, then pixels on a deterministic clip with the same frames.
- **Audio**: compare sample-accurate start offsets and lengths; resamplers differ near Nyquist, so compare in the
  passband (or with the same rate on both sides) and report SNR.
- **Tensors** (latents, embeddings): exact, byte for byte.
- **Text**: token ids exact, against the same tokenizer.

## Report the result honestly

Print every number, not only PASS. A difference that remains after matching the filters is a finding: report its
size and cause, and say whether it can matter for training (a one-level resampling difference cannot; a wrong
class mapping or crop frame does). Never widen a tolerance until a check passes.

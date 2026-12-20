# Measuring a loader without fooling yourself

Every rule here comes from a measurement that was wrong before the rule existed. A speed-up that the
measurement invented is worse than none: it gets kept.

## Before measuring

- **An idle machine.** Check `uptime` or `machine_load()` from [scripts/measure.py](../scripts/measure.py), and
  look at what is running (`ps -eo pcpu,user,args --sort=-pcpu | head`): the load average lags by a minute and
  counts your own previous run. Another job at 400% CPU halved a CPU-decode-bound loader (4.2k against 2.5k
  images/s) with no change to it. On a shared machine, wait for other heavy processes to finish before each run,
  say so in the report, and repeat when it is quiet.
- **Data warm, or cold on purpose.** The first run over a dataset reads the disk; later runs read the page cache.
  A first run measured 125/s and the next 1,100/s, the same configuration. Read the data once first
  (`find DIR -type f -print0 | xargs -0 cat > /dev/null`), wait about 20 s for the kernel to settle, then measure.
  A dataset indexed in place is only a manifest: its files are wherever they were indexed from, and
  `forebay.row_keys(forebay.Dataset(dataset_dir))` lists them (warm those paths).
  Measure cold only when training will read cold data, and then drop or bypass the cache deliberately. Without
  root: drop the dataset's files from the cache (`posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` on each, or
  `vmtouch -e DIR`), and run under a memory cap, `systemd-run --user --wait -p MemoryMax=<process peak + cache
  allowed> -p MemorySwapMax=0 ...`. The page cache counts against the cap, so a small dataset re-reads from the
  disk as one larger than RAM would. A 4 GB dataset read twice from a SATA SSD (Crucial MX500): 0.45 then 10.2 GB/s
  uncapped, 0.50 then 0.48 GB/s under a 1 GB cap (forebay's repository: `bench/cold.py`).
- **Datasets that do not fit together.** Comparing loaders on different datasets (forebay against FFCV's own
  format, say) whose total exceeds RAM: warm each just before its loader and run that loader's repeats back to
  back. Alternating evicted pages and left reclaim running into the next run: forebay varied 8k to 18k images/s
  that way, against 17.3k to 17.9k back to back.
- **The same work on both sides.** Same batch size, output size, dtype and device, the batch consumed on the
  device. A loader that leaves batches on the host, or a torch loader without `.cuda()`, is not comparable.
- **The original at its best.** Sweep the original's `num_workers` (and `pin_memory`, `persistent_workers`) and
  report its best, not its default.

## While measuring

- **Time-boxed, with a floor.** Measure at least 10 batches and 20 seconds, whichever ends later, after a
  warm-up of 5-10 seconds. Very short runs measure batches the loader read ahead before the clock started:
  15 steps reported 23k images/s for a loader that sustains 8k.
- **Synchronise.** Wait for the device before reading the clock (`torch.cuda.synchronize()`), or asynchronous
  copies look free.
- **Repeat.** Three runs and the median; report the spread. One run is an anecdote.
- **Interleave on a shared machine.** When other jobs come and go, run the configurations in turn (baseline, A, B,
  baseline, A, B, ...) rather than all repeats of one then the next, so drift hits every configuration alike, and
  include the baseline in every round. Report the other load you saw.
- **Long enough to see the steady state.** A pipeline that slows down after its look-ahead fills, or across an
  epoch boundary, shows it only in a run longer than one epoch of a small dataset.

## How long things take

Plan the time budget: on a 12-core desktop, `forebay.tune` took about 4 minutes (25 trials), a `prime_for`
dry run about 5 minutes (sampling and codec measurement), priming 150k ImageNet images about 6 minutes, and each
three-repeat measurement about 1.5 minutes. Run anything longer than a minute in a memory-capped process.

## What to report

- Samples per second for each configuration (median and spread), the machine (CPU cores, GPU, RAM), the load,
  warm or cold, and the batch and output size.
- The RAM each adds (`ram_added_gb`) and the time to the first batch.
- `pipe.explain()`'s verdict and first findings, and whether the loop is loader-bound at all.
- For a training run: the rate **with the training step**, `measure(lambda: pipe, step=train_step)`, and the
  ceiling, `pipe.ceiling(train_step, batches=4)["samples_per_s"]`. A faster loader past the ceiling changes
  nothing.

## Changes that also change the data

Thread counts, look-ahead, staging and IO knobs (everything in `forebay.Tuning`) never change which samples arrive
or their pixels: the batches are a function of the plan and the seed. These do change the data, and need the
conversion check re-run (the convert-loader skill's verify step):

- **Priming** re-encodes and may resize (area averaging) and re-orders rows; lossy JPEG loses some detail
  (`prime_for` reports the PSNR of its verification samples).
- **Shuffle modes** (`forebay.Runs`, `forebay.Blocks`, window plans) change the order and how independent the
  samples in a batch are. Check the label mix per batch with `plan.view`.
- **Decoder and resize choices** (`jpeg=`, `resize_on=`, the sizing transforms' `interpolation=`, `dct_scaling=`) change pixels slightly.
- **Rank layout** changes rank-local batch operations (Mixup, Mosaic), not the global row sequence.

"""TRL's SFT packing vs forebay on trl-lib/tldr: the same records and completion masks, packed as tightly.

TRL tokenizes each prompt + completion as one string; forebay.ingest.tokenize encodes the prompt and the
completion apart (as a model meets them at inference). The check compares their ids and masks record by record,
then the packing: how many samples an epoch takes, and that every record is in one, whole.
python zoo/sft_trl/check.py TLDR_DIR GPT2_DIR DATA  (DATA: prepare.py's OUT)
"""

import glob
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report  # noqa: E402

import forebay_loader  # noqa: E402
import reference  # noqa: E402

tldr, gpt2, data = sys.argv[1:4]
parquet = os.path.join(tldr, "data", "train-00000-of-00001.parquet")
r = Report("sft_trl")
MAX = 1024  # TRL's max_length: ids per packed sample

# forebay's records: the shard's documents (the .idx lengths) and their loss masks.
(shard,) = glob.glob(os.path.join(data, "data", "tokens-*", "00000.bin"))
stem = os.path.splitext(shard)[0]
ids = np.fromfile(stem + ".bin", np.uint16)
loss = np.fromfile(stem + ".loss", np.uint8)
with open(stem + ".idx", "rb") as f:
    head = f.read(34)
    n_docs = int.from_bytes(head[18:26], "little")
    lens = np.frombuffer(f.read(4 * n_docs), np.int32)
starts = np.concatenate([[0], np.cumsum(lens)])

# 1. Record by record: TRL's tokenization against forebay's.
import pyarrow.parquet as pq  # noqa: E402

table = pq.read_table(parquet, columns=["prompt", "completion"]).to_pydict()
tok = reference.tokenizer(gpt2)
N = 5000
same_ids = same_text = same_mask = 0
for k in range(N):
    want, mask = reference.tokenize(tok, table["prompt"][k], table["completion"][k])
    got = ids[starts[k]:starts[k + 1]].astype(np.int64)
    if list(got) == want:
        same_ids += 1
        same_mask += list(loss[starts[k]:starts[k + 1]]) == mask
    same_text += tok.decode(got) == table["prompt"][k] + table["completion"][k] + tok.eos_token
r.check("records: forebay's ids decode to TRL's text (prompt + completion + eos)", same_text == N, records=N,
        same=same_text)
r.check("records: the same ids as TRL's (the rest merge tokens across the prompt / completion boundary)",
        same_ids / N > 0.95, records=N, same=same_ids)
r.check("records with the same ids: the same completion mask", same_mask == same_ids, records=same_ids,
        same=same_mask)

# 2. Packing: TRL's bins against forebay's, both best fit decreasing over pools of 1,000 records.
trainer = reference.trainer(parquet, gpt2, tempfile.mkdtemp())
trl_bins = trainer.train_dataset
trl_n = len(trl_bins)
trl_ids = sum(sum(s) for s in trl_bins["seq_lengths"])
r.check("TRL: every record once, cut to max_length", trl_ids == int(np.minimum(lens, MAX).sum()), ids=trl_ids)
# Every record whole, in one sample per epoch: each sample's segments (cu_seqlens) found among the records by
# their ids; the padding is a segment of pad ids of its own.
# (a record repeated in the dataset is one key, counted once per copy)
key: dict[bytes, int] = {}
copies: list[int] = []
for a, n in zip(starts[:-1], lens):
    k = key.setdefault(ids[a:a + min(n, MAX)].tobytes(), len(copies))
    if k == len(copies):
        copies.append(0)
    copies[k] += 1
copies_a = np.asarray(copies)
PAD = 50256
for name, blocks in (("pools of 1,000 records", True), ("whole epoch", False)):
    pipe = forebay_loader.pipeline(data, batch=8, max_length=MAX, blocks=blocks).to_numpy()
    count = np.zeros(len(copies_a), np.int64)
    samples = unknown = 0
    for step, b in pipe.epoch(0):
        t, cu = np.asarray(b["tokens"]).astype(np.uint16), np.asarray(b["cu_seqlens"])
        width = t.shape[1] - 1
        for slot in range(len(t)):
            if b["source_epoch"][slot] != 0:  # (the epoch's last step carries on into the next)
                continue
            samples += 1
            seg = [int(x) - slot * width for x in cu if slot * width <= x < (slot + 1) * width]
            ends = seg[1:] + [width + 1]
            for a, z in zip(seg, ends):
                piece = t[slot, a:z]
                k = key.get(piece.tobytes())
                # (padding that starts at the last id is no input, so cu_seqlens leaves it in the last record's
                # segment: try the segment without its trailing pad ids, which the record's own end id may be)
                cut = len(piece)
                while k is None and z == width + 1 and cut > 1 and piece[cut - 1] == PAD:
                    cut -= 1
                    k = key.get(piece[:cut].tobytes())
                if k is not None:
                    count[k] += 1
                elif not (piece == PAD).all():
                    unknown += 1
    r.check(f"forebay ({name}): every record whole, in one sample per epoch",
            (count == copies_a).all() and not unknown, records=n_docs, distinct=len(copies_a),
            missing=int((count < copies_a).sum()), repeated=int((count > copies_a).sum()), unknown=unknown)
    r.check(f"forebay ({name}): samples per epoch at most TRL's + 1%", samples <= 1.01 * trl_n,
            forebay=samples, trl=trl_n)
# The optimized torch loader against TRL's collator on the same packed rows.
import reference_optimized as O  # noqa: E402
import torch  # noqa: E402

packed, same = O.Packed(trl_bins), True
for k in range(20):
    rows = np.random.default_rng(k).integers(0, trl_n, 8)
    want, got = trainer.data_collator([trl_bins[int(i)] for i in rows]), packed.batch(rows)
    same &= want.keys() == got.keys() and all(
        torch.equal(v, got[c].cpu()) if isinstance(v, torch.Tensor) else v == got[c] for c, v in want.items())
r.check("optimized torch: every array == TRL's collator's", same, batches=20, keys=",".join(got))
r.gap("TRL's collator concatenates a batch's packed samples into one row (padding-free); forebay pads each sample "
      "to max_length")
r.done()

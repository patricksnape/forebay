"""`prime_for` of a pipeline whose image column is not `image`, with fields read at neighbour rows:
the copy delivers every sample as its source does."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import forebay

ROWS, EPISODE = 24, 6


def test_a_primed_copy_reads_the_same_neighbours(tmp_path: Path) -> None:
    paths = []
    for r in range(ROWS):
        rgb = np.random.default_rng(r).integers(0, 256, (24, 32, 3), np.uint8)
        paths.append(str(tmp_path / f"{r}.png"))
        Image.fromarray(rgb).save(paths[-1])
    ds = forebay.index.table(
        str(tmp_path / "ds"),
        {"photo": paths, "episode": [r // EPISODE for r in range(ROWS)], "t": list(range(ROWS))},
        file_columns={"photo": forebay.index.File()},
    ).dataset
    pipe = (
        forebay.Pipeline(
            forebay.Plan(ds, global_batch_size=4, seed=0),
            forebay.Image("photo"),
            forebay.Fields("t", rows=forebay.RowOffsets([-1, 0, 1], group="episode")),
        )
        .transform(forebay.Resize((16, 16)))
        .to_numpy()
    )
    # (verified, which reads the photos of both)
    primed = forebay.priming.prime_for(
        pipe, str(tmp_path / "primed"), codec=forebay.Codec.PNG, verify=8
    ).pipeline
    assert primed is not None
    source = forebay.source_rows(primed)
    # The copy is in the order of the epoch, so its rows are not the source's.
    assert source.tolist() != list(range(ROWS))
    seen = 0
    for _, b in primed.epoch(0):
        for i, row in enumerate(source[b["row"]].tolist()):
            first = row - row % EPISODE
            want = np.clip([row - 1, row, row + 1], first, first + EPISODE - 1)
            assert b["t"][i].tolist() == want.tolist()
            seen += 1
    assert seen == ROWS

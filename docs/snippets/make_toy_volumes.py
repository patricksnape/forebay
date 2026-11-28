# Toy CT-like volumes: data/volumes, 6 cases of 64x80x72 int16 (a bright blob = the "organ", label 1, in noise),
# ingested for Pipeline.patches.
import numpy as np

from forebay.tools.ingest_volumes import ingest

rng = np.random.default_rng(0)
cases = []
for i in range(6):
    shape = (64, 80, 72)
    z, y, x = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    c = np.array([rng.integers(20, 44), rng.integers(25, 55), rng.integers(20, 50)])
    r = rng.integers(8, 14)
    organ = ((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) < r ** 2
    img = (rng.normal(-300, 60, shape) + 400 * organ).astype(np.int16)
    cases.append((img, organ.astype(np.uint8), f"case{i}"))
ingest("data/volumes", cases, chunk=32)

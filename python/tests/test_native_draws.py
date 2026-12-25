"""The augment stages' draws in Rust (forebay_plan::augment) equal the Python reference
(params_reference): integers / booleans exactly, floats to ~1e-12 relative (transcendental functions
can differ from numpy's by an ulp)."""

import numpy as np
import pytest

import forebay as fb
import forebay.augment as A
import forebay.geometric as G


def _close(a, b, key):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (key, a.shape, b.shape)
    if a.dtype.kind in "iub":
        assert np.array_equal(a, b.astype(a.dtype)), key
    else:
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12), (key, np.abs(a - b).max())


def _cases():
    rng = np.random.default_rng(0)
    geo_sets = [
        (),
        (G.HFlip(0.5),),
        (
            G.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
            G.RandomCrop((368, 768)),
            G.HFlip(0.5),
            G.VFlip(0.1),
        ),
        (
            G.RandomAffine(
                degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=(-5, 5, -3, 3), p=0.7
            ),
        ),
        (
            G.RandomAffine(degrees=18, translate=(0.05, 0.05), scale=0.1, dist=fb.Dist.NORMAL),
            G.HFlip(0.5),
        ),
        (
            G.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8),
            G.RandomCrop((200, 300)),
            G.RandomAffine(degrees=10, shear=8, fill=(124, 116, 104)),
        ),
    ]
    aug_sets = [
        (),
        (
            A.ColorJitter(0.4, 0.4, 0.4, 0.159, asymmetric=0.2),
            A.Occlude(p=0.5, count=(1, 2), size=(50, 100)),
        ),
        (
            A.ColorJitter(0.3, 0.0, 0.2, 0.0, p=0.8, random_order=False),
            A.RandomGrayscale(0.2),
            A.RandomGamma(),
        ),
        (
            A.GaussianBlur(23, sigma=(0.1, 2.0), p=0.5),
            A.Normalize(),
            A.RandomErasing(
                0.25, scale=(0.02, 1 / 3), ratio=(0.3, 1 / 0.3), mode=fb.EraseMode.PIXEL
            ),
        ),
        (A.RandomErasing(0.9, mode=fb.EraseMode.RAND),),
        (A.RandomErasing(0.9, mode=fb.EraseMode.CONST, value=(0.1, 0.2, 0.3)),),
    ]
    for g in geo_sets:
        for a in aug_sets:
            for _ in range(3):
                # Draw keys: 64 bits.
                pos = rng.integers(-(2**63), 2**63 - 1, int(rng.integers(1, 40)), endpoint=True)
                yield g, a, pos


@pytest.mark.parametrize("case", list(_cases()))
def test_native_equals_python(case):
    g, a, pos = case
    H, W = 436, 1024
    ops = tuple(g) + tuple(a)
    if not ops:
        return
    for column in (0, 1):
        want = A.params_reference(ops, pos, H, W, column)
        got = A.params(ops, pos, H, W, column)
        assert want.keys() == got.keys()
        for k in want:
            if k == "geometric":
                if want[k] is None:
                    assert got[k] is None
                    continue
                for kk in want[k]:
                    if kk in ("fill", "affine", "ch", "cw"):
                        assert tuple(np.atleast_1d(want[k][kk])) == tuple(
                            np.atleast_1d(got[k][kk])
                        ), kk
                    else:
                        _close(want[k][kk], got[k][kk], kk)
            elif k in ("ch", "cw"):
                assert want[k] == got[k]
            else:
                _close(want[k], got[k], k)


@pytest.mark.parametrize("rows", [1, 2, 5])
def test_native_equals_python_for_samples_of_several_rows(rows):
    ops = (
        A.ColorJitter(0.5, 0.5, 0.5, 0.1, p=0.9, same_in_sample=0.7),
        A.RandomGrayscale(0.3, same_in_sample=0.7),
    )
    keys = np.random.default_rng(rows).integers(0, 2**63, 200 * rows)
    want = A.params_reference(ops, keys, 64, 64, rows=rows)
    got = A.params(ops, keys, 64, 64, rows=rows)
    assert want.keys() == got.keys()
    for k in want:
        if k in ("ch", "cw", "geometric"):
            assert want[k] == got[k]
        else:
            _close(want[k], got[k], k)

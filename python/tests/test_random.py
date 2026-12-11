"""forebay.random: the keyed generator every stage draws from, bit-exact with Rust and Triton (CPU only)."""
import numpy as np

import forebay as fb
from forebay import random as R


def test_uniform_golden_values():
    """The values the Rust test `uniform_matches_python` asserts (forebay_plan::augment::uniform)."""
    assert R.uniform(7, 3, 1) == 0.6623042795728038
    assert R.uniform(0, 1, 0) == 0.5676123378002089
    assert R.uniform(2**64 - 1, 48, 2) == 0.45747104891009926


def test_uniform_takes_int64_bit_patterns_and_every_path_agrees():
    keys = np.array([0, 1, -1, 2**63 - 1, -(2**63), 123456789012345], np.int64)
    scalar = np.array([R.uniform(int(k), 300, 5) for k in keys])
    assert np.array_equal(R.uniform(keys, 300, 5), scalar)  # (a short array: Python ints)
    assert R.uniform(-1, 48, 2) == R.uniform(2**64 - 1, 48, 2)
    many = np.concatenate([keys] * 5)  # (more than 16 keys: numpy uint64)
    assert np.array_equal(R.uniform(many, 300, 5), np.concatenate([scalar] * 5))
    assert np.array_equal(R.uniform(many.astype(np.uint64), 300, 5), np.concatenate([scalar] * 5))
    assert R.uniform(keys, 300, 5).dtype == np.float64 and np.all((scalar >= 0) & (scalar < 1))


def test_uniform_depends_on_every_input():
    base = R.uniform(7, 3, 1)
    assert len({base, R.uniform(8, 3, 1), R.uniform(7, 4, 1), R.uniform(7, 3, 2)}) == 4


def test_normal_is_box_muller_of_two_uniforms():
    keys = np.arange(40, dtype=np.int64) * 7919
    u1, u2 = R.uniform(keys, 300, 4), R.uniform(keys, 300, 5)
    want = np.sqrt(-2 * np.log(np.maximum(u1, 1e-300))) * np.cos(2 * np.pi * u2)
    assert np.array_equal(R.normal(keys, 300, 4), want)
    assert R.normal(int(keys[3]), 300, 4) == want[3]
    z = R.normal(np.arange(20000, dtype=np.int64), 300, 0)
    assert abs(z.mean()) < 0.03 and abs(z.std() - 1) < 0.03


def test_batch_draws_reads_the_draw_key_only():
    import pytest

    assert R.batch_draws({"draw": [1, 2], "position": [3, 4]}) == [1, 2]
    with pytest.raises(KeyError, match="draw_keys"):
        R.batch_draws({"position": [3, 4]})


def test_draw_keys_are_the_keys_a_pipeline_gives(tmp_path):
    from forebay import writer

    with writer.Writer(str(tmp_path / "ds"), {"x": writer.Blob()}) as w:
        w.write({"x": [np.float32(i).tobytes() for i in range(12)]})
    for draws in fb.Draws:
        plan = fb.Plan(fb.Dataset(str(tmp_path / "ds")), global_batch_size=4, seed=9, draws=draws)
        for step, b in fb.Pipeline(plan).tensor("x", fb.DType.FLOAT32, ()).to_numpy().steps():
            want = R.draw_keys(9, b["position"], draws, units=b["row"], epochs=b["epoch"])
            np.testing.assert_array_equal(b["draw"], want)
            if step == 5:
                break


def test_two_plan_seeds_give_different_draw_keys():
    pos = np.arange(32, dtype=np.int64)
    for draws in fb.Draws:
        a = R.draw_keys(0, pos, draws, units=pos, epochs=np.zeros(32, np.int64))
        b = R.draw_keys(1, pos, draws, units=pos, epochs=np.zeros(32, np.int64))
        assert a.dtype == np.int64 and not np.any(a == b)

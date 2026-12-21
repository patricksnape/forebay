"""forebay.random: the keyed generator every stage draws from, bit-exact with Rust and Triton (CPU only)."""

import numpy as np
import pytest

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
        for step, b in (
            fb.Pipeline(plan, fb.Tensor("x", dtype=fb.DType.FLOAT32, shape=())).to_numpy().steps()
        ):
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


def test_random_draws_are_its_keys_and_count_only():
    keys = R.draw_keys(3, np.arange(64))
    a, b = R.Random(keys), R.Random(keys)
    x, y = a.uniform(size=5), a.uniform(size=5)
    assert x.shape == (64, 5) and not np.array_equal(x, y)  # (each call takes the next draws)
    np.testing.assert_array_equal(
        b.uniform(size=5), x
    )  # (the same keys and count: the same values)
    # A batch row is the sample's own Random, and draw n is uniform(draw, RANDOM_OP + n // 256, n % 256).
    one = R.Random(int(keys[7]))
    first = one.uniform(size=5)
    np.testing.assert_array_equal(first, x[7])
    np.testing.assert_array_equal(
        first, [R.uniform(int(keys[7]), R.RANDOM_OP, k) for k in range(5)]
    )


def test_random_distributions_and_shapes():
    r = R.Random(R.draw_keys(0, np.arange(4096)))
    u = r.uniform(2.0, 4.0)
    assert u.shape == (4096,) and 2.0 <= u.min() and u.max() < 4.0 and abs(u.mean() - 3.0) < 0.03
    z = r.normal(1.0, 2.0, size=(3,))
    assert z.shape == (4096, 3) and abs(z.mean() - 1.0) < 0.1 and abs(z.std() - 2.0) < 0.1
    i = r.integers(3, 7, size=2)
    assert i.dtype == np.int64 and set(np.unique(i)) == {3, 4, 5, 6}
    assert set(np.unique(r.choice(5))) == {0, 1, 2, 3, 4}
    p = r.permutation(6)
    assert p.shape == (4096, 6) and (np.sort(p, axis=1) == np.arange(6)).all()
    s = R.Random(5)
    assert (
        isinstance(s.uniform(), float)
        and isinstance(s.integers(10), int)
        and isinstance(s.seed(), int)
    )


def test_random_seeds_widths():
    r = R.Random(R.draw_keys(1, np.arange(1000)))
    s63, s32 = r.seed(), r.seed(bits=32)
    assert s63.min() >= 0 and s63.max() >= 1 << 40 and s32.min() >= 0 and s32.max() < 1 << 32
    import pytest

    with pytest.raises(ValueError, match="between 1 and 63"):
        r.seed(bits=64)
    with pytest.raises(ValueError, match="one generator per sample"):
        r.numpy()


def test_random_library_generators_are_seeded_from_the_draw():
    a, b = R.Random(12345).numpy(), R.Random(12345).numpy()
    assert a.random() == b.random()
    torch = pytest.importorskip("torch")
    g1, g2 = R.Random(12345).torch(), R.Random(12345).torch()
    assert torch.equal(torch.rand(3, generator=g1), torch.rand(3, generator=g2))


def test_random_jax_keys():
    jax = pytest.importorskip("jax")
    k1, k2 = R.Random(99).jax(), R.Random(99).jax()
    assert jax.random.uniform(k1) == jax.random.uniform(k2)
    keys = R.Random(R.draw_keys(0, np.arange(8))).jax()
    assert (
        keys.shape == (8,)
        and len(set(np.asarray(jax.vmap(jax.random.uniform)(keys)).tolist())) == 8
    )


def test_seeded_reproduces_global_draws_and_restores_them():
    import random

    torch = pytest.importorskip("torch")

    def draw(key: int) -> tuple[float, float, float]:
        with R.Random(key).seeded():
            return float(torch.rand(1)), float(np.random.rand()), random.random()

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    before = (torch.random.get_rng_state(), np.random.get_state()[1].copy(), random.getstate())
    assert draw(7) == draw(7) and draw(7) != draw(8)
    assert torch.equal(torch.random.get_rng_state(), before[0])
    assert (np.random.get_state()[1] == before[1]).all() and random.getstate() == before[2]


def test_seeded_is_per_sample_on_threads():
    from concurrent.futures import ThreadPoolExecutor

    def draw(key: int) -> float:
        with R.Random(key).seeded():
            return float(np.random.rand())

    want = [draw(k) for k in range(64)]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(draw, range(64))) == want

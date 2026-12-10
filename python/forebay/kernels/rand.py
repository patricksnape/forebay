"""forebay's keyed randomness inside Triton kernels.

uniform(seed, draw, op, k) is exactly
forebay.geometric.uniform / forebay_plan::augment::uniform (splitmix64 of the key), so a custom
kernel (forebay.Kernel with forebay.kernel.SEED and DRAWS) draws like the built-in ops:
deterministic per (plan seed, sample draw key), resumable, independent of batching, and as exact
across a row's uses as `Plan(draws=)` asks.

    from forebay.kernels.rand import uniform
    u = uniform(seed, tl.load(draws + sample), 300, 0)   # float64 in [0, 1)
"""
import triton
import triton.language as tl


@triton.jit
def mix(x):
    """splitmix64's finaliser on uint64."""
    x = x + 0x9E3779B97F4A7C15
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB
    return x ^ (x >> 31)


@triton.jit
def uniform(seed, position, op, k):
    """U[0, 1) (float64) keyed by (seed, position, op, k); k < 256.

    The built-in ops use op ids
    below 256 (forebay._forebay.DrawOp): use ids from 256 up for your own."""
    # (tl.cast: op / k / seed / position may be tensors or Python ints)
    key = ((tl.cast(op, tl.uint64) << 8) | tl.cast(k, tl.uint64)) * 0x632BE59BD9B4E019
    x = mix(tl.cast(seed, tl.uint64) ^ mix(tl.cast(position, tl.uint64) ^ key))
    return (x >> 11).to(tl.float64) * (1.0 / 9007199254740992.0)

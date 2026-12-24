import jax
import jax.numpy as jnp

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=16, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(128), forebay.HFlip(), forebay.Normalize()
    )
    .to_jax(0)
)


@jax.jit
def channel_means(x: jax.Array) -> jax.Array:
    return jnp.mean(x, axis=(0, 2, 3))


for step, batch in pipe.steps():
    x, y = batch["image"], batch["label"]  # jax.Arrays on the GPU, zero-copy
    if step == 0:
        print(
            isinstance(x, jax.Array),
            x.dtype,
            x.shape,
            x.devices(),
            "|",
            y.dtype,
            y.shape,
        )
    means = channel_means(x)  # JAX orders this work after forebay's writes
    if step == 3:
        print(
            f"step {step}: channel means", [round(float(m), 2) for m in means]
        )
        break

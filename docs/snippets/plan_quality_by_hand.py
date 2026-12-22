import numpy as np

import forebay

ROWS, BATCH, EPOCHS = 20_000, 256, 20

# a table of labels alone, stored sorted by label
labels = np.sort(np.random.default_rng(0).integers(0, 10, ROWS))
forebay.index.table("data/order", {"label": labels})
plan = forebay.Plan(
    forebay.Dataset("data/order"), global_batch_size=BATCH, seed=0
)

# every sample of the first epochs, from the plan alone
view = plan.view(steps=plan.epoch_bounds(EPOCHS - 1)[1]).samples
ours = [view["row"][view["epoch"] == e] for e in range(EPOCHS)]
rng = np.random.default_rng(1)
numpy = [rng.permutation(ROWS) for _ in range(EPOCHS)]


def describe(orders: list[np.ndarray]) -> list[float]:
    """Mean over epochs: follows storage, neighbours together, class spread."""
    storage, together, spread = [], [], []
    for order in orders:
        whole = order[: ROWS // BATCH * BATCH].reshape(-1, BATCH)
        storage.append(abs(np.corrcoef(np.arange(ROWS), order)[0, 1]))
        together.append((np.diff(np.sort(whole, axis=1), axis=1) == 1).sum())
        counts = [np.bincount(labels[b], minlength=10) for b in whole]
        spread.append(np.std(counts, axis=0).mean())
    return [float(np.mean(x)) for x in (storage, together, spread)]


print("each row once per epoch:", all(len(set(o)) == ROWS for o in ours))
print(
    f"{'':8} |corr. with storage|  neighbours in a batch  std of class counts"
)
for name, orders in (("forebay", ours), ("numpy", numpy)):
    a, b, c = describe(orders)
    print(f"{name:8} {a:20.4f} {b:22.1f} {c:20.2f}")

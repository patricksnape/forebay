# Sampler / shuffle / set_epoch / DistributedSampler / drop_last, as plans. Nothing is read: plan_view only plans.
import forebay

ds = forebay.Dataset("data/ds")                                              # 256 rows


def planned(steps, batch=64, **plan):
    pipe = forebay.Pipeline(forebay.Plan(ds, batch=batch, seed=0, **plan)).image(size=32)
    return pipe.plan_view(steps=steps).samples


# shuffle=True and sampler.set_epoch(e): a fresh permutation per epoch, a pure function of (seed, epoch).
s = planned(8)
e0, e1 = (s["row"][s["epoch"] == e].tolist() for e in (0, 1))
print("epoch 0 and 1: same rows", sorted(e0) == sorted(e1), "| different order", e0 != e1)

# shuffle=False (evaluation): storage order every epoch.
s = planned(8, shuffle=forebay.Shuffle.NONE)
print("Shuffle.NONE: epoch 0 == epoch 1 ==", s["row"][:3].tolist(), "...",
      s["row"][s["epoch"] == 0].tolist() == s["row"][s["epoch"] == 1].tolist())

# DistributedSampler: every rank builds the same plan with its own rank=(size, r) and gets a slice of each global batch.
one = planned(1)["row"].tolist()
two = [planned(1, rank=(2, r))["row"].tolist() for r in range(2)]
print("global batch 64 on 2 ranks: slices of", len(two[0]), "== the 1-rank batch:", two[0] + two[1] == one)

# drop_last: with 100 per step, the default plan's 3rd step holds the last 56 rows of epoch 0 and the first 44 of
# epoch 1. Last.DROP is drop_last=True; Last.PARTIAL is drop_last=False (a smaller last batch).
for last in (forebay.Last.WRAP, forebay.Last.DROP, forebay.Last.PARTIAL):
    s = planned(4, batch=100, shuffle=forebay.Shuffle.NONE, last=last)
    print(f"{last}: step sizes", [int((s["step"] == t).sum()) for t in range(4)],
          "| epochs of step 2", sorted(set(s["epoch"][s["step"] == 2].tolist())))

"""GETs a plan issues (forebay ImageLane.read_plan: no IO) for workloads and alternatives:
cross-batch merge windows, block shuffles, a primed layout. python -m loadbench.read_plans"""
import os

from loadbench.loaders import flow, forebay_images, tracking

D = os.path.expanduser("~/.cache/claude-scratch/datasets")
STEPS = 200


def lane_of(gen):
    next(gen)
    return gen.gi_frame.f_locals["pipe"]._state["stats"]["lanes"][0]


def row(name, r):
    s = max(r["samples"], 1)
    print(f"| {name} | {r['gets'] / r['steps']:.1f} | {r['gets'] / s:.2f} | {r['reads'] / r['gets']:.1f} | "
          f"{r['fetched'] / r['gets'] / 1e6:.2f} | {max(0.0, 100 * (r['fetched'] / max(r['bytes'], 1) - 1)):.1f} |")


def report(title, gen, batch, alts=()):
    lane = lane_of(gen)
    print(f"\n### {title}\n")
    print("| plan | GETs / batch | GETs / sample | reads / GET | MB / GET | over-read % |")
    print("|---|---|---|---|---|---|")
    for w in (1, 4, 16):
        row(f"as configured, merge window {w} batch{'es' if w > 1 else ''}", lane.read_plan(STEPS, window=w))
    for sh in alts:
        for w in (1, 4, 16):
            row(f"shuffle {sh}, window {w}", lane.read_plan(STEPS, shuffle=sh, window=w))
    r = lane.read_plan(STEPS)
    print(f"| primed (rows in plan order) | {r['baked_gets'] / r['steps']:.1f} | {r['baked_gets'] / r['samples']:.2f} | "
          f"{r['reads'] / r['baked_gets']:.1f} | {r['bytes'] / r['baked_gets'] / 1e6:.2f} | 0 |")


W = f"{D}/body/w7"
report("W7 300VW JPEG frame clips (32 frames, batch 4)",
       tracking.forebay_jpeg(f"{W}/lance-jpeg", W, batch=4, frames=32, threads=2), 4,
       alts=("block:4,16",))
report("ImageNet-500 train JPEG (batch 256, global shuffle)",
       forebay_images.forebay(f"{D}/in500/train/lance", batch=256, threads=2), 256,
       alts=("runs:16", "runs:64", "block:16,64", "block:64,64", "block:64,16"))
report("Sintel flow FBZC (frame pairs + flow, batch 6)",
       flow.forebay_png(f"{D}/flow/sintel/lance-fbzc", format="fbzc", flow_codec="fbzc", augment=False), 6,
       alts=("block:2,64",))

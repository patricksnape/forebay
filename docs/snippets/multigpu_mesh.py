import os
from typing import Any

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

import forebay

WORLD = 4


def worker(rank: int, out: Any) -> None:
    """Plan one step on process `rank` and put what it reads on the queue
    `out`."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29533")
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    # A 2 x 2 mesh: 2-way data parallel times 2-way tensor parallel.
    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
    size, dp_rank = forebay.data_parallel(mesh, data=["dp"])
    view = (
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset("data/shapes/ds"),
                global_batch_size=8,
                seed=0,
                world_size=size,
                rank=dp_rank,
            ),
            forebay.Image(),
        )
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
        .view(steps=1)
    )
    out.put((rank, size, dp_rank, view.samples["row"].tolist()))
    dist.destroy_process_group()


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, q)) for r in range(WORLD)]
    for p in procs:
        p.start()
    for rank, size, dp_rank, rows in sorted(q.get() for _ in procs):
        print(
            f"process {rank}: data-parallel size {size}, rank {dp_rank}, reads rows {rows}"
        )
    for p in procs:
        p.join()

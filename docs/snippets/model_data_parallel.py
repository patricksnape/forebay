import os

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

import forebay


def worker(rank: int, world: int) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29511")
    dist.init_process_group("gloo", rank=rank, world_size=world)
    # A 2 x 2 mesh: 2-way data parallel times 2-way tensor parallel.
    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
    size, dp_rank = forebay.data_parallel(mesh, ["dp"])
    plan = forebay.Plan(
        forebay.Dataset("data/ds"),
        global_batch_size=64,
        seed=0,
        world_size=size,
        rank=dp_rank,
    )
    rows = (
        forebay.Pipeline(plan)
        .image()
        .transform(forebay.RandomResizedCrop(32), forebay.HFlip())
        .plan_view(steps=1)
        .samples["row"][:3]
        .tolist()
    )
    out = [None] * world
    dist.all_gather_object(out, (rank, dp_rank, plan.local_batch_size, rows))
    if rank == 0:
        for o in out:
            print(
                "rank %d: dp rank %d of %d, local batch %d, first rows %s"
                % (o[0], o[1], size, o[2], o[3])
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4)

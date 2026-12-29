"""The zoo's entries and the arguments each `bench.py` takes, relative to one data root.

Used by `zoo/run.py` (run them here) and `bench/modal/runbook.py` (run them on Modal), so the two never drift.
Several indexes store absolute source paths, so the data must sit at the root it was indexed under (on Modal the
container links that root to its copy).

`ENTRIES[name]` is the bench's argument list; `{root}` stands for the data root. `PRIMED[name]` names the argument
that is a primed dataset's directory: `bench.py` primes into it when it is absent, so a fresh directory there
measures priming on this machine.
"""
from __future__ import annotations

import os

#: The root the zoo's datasets were prepared and indexed under.
DEFAULT_ROOT = os.path.expanduser("~/.cache/claude-scratch")

ENTRIES: dict[str, list[str]] = {
    # CPU JPEG decode group
    "image_cls_timm": ["{root}/datasets/in500/train/folder", "{root}/datasets/zoo/in500-index",
                       "{root}/datasets/zoo/in500-cls-primed3"],
    "clip_wds": ["{root}/datasets/zoo/coco-wds", "{root}/datasets/zoo/coco-wds-baked"],
    "metric_learning": ["{root}/datasets/in500/train/folder", "{root}/datasets/zoo/in500-index",
                        "{root}/datasets/zoo/in500-ml-primed3"],
    "ssl_dinov2": ["{root}/datasets/in500/train/folder", "{root}/datasets/zoo/in500-index",
                   "{root}/datasets/zoo/in500-dino-primed", "{root}/dinov2-upstream"],
    "scenes_vggt": ["{root}/datasets/wildrgbd/cellphone/scenes", "{root}/datasets/zoo/wildrgbd/index",
                    "{root}/datasets/zoo/wildrgbd/primed", "{root}/vggt-upstream"],
    "detection_lvis": ["{root}/datasets/zoo/lvis-val2017"],
    "detection_yolo": ["{root}/datasets/zoo/yolo-lvis"],
    "sd_kohya": ["{root}/datasets/zoo/kohya-lvis"],
    "landmarks_rwsa": ["{root}/datasets/wflw/lance", "{root}/datasets/wflw", "{root}/rwsa-upstream",
                       "{root}/wflw-meta/train.tsv", "{root}/datasets/wflw/root"],
    "cinic10_lance": ["{root}/datasets/lance-recipes/cinic/test.lance", "{root}/datasets/lance-recipes/cinic/bake"],
    "flickr8k_clip": ["{root}/datasets/lance-recipes/flickr8k/flickr8k.lance",
                      "{root}/datasets/lance-recipes/flickr8k/bake"],
    # GPU / PCIe group
    "flow_raft": ["{root}/datasets/flow/sintel", "{root}/roofline-sintel", "{root}/datasets/zoo/sintel-raft-primed2"],
    "medical_monai": ["{root}/datasets/medical/Task09_Spleen", "{root}/datasets/zoo/spleen-m5"],
    # video
    "video_multiview": ["{root}/datasets/k400/val320g05", "{root}/datasets/zoo/k400-g05-index",
                        "{root}/datasets/k400/ingested/val320g05"],
    "faces_star": ["{root}/datasets/body/w7/lance", "{root}/datasets/body/w7"],
    "lerobot_pusht": ["{root}/datasets/zoo/lerobot/pusht", "{root}/datasets/zoo/pusht-frames"],
    "s2v_talkverse": ["{root}/datasets/zoo/s2v_talkverse6", "{root}/ext/TalkVerse",
                      "{root}/datasets/zoo/s2v_talkverse6-primed"],
    "t2v_wan": ["{root}/datasets/zoo/t2v_wan", "{root}/mediabatch/kohya-ss_musubi-tuner"],
    # the rest
    "asr_lhotse": ["{root}/datasets/librispeech/lance-train-clean-100", "{root}/datasets/librispeech"],
    "av2_cbgs": ["{root}/datasets/zoo/av2-index", "{root}/datasets/zoo/av2-primed"],
    "ava256": ["{root}/datasets/zoo/ava256/20230405--1635--AAN112/decoder", "{root}/datasets/zoo/ava256-index",
               "{root}/datasets/zoo/ava256-baked"],
    "mnist_from_loader": ["{root}/datasets/zoo/mnist", "{root}/datasets/zoo/mnist-forebay"],
    # language models (their own environment: zoo/requirements-llm.txt)
    "lm_nanogpt": ["{root}/datasets/zoo/tinystories-gpt2"],
    "lm_megatron": ["{root}/datasets/zoo/tinystories-gpt2"],
    "sft_trl": ["{root}/datasets/zoo/tldr/tldr", "{root}/datasets/zoo/tldr/gpt2", "{root}/datasets/zoo/tldr-gpt2"],
    # (its own environment: zoo/requirements-llamafactory.txt)
    "vlm_llamafactory": ["{root}/datasets/zoo/coco-chat", "{root}/datasets/zoo/coco-chat-primed", "{root}/qwen2.5-vl-3b",
                         "{root}/llamafactory-upstream"],
    # synthetic entries added in v0.1.0 testing (self-contained prepare.py)
    "geo_torchgeo": ["{root}/datasets/zoo/geo_torchgeo"],
    "weather_zarr": ["{root}/datasets/zoo/weather_zarr"],
    "pc_pointcept": ["{root}/datasets/zoo/pc_pointcept"],
    "track_cotracker": ["{root}/datasets/zoo/track_cotracker"],
    "video_sam2": ["{root}/datasets/zoo/video_sam2"],
    "wm_action_video": ["{root}/datasets/zoo/wm_action_video"],
}

PRIMED: dict[str, int] = {"image_cls_timm": 2, "clip_wds": 1, "metric_learning": 2, "ssl_dinov2": 2, "scenes_vggt": 2,
                          "cinic10_lance": 1,
                          "flickr8k_clip": 1, "flow_raft": 2, "s2v_talkverse": 2, "ava256": 2,
                          "vlm_llamafactory": 1}


def args(name: str, root: str = DEFAULT_ROOT) -> list[str]:
    """`name`'s bench arguments under data root `root`."""
    return [a.format(root=root.rstrip("/")) for a in ENTRIES[name]]

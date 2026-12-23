"""Optional arguments are given by name, and the declarations still copy, pickle and replace."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import pickle
from pathlib import Path
from typing import Any

import pytest

import forebay
from forebay import writer

#: What each call takes by position: the arguments it needs, or the first when it needs none.
#: `index.table` takes its rows, and `writer.Tensor` its shape, as the second.
BY_POSITION: dict[Any, tuple[str, ...]] = {
    forebay.Plan: ("dataset",),
    forebay.Dataset: ("dataset_dir",),
    forebay.Pack: ("pack_dir",),
    forebay.Image: ("column",),
    forebay.Video: ("column",),
    forebay.Audio: ("column",),
    forebay.ClipAudio: ("rate",),
    forebay.Tokens: ("name",),
    forebay.Tensor: ("column",),
    forebay.Target: ("role",),
    forebay.Python: ("fn",),
    forebay.Rows: ("within",),
    forebay.Clips: ("frames",),
    forebay.Spans: ("seconds",),
    forebay.Boxes: ("size",),
    forebay.Grid: ("column",),
    forebay.TokenWindows: ("n",),
    forebay.Tile: ("seconds",),
    forebay.RowOffsets: ("deltas", "group"),
    forebay.Foreground: ("column",),
    forebay.ByClass: ("column",),
    forebay.Buckets: ("sizes",),
    forebay.Budget: ("seconds",),
    forebay.prime: ("source", "dataset_dir"),
    forebay.index.files: ("manifest_dir", "file_paths"),
    forebay.index.table: ("manifest_dir", "rows"),
    forebay.index.shards: ("manifest_dir", "shards_dir"),
    forebay.index.lance: ("manifest_dir", "lance_dir"),
    forebay.index.tfrecord: ("manifest_dir", "file_paths"),
    forebay.index.lines: ("manifest_dir", "file_paths"),
    forebay.index.tokens: ("manifest_dir", "file_paths"),
    forebay.ingest.tokenize: ("dataset_dir", "text_paths", "tokenizer"),
    forebay.ingest.from_loader: ("dataset_dir", "loader", "schema"),
    forebay.index.union: ("manifest_dir", "datasets"),
    forebay.ingest.images: ("dataset_dir", "images_dir"),
    forebay.ingest.tensors: ("dataset_dir", "tensor_paths"),
    forebay.ingest.parquet: ("dataset_dir", "parquet_paths", "blobs"),
    forebay.ingest.video: ("dataset_dir", "media_paths"),
    forebay.ingest.volumes: ("dataset_dir", "cases"),
    forebay.ingest.msd_cases: ("task_dir",),
    forebay.index.File: ("offset",),
    forebay.index.Template: ("pattern",),
    forebay.ingest.Chat: ("column",),
    forebay.ingest.Preference: ("prompt",),
    forebay.index.FloatList: ("name",),
    writer.Writer: ("dataset_dir", "schema"),
    writer.write: ("dataset_dir", "schema", "batches"),
    writer.build_pack: ("pack_dir", "images_dir"),
    writer.encode_blob: ("data",),
    writer.Tensor: ("dtype", "shape"),
    writer.Image: ("codec",),
    writer.Video: ("fps",),
    writer.Audio: ("rate",),
    writer.Volume: ("label",),
}


@pytest.mark.parametrize("call", BY_POSITION, ids=lambda c: f"{c.__module__}.{c.__name__}")
def test_optional_arguments_are_named(call: Any) -> None:
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    params = inspect.signature(call).parameters.values()
    assert tuple(p.name for p in params if p.kind in kinds) == BY_POSITION[call]


def test_declarations_copy_pickle_and_replace(tmp_path: Path) -> None:
    ds = forebay.index.table(tmp_path, {"x": [1, 2]}).dataset
    plan = forebay.Plan(ds, global_batch_size=2, where="x > 0")
    for spec in (
        ds,
        plan,
        forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(3,)),
        forebay.Clips(8, stride=2, tile=forebay.Tile(2.0, stride=1.0)),
        writer.Tensor("float32", (3,), codec=forebay.Codec.FBZC),
    ):
        assert copy.copy(spec) == spec
        assert copy.deepcopy(spec) == spec
        assert pickle.loads(pickle.dumps(spec)) == spec
        assert dataclasses.replace(spec) == spec  # type: ignore[type-var]
    assert dataclasses.replace(plan, seed=3).seed == 3
    assert dataclasses.replace(ds, region="eu-west-1").region == "eu-west-1"

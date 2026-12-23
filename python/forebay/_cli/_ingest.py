"""`forebay ingest`: datasets written from existing data."""

from __future__ import annotations

import argparse
import itertools

from forebay._cli._parser import Command, Leaf, classes_option, member, paths, print_indexed
from forebay.options import Codec, Encoder

_DATASET_DIR = "where to write the dataset"


def _seed(text: str) -> int | None:
    return None if text == "none" else int(text)


def _seed_option(p: Leaf) -> Leaf:
    return p.option(
        "seed",
        "the seed of the order the rows are written in, or none to keep the input's",
        type=_seed,
        default=0,
    )


def _overwrite(p: Leaf) -> Leaf:
    return p.flag("overwrite", "replace the dataset at DATASET_DIR (without it, that is an error)")


def _images(a: argparse.Namespace) -> None:
    from forebay import ingest

    print_indexed(
        a,
        ingest.images(
            a.dataset_dir,
            a.images_dir,
            classes=a.classes,
            seed=a.seed,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
        ),
    )


def _tensors(a: argparse.Namespace) -> None:
    from forebay import ingest

    print_indexed(
        a,
        ingest.tensors(
            a.dataset_dir,
            paths(a.tensor_paths),
            keys=a.keys,
            seed=a.seed,
            rows_per_batch=a.rows_per_batch,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
        ),
    )


def _parquet(a: argparse.Namespace) -> None:
    from forebay import ingest

    print_indexed(
        a,
        ingest.parquet(
            a.dataset_dir,
            paths(a.parquet_paths),
            a.blobs,
            key=a.key,
            rows_per_batch=a.rows_per_batch,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
        ),
    )


def _video(a: argparse.Namespace) -> None:
    from forebay import ingest

    print_indexed(
        a,
        ingest.video(
            a.dataset_dir,
            paths(a.media_paths),
            classes=a.classes,
            seed=a.seed,
            gop=a.gop,
            short_side=a.short_side,
            encoder=a.encoder,
            transcode_audio=a.transcode_audio,
            ffmpeg=a.ffmpeg,
            workers=a.workers,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
        ),
    )


def _volumes(a: argparse.Namespace) -> None:
    from forebay import ingest

    print_indexed(
        a,
        ingest.volumes(
            a.dataset_dir,
            itertools.islice(ingest.msd_cases(a.task_dir, split=a.split), a.limit),
            chunk=a.chunk,
            level=a.level,
            frame_kb=a.frame_kb,
            image_threshold=a.image_threshold,
            rows_per_batch=a.rows_per_batch,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
        ),
    )


def _tokenize(a: argparse.Namespace) -> None:
    from forebay import ingest

    column: str | ingest.Chat = a.column or "text"
    if a.chat:
        column = ingest.Chat(a.column) if a.column else ingest.Chat()
    print_indexed(
        a,
        ingest.tokenize(
            a.dataset_dir,
            paths(a.text_paths),
            a.tokenizer,
            column=column,
            prompt=a.prompt,
            eos=a.eos,
            shard_mb=a.shard_mb,
            threads=a.threads,
            root_dir=a.root_dir,
            overwrite=a.overwrite,
        ),
    )


def add(commands: Command) -> None:
    """Add `forebay ingest`."""
    g = commands.group(
        "ingest",
        "copy existing data into a new dataset",
        "Write a new dataset from existing data: many small files packed into one, formats that "
        "cannot be read in place, or media encoded again. 'forebay index' leaves the data where it "
        "is instead.",
    )
    p = g.leaf(
        "images", _images, "images, with one directory per class", python="forebay.ingest.images"
    )
    p.positional("dataset_dir", _DATASET_DIR)
    p.positional("images_dir", "the directory that holds one directory per class")
    classes_option(p)
    _seed_option(p).endpoint()
    _overwrite(p).json()

    p = g.leaf("tensors", _tensors, ".safetensors files, such as cached latents",
               python="forebay.ingest.tensors")  # fmt: skip
    p.positional("dataset_dir", _DATASET_DIR)
    p.positional("tensor_paths", "files, directories or a quoted glob", many=True)
    p.several("keys", "KEY", "the tensors to write (default: all)")
    p.option("rows_per_batch", "how many files are read at a time", type=int, default=64,
             metavar="N")  # fmt: skip
    _seed_option(p).endpoint()
    _overwrite(p).json()

    p = g.leaf(
        "parquet",
        _parquet,
        "Parquet files that hold media (needs pyarrow)",
        python="forebay.ingest.parquet",
    )
    p.positional("dataset_dir", _DATASET_DIR)
    p.positional("parquet_paths", "files or a quoted glob", many=True)
    p.several("blobs", "COLUMN", "the columns of media (required)", required=True)
    p.option("key", "the column that names the rows", metavar="COLUMN")
    p.option("rows_per_batch", "how many rows are read at a time", type=int, default=1024,
             metavar="N")  # fmt: skip
    p.endpoint()
    _overwrite(p).json()

    p = g.leaf("video", _video, "video and audio files, as they are or encoded again",
               python="forebay.ingest.video")  # fmt: skip
    p.positional("dataset_dir", _DATASET_DIR)
    p.positional(
        "media_paths",
        "directories, files or a quoted glob. The first folder below a directory is the class of "
        "the files in it: give the directory that holds the class folders, not the folders",
        many=True,
    )
    classes_option(p)
    p.option("gop", "encode the video again with a keyframe every so many seconds", type=float,
             metavar="SECONDS")  # fmt: skip
    p.option("short_side", "encode the video again with its short side scaled down to this",
             type=int, metavar="PIXELS")  # fmt: skip
    p.option("encoder", "what encodes the video: x264 or nvenc (default: x264)",
             type=member(Encoder))  # fmt: skip
    p.option("transcode_audio", "encode audio that forebay cannot decode as flac or aac",
             type=member(Codec), metavar="CODEC")  # fmt: skip
    p.option("ffmpeg", "the ffmpeg program", default="ffmpeg", metavar="PATH")
    p.option("workers", "how many files are read at once (default: one per core, at most 8)",
             type=int, metavar="N")  # fmt: skip
    _seed_option(p).endpoint()
    _overwrite(p).json()

    p = g.leaf(
        "volumes",
        _volumes,
        "3D images with label maps, from a Medical Segmentation Decathlon task",
        python="forebay.ingest.volumes, which also takes other cases and a preprocess function",
    )
    p.positional("dataset_dir", _DATASET_DIR)
    p.positional("task_dir", "the task's directory, which holds dataset.json")
    p.option("split", "the list of dataset.json to read", default="training")
    p.option("limit", "write the first N cases only", type=int, metavar="N")
    p.option("chunk", "the length of a chunk's sides, in voxels", type=int, default=32)
    p.option("level", "the Zstandard compression level", type=int, default=3)
    p.option("frame_kb", "the size of a compression frame, in KiB", type=int, default=16)
    p.option("image_threshold", "center background boxes only where the image is above this",
             type=float, metavar="VALUE")  # fmt: skip
    p.option("rows_per_batch", "how many volumes are in memory at a time", type=int, default=4,
             metavar="N")  # fmt: skip
    p.endpoint()
    _overwrite(p).json()

    p = g.leaf(
        "tokenize",
        _tokenize,
        "text or chats, as token files",
        python="forebay.ingest.tokenize, which also takes chat templates, images and preference "
        "pairs",
    )
    p.positional("dataset_dir", "the local directory to write the token files and manifest into")
    p.positional("text_paths", ".jsonl, .jsonl.gz, .parquet or .txt files, or a quoted glob",
                 many=True)  # fmt: skip
    p.positional("tokenizer", "a Hugging Face hub id, or a tokenizer.json or its directory")
    p.option("column", "the field that holds the text (default: text, or messages with --chat)",
             metavar="FIELD")  # fmt: skip
    p.flag("chat", "the field holds chat messages: count the assistant's turns in the loss")
    p.option("prompt", "the field of the prompt, which the loss leaves out", metavar="FIELD")
    p.option("eos", "the id appended to every document", type=int, metavar="ID")
    p.option("shard_mb", "the size of each token file, in MiB", type=int, default=1024,
             metavar="MB")  # fmt: skip
    p.option("threads", "how many threads tokenize (0: one per core)", type=int, default=0,
             metavar="N")  # fmt: skip
    p.root_dir()
    _overwrite(p).json()

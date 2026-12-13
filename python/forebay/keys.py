"""The keys forebay writes into batches and samples, by what they describe.

Every batch carries forebay's bookkeeping ([`Meta`][forebay.keys.Meta]); each lane adds the keys of its own
([`ImageKey`][forebay.keys.ImageKey], [`VideoKey`][forebay.keys.VideoKey], ...), and a `.python` function's samples
carry [`SampleKey`][forebay.keys.SampleKey]. A pipeline reserves the keys of the lanes it runs: a dataset column,
a `.fields(...)` name or a stage output of the same name is refused when the pipeline is built, and a `.map` that
removes or replaces one fails on the first batch. The members are strings, so `batch["row"]` and
`batch[forebay.keys.Meta.ROW]` are the same key.

Keys derived from a column's name come from functions: [`length_of`][forebay.keys.length_of] (`<column>_len`),
[`is_pad_of`][forebay.keys.is_pad_of] (`<out>_is_pad`), [`is_null_of`][forebay.keys.is_null_of]
(`<column>_is_null`), [`offsets_of`][forebay.keys.offsets_of] (`<column>_offsets`) and
[`camera_key`][forebay.keys.camera_key] (`<camera>.<key>`).
"""

from __future__ import annotations

from enum import StrEnum

__all__ = ["Meta", "ImageKey", "VideoKey", "AudioKey", "PatchKey", "TokenKey", "SampleKey", "length_of",
           "is_pad_of", "is_null_of", "offsets_of", "camera_key"]


class Meta(StrEnum):
    """forebay's bookkeeping, in every batch."""

    ROW = "row"
    """Each sample's dataset row (int64)."""
    POSITION = "position"
    """Each sample's position in the plan's stream (int64)."""
    EPOCH = "epoch"
    """Each sample's epoch (int64)."""
    DRAW = "draw"
    """Each sample's draw key, which its random draws derive from (int64)."""
    FAILURES = "failures"
    """Samples of the batch that failed to read or decode and were replaced (a count)."""
    SKIPPED = "skipped"
    """Samples the lane skipped (a count)."""
    STEP = "step"
    """The step a sample belongs to (`Pipeline.item_at`)."""


class ImageKey(StrEnum):
    """The image lane's keys."""

    LABEL = "label"
    """Each sample's label: the dataset's `label` column (patches: the label volume)."""
    CROP = "crop"
    """Each image's crop box in its source pixels."""
    FLIP = "flip"
    """Whether each image was flipped (when a flip is drawn)."""
    UNIT = "unit"
    """Each clip's unit (`Clips` plans)."""
    BUCKET = "bucket"
    """The batch's size bucket (bucketed plans)."""
    IMAGE_SIZE = "image_size"
    """Each image's size after a short-edge crop."""


class VideoKey(StrEnum):
    """The video lane's keys."""

    VIDEO = "video"
    """The clips' frames (one video column; with several, each camera's column)."""
    AUDIO = "audio"
    """The clips' audio (`.audio()` after `.video()`)."""
    LABEL = "label"
    """Each sample's label: the dataset's `label` column (patches: the label volume)."""
    FRAME = "frame"
    """Each clip's frame indices (-1 for padding)."""
    CROP = "crop"
    """Each clip's crop box."""
    START = "start"
    """Each clip's start, in seconds."""
    SHORT = "short"
    """Clips shorter than asked for (a count)."""
    REPLACED = "replaced"
    """Failed clips replaced, whole, by another clip of the batch, as (slot, source slot) pairs."""
    UNIT = "unit"
    """Each clip's unit."""
    BUCKET = "bucket"
    """The batch's size bucket."""


class AudioKey(StrEnum):
    """The audio lane's keys."""

    AUDIO = "audio"
    """The clips' samples."""
    LENGTH = "length"
    """Each clip's samples before padding."""
    BUCKET = "bucket"
    """The batch's duration bucket."""
    REPLACED = "replaced"
    """Failed clips replaced, whole, by another clip of the batch, as (slot, source slot) pairs."""


class PatchKey(StrEnum):
    """The patch lane's keys."""

    IMAGE = "image"
    """The patches' image volumes."""
    LABEL = "label"
    """Each sample's label: the dataset's `label` column (patches: the label volume)."""
    CENTRE = "centre"
    """Each patch's centre voxel."""
    START = "start"
    """Each patch's first voxel."""
    CLASS = "class"
    """The class each patch was centred on."""
    REPLACED = "replaced"
    """Failed patches replaced, whole, by another patch of the batch, as (slot, source slot) pairs."""


class TokenKey(StrEnum):
    """The token lane's keys."""

    TOKENS = "tokens"
    """The windows' ids."""
    SOURCE = "source"
    """Each window's source."""
    WINDOW = "window"
    """Each window's number in its source (packing: its bin in the source's epoch)."""
    SOURCE_EPOCH = "source_epoch"
    """Each window's pass over its source."""
    LOSS_MASK = "loss_mask"
    """Which targets count in the loss."""
    CU_SEQLENS = "cu_seqlens"
    """Segment offsets in the flattened inputs."""
    MAX_SEQLEN = "max_seqlen"
    """The longest segment."""
    SEGMENT_IDS = "segment_ids"
    """Each input's segment."""
    POSITION_IDS = "position_ids"
    """Each input's position in its segment."""


class SampleKey(StrEnum):
    """The keys of a `.python` function's sample, besides `Meta`'s row, position, epoch and draw."""

    COPY = "copy"
    """Which use of its row in the epoch the sample is."""
    READ = "read"
    """`read(rows, columns)`: reads other rows' columns."""


def length_of(column: str) -> str:
    """The key of a column's lengths: `<column>_len`.

    Ragged tensors, tensors attached to video, list fields and a decoder's ragged outputs carry one.

    Args:
        column: The column."""
    return f"{column}_len"


def is_pad_of(out: str) -> str:
    """The key of an offsets stage's padding mask: `<out>_is_pad`.

    Args:
        out: The stage's output key."""
    return f"{out}_is_pad"


def is_null_of(column: str) -> str:
    """The key of a field's null mask: `<column>_is_null`.

    `Pipeline.fields` delivers it beside an integer or bool column that holds nulls: True where the value is
    missing (the column's own value there is 0).

    Args:
        column: The field's column."""
    return f"{column}_is_null"


def offsets_of(column: str) -> str:
    """The key of a ragged output's offsets: `<column>_offsets`.

    A ragged output (a list field, a decoder's ragged output) holds every sample's rows end to end; its offsets
    are `B + 1` int64 values from 0, so sample `i` is `batch[column][offsets[i]:offsets[i + 1]]`.

    Args:
        column: The ragged output's key."""
    return f"{column}_offsets"


def camera_key(camera: str, key: str) -> str:
    """The key of one camera's (or one lane's) copy of a key: `<camera>.<key>`.

    Args:
        camera: The camera's (or lane's) column.
        key: The key."""
    return f"{camera}.{key}"

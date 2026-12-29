"""The names of the entries that forebay writes into batches.

Every batch has the entries in [`Meta`][forebay.keys.Meta], and each engine adds its own, such as
those in [`ImageKey`][forebay.keys.ImageKey]. The members are strings, so `batch["row"]` and
`batch[forebay.keys.Meta.ROW]` are the same.

Entries that belong to one of your columns are named after it, joined to it with `_`. Functions such
as [`length_of`][forebay.keys.length_of] return these names:

```python
offsets = batch[forebay.keys.offsets_of("history")]  # batch["history_offsets"]
crop = batch[forebay.keys.meta_of("rgb", forebay.keys.ImageKey.CROP)]  # batch["rgb_crop"]
```

A derived name that is also a column of the dataset raises when the pipeline is made, naming both.

Your own columns and stages cannot use a name that the pipeline's engines write. A `.map` function
must keep these entries as they are."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "Meta",
    "ImageKey",
    "VideoKey",
    "AudioKey",
    "PatchKey",
    "TokenKey",
    "SampleKey",
    "length_of",
    "is_pad_of",
    "is_null_of",
    "offsets_of",
    "camera_key",
    "meta_of",
    "field_of",
    "dim_of",
    "attention_mask_of",
    "tokens_of",
    "token_type_ids_of",
    "kept_of",
]


class Meta(StrEnum):
    """forebay's bookkeeping, in every batch (`step` and `valid` where noted)."""

    ROW = "row"
    """Each sample's dataset row (int64)."""
    POSITION = "position"
    """Each sample's position in the plan's stream (int64)."""
    EPOCH = "epoch"
    """Each sample's epoch (int64)."""
    DRAW = "draw"
    """Each sample's draw key, which its random draws derive from (int64)."""
    FAILURES = "failures"
    """Samples of the batch that failed to read or decode (a count)."""
    STEP = "step"
    """The step a sample belongs to (`Pipeline.item_at`)."""
    VALID = "valid"
    """Whether each sample holds its data (bool, on the output device, like the label).

    False for a failed sample that was set to zero. Present only with
    `to_torch(on_failure=forebay.OnFailure.ZERO)` or `REPLACE_OR_ZERO` (or the same argument of the
    other `to_*` methods): mask the loss with it."""


#: The failed slots an engine set to zero; becomes `Meta.VALID`.
_ZEROED = "_zeroed"
#: In place of a step whose every sample failed: how many it had. A step nearby replaces it.
_LOST = "_lost"
#: Beside `_LOST`: the step's keys and its bucket, which the one that replaces it must share.
_LIKE = "_like"
#: Beside `_LOST`: the error of a Python function that failed on every sample.
_CAUSE = "_cause"


class ImageKey(StrEnum):
    """The image engine's keys."""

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
    """The video engine's keys."""

    VIDEO = "video"
    """The clips' frames (one video column; with several, each camera's column)."""
    AUDIO = "audio"
    """The clips' audio (`forebay.Video(audio=forebay.ClipAudio())`)."""
    FRAME = "frame"
    """Each clip's frame indices (-1 for padding)."""
    CROP = "crop"
    """Each clip's crop box."""
    FLIP = "flip"
    """Whether each clip was mirrored (with an `HFlip` transform)."""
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
    """The audio engine's keys."""

    AUDIO = "audio"
    """The clips' samples."""
    LENGTH = "length"
    """Each clip's samples before padding."""
    START = "start"
    """Where each clip starts in its row, in seconds: under `Spans(seconds=)`, the span the plan
    drew; otherwise 0."""
    START_SAMPLE = "start_sample"
    """The same position in samples, at the source's rate."""
    BUCKET = "bucket"
    """The batch's duration bucket."""
    REPLACED = "replaced"
    """Failed clips replaced, whole, by another clip of the batch, as (slot, source slot) pairs."""


class PatchKey(StrEnum):
    """The patch engine's keys."""

    IMAGE = "image"
    """The patches' image volumes."""
    LABEL = "label"
    """The patches' label volumes."""
    CENTER = "center"
    """Each patch's center voxel."""
    START = "start"
    """Each patch's first voxel."""
    CLASS = "class"
    """The class each patch was centred on."""
    REPLACED = "replaced"
    """Failed patches replaced whole by another patch of the batch, as (slot, source slot) pairs."""


class TokenKey(StrEnum):
    """The token engine's keys."""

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


def dim_of(column: str, axis: int) -> str:
    """`<column>_dim<axis>`: the column of each row's length on `axis` of a tensor varying there.

    `forebay.writer.Tensor` records it for every `None` axis past the first.

    Args:
        column: The tensor column.
        axis: The axis, from 0."""
    return f"{column}_dim{axis}"


def is_pad_of(key: str) -> str:
    """The key of an offsets stage's padding mask: `<key>_is_pad`.

    Args:
        key: The stage's output key."""
    return f"{key}_is_pad"


def mask_of(column: str) -> str:
    """The key of the masks of an image's patches: `<column>_mask`.

    See [`Pipeline.block_masks`][forebay.Pipeline.block_masks]. Bool `[B, patches]`, True for a
    masked patch.

    Args:
        column: The image's key."""
    return f"{column}_mask"


def count_of(mask: str) -> str:
    """The key of how many values of a mask are True: `<mask>_count`.

    Int64 `[B]`, in host memory on every device, so reading it does not wait for the GPU.

    Args:
        mask: The mask's key ([`mask_of`][forebay.keys.mask_of])."""
    return f"{mask}_count"


def is_null_of(column: str) -> str:
    """The key of a field's null mask: `<column>_is_null`.

    `Fields` delivers it beside an integer or bool column that holds nulls: True where the value is
    missing (the column's own value there is 0).

    Args:
        column: The field's column."""
    return f"{column}_is_null"


def offsets_of(column: str) -> str:
    """The key of a ragged output's offsets: `<column>_offsets`.

    A ragged output (a list field, a decoder's ragged output) holds every sample's rows end to end;
    its offsets are `B + 1` int64 values from 0, so sample `i` is
    `batch[column][offsets[i]:offsets[i + 1]]`.

    Args:
        column: The ragged output's key."""
    return f"{column}_offsets"


def tokens_of(text: str) -> str:
    """The key of a text's tokens (`forebay.Text(tokenizer=)`): `<text>_tokens`.

    Args:
        text: The text's key."""
    return f"{text}_tokens"


def attention_mask_of(text: str) -> str:
    """The key of a text's attention mask (`<text>_attention_mask`).

    Returned when `Tokenizer(attention_mask=True)` is set.

    Args:
        text: The text's key."""
    return f"{text}_attention_mask"


def token_type_ids_of(text: str) -> str:
    """The key of a text's token type ids (`<text>_token_type_ids`).

    Returned when `Tokenizer(token_type_ids=True)` is set.

    Args:
        text: The text's key."""
    return f"{text}_token_type_ids"


def kept_of(column: str) -> str:
    """The key of where each kept element of follower `column` comes from: `<column>_kept`.

    See `Pipeline.mosaic`. Per sample, int64 `[n, 2]`: each kept element's slot and index in the
    batch before the stage.

    Args:
        column: The follower's key."""
    return f"{column}_kept"


def _derived(key: str) -> tuple[str, ...]:
    """The keys forebay derives from output `key`: its lengths, offsets, null and padding masks.

    A source's `name=` renames them with it. Its per-axis lengths (`dim_of`) and its per-camera
    copies (`camera_key`) are named from it too.

    Args:
        key: The output's key."""
    return (
        length_of(key),
        offsets_of(key),
        is_null_of(key),
        is_pad_of(key),
        tokens_of(key),
        attention_mask_of(key),
        token_type_ids_of(key),
    )


def camera_key(camera: str, key: str) -> str:
    """The key of one camera's copy of a key, in a batch of several cameras: `<camera>_<key>`.

    Each camera's clip is its own key, `batch[camera]`; its frame numbers, crops, audio and
    short-clip count are `camera_key(camera, forebay.keys.VideoKey.FRAME)` and so on.

    Args:
        camera: The camera's key (its `forebay.Video`'s name).
        key: The key."""
    return _copy_key(camera, key)


def meta_of(column: str, key: ImageKey) -> str:
    """The key of one image's metadata, in a batch of several images: `<column>_<key>`.

    The first image's crop and flip are `batch["crop"]` and `batch["flip"]`; each other image's are
    `meta_of(column, ImageKey.CROP)` and `meta_of(column, ImageKey.FLIP)`.

    Args:
        column: The image's key (its `forebay.Image`'s name).
        key: The metadata, an [`ImageKey`][forebay.keys.ImageKey]."""
    return _copy_key(column, ImageKey(key).value)


def field_of(column: str, name: str) -> str:
    """The key of a decoder's further output: `<column>_<name>`.

    A decoder's first output is its source's key; each other output is named after it, such as
    `field_of("cloud", "intensity")` for the point cloud decoder's intensities.

    Args:
        column: The source's key.
        name: The decoder's name for the output."""
    return f"{column}_{name}"


def _copy_key(name: str, key: str) -> str:
    """`<name>_<key>`: source `name`'s copy of an engine key in a joined batch.

    See `camera_key` and `meta_of`."""
    return f"{name}_{key}"


def _copied() -> frozenset[str]:
    """The keys a camera, or an engine joined after the first, may deliver as its own copy.

    The copy's key is `<name>_<key>`."""
    return frozenset(
        m.value for e in (ImageKey, VideoKey, AudioKey, PatchKey, TokenKey) for m in e
    ) - {m.value for m in Meta}


def _copy_of(key: str, name: str) -> str | None:
    """The key `key` is a copy of under `name` (`<name>_<copied key>`), else None."""
    rest = key[len(name) + 1 :] if key.startswith(name + "_") else None
    return rest if rest is not None and rest in _copied() else None

"""Options are enums and specs (forebay.options): strings are rejected with a hint naming the
member, and members carry the wire names manifests and the Rust lanes use."""

import os
import re

import numpy as np
import pytest

import forebay as fb
from forebay.options import Option, shuffle_from_wire

# A placeholder source: the checks here read no data.
_UNREAD = fb.Dataset(os.path.dirname(os.path.abspath(__file__)))


def _rejects(fn, hint):
    with pytest.raises(TypeError, match=re.escape(hint)):
        fn()


def test_strings_are_rejected_with_the_member_to_pass():
    plan = fb.Plan(_UNREAD)
    clips = fb.Plan(_UNREAD, units=fb.Clips(frames=8))
    _rejects(lambda: fb.Plan(_UNREAD, shuffle="global"), "forebay.Shuffle.GLOBAL")
    _rejects(lambda: fb.Plan(_UNREAD, shuffle="runs:64"), "forebay.Runs(64)")
    _rejects(lambda: fb.Plan(_UNREAD, shuffle="block:8,64"), "forebay.Blocks(8, 64)")
    _rejects(lambda: fb.Plan(_UNREAD, batching="distinct"), "forebay.Distinct")
    _rejects(
        lambda: fb.Pipeline(plan, fb.Image()).transform(fb.Resize((224, 224), fit="contain")),
        "forebay.Fit.CONTAIN",
    )
    _rejects(
        lambda: fb.Pipeline(plan, fb.Image(jpeg="hardware")).transform(
            fb.RandomResizedCrop(224), fb.HFlip()
        ),
        "forebay.On.HARDWARE",
    )
    _rejects(
        lambda: fb.Pipeline(plan, fb.Image(resize_on="cpu")).transform(
            fb.RandomResizedCrop(224), fb.HFlip()
        ),
        "forebay.On.CPU",
    )
    _rejects(
        lambda: fb.Pipeline(plan, fb.Image(format="fbzc")).transform(
            fb.RandomResizedCrop(224), fb.HFlip()
        ),
        "forebay.ImageFormat.FBZC",
    )
    _rejects(
        lambda: fb.Pipeline(plan, fb.Image(decompress="gpu")).transform(
            fb.RandomResizedCrop(224), fb.HFlip()
        ),
        "forebay.On.GPU",
    )
    _rejects(
        lambda: fb.Pipeline(plan, fb.Image()).transform(
            fb.RandomResizedCrop(224, interpolation="bicubic"), fb.HFlip()
        ),
        "forebay.Interpolation.BICUBIC",
    )
    _rejects(lambda: fb.Video(decode="hybrid"), "forebay.VideoDecode.HYBRID")
    _rejects(lambda: fb.Clips(align="keyframe"), "forebay.Align.KEYFRAME")
    _rejects(lambda: fb.Clips(short="skip"), "forebay.Short.SKIP")
    _rejects(
        lambda: fb.Pipeline(clips, fb.Video()).transform(fb.Resize((224, 224), fit="contain")),
        "forebay.Fit.CONTAIN",
    )
    _rejects(lambda: fb.Python(lambda s: s, on_error="replace"), "forebay.OnError.REPLACE")
    _rejects(lambda: fb.Python(lambda s: s, blobs="bytes"), "forebay.Blobs.BYTES")
    _rejects(lambda: fb.Tensor("image", decompress="cpu"), "forebay.On.CPU")
    _rejects(lambda: fb.Tensor("x", dtype="float32"), "forebay.DType.FLOAT32")
    _rejects(lambda: fb.RandomErasing(mode="pixel"), "forebay.EraseMode.PIXEL")
    _rejects(lambda: fb.RandomNoise(dist="normal"), "forebay.Dist.NORMAL")
    _rejects(lambda: fb.RandomAffine(dist="normal"), "forebay.Dist.NORMAL")
    _rejects(lambda: fb.Mixup(num_classes=10, mode="pair"), "forebay.MixupMode.PAIR")
    _rejects(
        lambda: fb.heatmap.apply(
            np.zeros((1, 1, 2), np.float32), fb.Heatmaps(), 4, 4, "continuous"
        ),
        "forebay.Coords.CONTINUOUS",
    )
    _rejects(lambda: fb.Balance("label", multi="sum"), "forebay.Multi.SUM")
    _rejects(lambda: fb.Distinct("video", policy="strict"), "forebay.RulePolicy.STRICT")
    _rejects(lambda: fb.kinds.Kind("jpeg"), "forebay.Codec.JPEG")
    _rejects(lambda: fb.kinds.Kind(fb.Codec.RAW, "float32"), "forebay.DType.FLOAT32")
    _rejects(lambda: fb.writer.Image("png"), "forebay.Codec.PNG")
    _rejects(lambda: fb.writer.Video(encoder="nvenc"), "forebay.options.Encoder.NVENC")
    _rejects(lambda: fb.writer.Video(gop="per-video"), "forebay.options.Gop.PER_VIDEO")
    _rejects(lambda: fb.kernel.Out("y", "float32", (1,)), "forebay.DType.FLOAT32")
    _rejects(lambda: fb.Dataset("/d", kind="folder"), "forebay.SourceKind.FOLDER")
    _rejects(
        lambda: fb.writer.encode_blob(np.zeros(4, np.uint8), filter="none"),
        "forebay.options.BlobFilter.NONE",
    )
    _rejects(
        lambda: fb.geometric.crop_points(np.zeros((1, 2)), np.zeros(4), 8, "index"),
        "forebay.Coords.INDEX",
    )
    _rejects(
        lambda: fb.geometric.apply_reference({"draw": np.arange(1)}, (), {"x": "mask"}),
        "forebay.Role.MASK",
    )


def test_subsets_are_checked():
    with pytest.raises(ValueError, match="forebay.Codec.JPEG"):
        fb.writer.Image(fb.Codec.H264)
    with pytest.raises(ValueError, match="forebay.SourceKind.MANIFEST"):
        fb.Dataset("/d", kind=fb.SourceKind.PACK)
    with pytest.raises(ValueError, match="needs resize_on=forebay.On.GPU"):
        fb.Pipeline(fb.Plan(_UNREAD), fb.Image(jpeg=fb.On.GPU, resize_on=fb.On.CPU)).transform(
            fb.RandomResizedCrop(224), fb.HFlip()
        )


def test_wire_names_round_trip():
    assert all(m.value for e in Option.__subclasses__() for m in e)
    k = fb.kinds.Kind(fb.Codec.RAW, np.float32, (436, 1024, 2))
    d = k.as_dict()
    assert d == {"codec": "raw", "dtype": "float32", "shape": [436, 1024, 2]}
    assert fb.kinds.Kind.from_dict(d) == k
    for s in (fb.Shuffle.GLOBAL, fb.Shuffle.NONE, fb.Runs(16), fb.Blocks(8), fb.Blocks(8, 64)):
        assert shuffle_from_wire(s.value) == s
    # Explicit parsing of a wire name: configs, CLIs.
    assert fb.options.Crop("center") is fb.options.Crop.CENTER


def test_dtypes_from_libraries():
    assert fb.kernel.Out("y", np.float32, (1,)).dtype is fb.DType.FLOAT32
    assert fb.kernel.In("x", np.dtype("int64")).dtype is fb.DType.INT64
    torch = pytest.importorskip("torch")
    assert fb.kernel.Out("y", torch.bfloat16, (1,)).dtype is fb.DType.BFLOAT16
    assert fb.Tensor("x", dtype=torch.float16).dtype is fb.DType.FLOAT16


def test_rules_over_labels_or_attributes():
    assert fb.Distinct().attr is None and fb.Distinct().spec() == "distinct"
    assert fb.PerBatch("speaker", 8).spec() == "perbatch:8"
    assert fb.Homogeneous("bucket", policy=fb.RulePolicy.STRICT).policy is fb.RulePolicy.STRICT
    with pytest.raises(ValueError):
        fb.PerBatch(k=0)


def test_structured_specs_not_strings_or_tuples():
    from forebay.annotations import Attributes
    from forebay.priming import Letterbox, ShortSide, Squash, Whole, _lane_geometry
    from forebay.plan_view import PlanView

    _rejects(
        lambda: Attributes({"x": np.zeros(2)}, {"x": "numeric"}, {}, {}, 2),
        "forebay.options.AttrKind.NUMERIC",
    )
    _rejects(
        lambda: PlanView(
            {},
            {},
            dataset_dir="/d",
            batch=1,
            shuffle=fb.Shuffle.NONE,
            epoch_samples=0,
            kind="video",
        ),
        "forebay.options.ViewKind.VIDEO",
    )
    _rejects(lambda: fb.writer.Video(preset="slow"), "forebay.options.X264Preset.SLOW")
    _rejects(lambda: fb.writer.Image(fb.Codec.RAW, geometry=("whole", 8, 8)), "ShortSide")
    _rejects(lambda: fb.kernel.Kernel("m:f", {}, (), name="warp_{src}"), "forebay.kernel.Name")
    assert fb.kernel.Name("warp", "src").of({"src": "uint8"}) == "warp_u8"
    assert (
        fb.kernel.Kernel("m:f", {}, (), name=fb.kernel.Name("warp", "src")).variant(
            {"src": "float32"}
        )
        == "warp_f32"
    )

    def geometry(*ops):
        return _lane_geometry(fb.Pipeline(fb.Plan(_UNREAD), fb.Image()).transform(*ops)._image)

    # Resize(256) sizes the short side (as torchvision's), not a squash to 256 x 224.
    assert geometry(fb.Resize(256), fb.CenterCrop(224)) == ShortSide(256, (224, 224))
    assert geometry(fb.Resize((256, 320)), fb.CenterCrop(224)) == Squash((256, 320), (224, 224))
    assert geometry(fb.Resize((256, 256), fit=fb.Fit.CONTAIN), fb.CenterCrop(224)) == Letterbox(
        (256, 256), (224, 224)
    )
    assert geometry(fb.Resize((224, 224))) == Whole((224, 224))
    assert geometry(fb.RandomResizedCrop(224), fb.HFlip()) is None
    assert ShortSide(256, (224, 224)).size(480, 640) == (256, 342)


def test_device_strings_as_torch_writes_them():
    """Trainers hand over torch's device names: "cpu:0" (Accelerate's CPU processes) is the CPU."""
    import pytest

    from forebay import _device_index

    assert [_device_index(d) for d in ("cpu", "cpu:0", "cpu:3", None, "cuda", "cuda:1", 2)] == [
        None
    ] * 4 + [0, 1, 2]
    with pytest.raises(ValueError, match="'cpu:N'"):
        _device_index("gpu:0")


def test_plan_names_forebay_spelling_of_dataloader_keywords(tmp_path):
    ds = fb.Pack(str(tmp_path))
    for kw, hint in [
        ("batch_size", "pass global_batch_size=, the batch over all ranks"),
        ("drop_last", "pass last=forebay.Last.DROP"),
        ("sampler", "pass weights=, rows= or order="),
        ("num_workers", "threads are a runtime setting"),
        ("pin_memory", "batches arrive on the output device"),
    ]:
        _rejects(lambda: fb.Plan(ds, **{kw: 1}), f"Plan() takes no {kw}=: {hint}")
    _rejects(
        lambda: fb.Plan(fb.Pack(str(tmp_path)), shuffle=True),
        "pass forebay.Shuffle.GLOBAL or forebay.Shuffle.NONE",
    )


def test_plan_source_must_be_a_forebay_dataset(tmp_path):
    _rejects(lambda: fb.Plan(str(tmp_path)), f"pass forebay.Dataset({str(tmp_path)!r})")

    class ImageFolder:
        root = str(tmp_path)

    _rejects(
        lambda: fb.Plan(ImageFolder()),
        f'forebay.index.files(manifest_dir, "{tmp_path}/**/*.jpg", '
        "fields_from_path=forebay.index.IMAGE_FOLDER)",
    )
    _rejects(lambda: fb.Plan(object()), "expected a forebay.Dataset or forebay.Pack, got object")


def test_plan_windows_and_rules_have_one_place(tmp_path):
    ds = fb.Pack(str(tmp_path))
    window = fb.StorageWindow(reuse=2)
    plan = fb.Plan(ds, shuffle=window, batching=fb.Distinct())
    assert plan.shuffle is window and plan.batching == fb.Distinct()
    for name in ("window", "rule"):
        with pytest.raises(TypeError, match=name):
            fb.Plan(ds, **{name: None})
    for order in (fb.Shuffle.NONE, fb.Runs(4), fb.Blocks(4, mix=2)):
        with pytest.raises(ValueError, match="does not apply"):
            fb.Plan(ds, batching=fb.PerBatch(k=2), shuffle=order)


def test_view_compares_a_window_with_other_orders(tmp_path):
    fb.index.table(str(tmp_path), {"x": np.arange(64, dtype=np.float32), "label": [0, 1] * 32})
    plan = fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=8, seed=1)
    blocks = fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=8, seed=1, shuffle=fb.Blocks(8))
    rows = plan.view(steps=8).samples["row"]
    other = blocks.view(steps=8, shuffle=fb.Shuffle.GLOBAL).samples["row"]
    np.testing.assert_array_equal(rows, other)


def test_each_argument_takes_its_own_members_of_on():
    for bad in (
        lambda: fb.Image(jpeg=fb.On.AUTO),
        lambda: fb.Image(jpeg2000=fb.On.HARDWARE),
        lambda: fb.Image(tiff=fb.On.AUTO),
        lambda: fb.Image(decompress=fb.On.HARDWARE),
        lambda: fb.Image(resize_on=fb.On.HARDWARE),
        lambda: fb.Tensor("x", decompress=fb.On.HARDWARE),
    ):
        with pytest.raises(ValueError, match="one of forebay.On.*got forebay.On"):
            bad()
    # A string's hint names a member that the argument takes.
    _rejects(
        lambda: fb.Image(jpeg="auto"), "one of forebay.On.CPU, forebay.On.GPU, forebay.On.HARDWARE"
    )

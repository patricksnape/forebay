"""Options are enums and specs (forebay.options): strings are rejected with a hint naming the member, and
members carry the wire names manifests and the Rust lanes use."""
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
    p = fb.Pipeline(fb.Plan(_UNREAD))
    _rejects(lambda: fb.Plan(_UNREAD, shuffle="global"), "forebay.Shuffle.GLOBAL")
    _rejects(lambda: fb.Plan(_UNREAD, shuffle="runs:64"), "forebay.Runs(64)")
    _rejects(lambda: fb.Plan(_UNREAD, shuffle="block:8,64"), "forebay.Blocks(8, 64)")
    _rejects(lambda: fb.Plan(_UNREAD, rule="distinct"), "forebay.Rule")
    _rejects(lambda: p.image().transform(fb.Resize((224, 224), fit="contain")), "forebay.Fit.CONTAIN")
    _rejects(lambda: p.image(jpeg="hardware").transform(fb.RandomResizedCrop(224), fb.HFlip()), "forebay.Jpeg.HARDWARE")
    _rejects(lambda: p.image(resize_on="cpu").transform(fb.RandomResizedCrop(224), fb.HFlip()), "forebay.ResizeOn.CPU")
    _rejects(lambda: p.image(format="fbzc").transform(fb.RandomResizedCrop(224), fb.HFlip()), "forebay.ImageFormat.FBZC")
    _rejects(lambda: p.image(decompress="gpu").transform(fb.RandomResizedCrop(224), fb.HFlip()), "forebay.Decompress.GPU")
    _rejects(lambda: p.image().transform(fb.RandomResizedCrop(224, interpolation="bicubic"), fb.HFlip()), "forebay.Interpolation.BICUBIC")
    _rejects(lambda: p.video(decode="hybrid").transform(fb.Resize((224, 224))), "forebay.VideoDecode.HYBRID")
    _rejects(lambda: p.video(align="keyframe").transform(fb.Resize((224, 224))), "forebay.Align.KEYFRAME")
    _rejects(lambda: p.video(short="skip").transform(fb.Resize((224, 224))), "forebay.Short.SKIP")
    _rejects(lambda: p.video().transform(fb.Resize((224, 224), fit="contain")), "forebay.Fit.CONTAIN")
    _rejects(lambda: p.video(crop="units").transform(fb.Resize((224, 224))), "forebay.VideoCrop.UNITS")
    _rejects(lambda: p.python(lambda s: s, on_error="replace"), "forebay.OnError.REPLACE")
    _rejects(lambda: p.python(lambda s: s, blobs="bytes"), "forebay.Blobs.BYTES")
    _rejects(lambda: p.patches(decompress="cpu"), "forebay.Decompress.CPU")
    _rejects(lambda: p.tensor("x", "float32"), "forebay.DType.FLOAT32")
    _rejects(lambda: fb.RandomErasing(mode="pixel"), "forebay.EraseMode.PIXEL")
    _rejects(lambda: fb.RandomNoise(dist="normal"), "forebay.Dist.NORMAL")
    _rejects(lambda: fb.RandomAffine(dist="normal"), "forebay.Dist.NORMAL")
    _rejects(lambda: fb.Mixup(mode="pair"), "forebay.MixupMode.PAIR")
    _rejects(lambda: fb.Heatmaps(coords="continuous"), "forebay.Coords.CONTINUOUS")
    _rejects(lambda: fb.Balance("label", multi="sum"), "forebay.Multi.SUM")
    _rejects(lambda: fb.Distinct("video", policy="strict"), "forebay.RulePolicy.STRICT")
    _rejects(lambda: fb.kinds.Kind("jpeg"), "forebay.Codec.JPEG")
    _rejects(lambda: fb.kinds.Kind(fb.Codec.RAW, "vector_field"), "forebay.Role.VECTOR_FIELD")
    _rejects(lambda: fb.priming.Image("png"), "forebay.Codec.PNG")
    _rejects(lambda: fb.gop.Video(encoder="nvenc"), "forebay.options.Encoder.NVENC")
    _rejects(lambda: fb.gop.Video(gop="per-video"), "forebay.options.Gop.PER_VIDEO")
    _rejects(lambda: fb.Out("y", "float32", (1,)), "forebay.DType.FLOAT32")
    _rejects(lambda: fb.Dataset("/d", kind="folder"), "forebay.SourceKind.FOLDER")
    _rejects(lambda: fb.writer.encode_blob(np.zeros(4, np.uint8), "none"), "forebay.BlobFilter.NONE")
    _rejects(lambda: fb.geometric.crop_points(np.zeros((1, 2)), np.zeros(4), 8, "index"), "forebay.Coords.INDEX")
    _rejects(lambda: fb.geometric.apply_reference({"position": np.arange(1)}, (), {"x": "mask"}, 0), "forebay.Role.MASK")


def test_subsets_are_checked():
    with pytest.raises(ValueError, match="forebay.Codec.JPEG"):
        fb.priming.Image(fb.Codec.H264)
    with pytest.raises(ValueError, match="forebay.SourceKind.MANIFEST"):
        fb.Dataset("/d", kind=fb.SourceKind.PACK)
    with pytest.raises(ValueError, match="needs resize_on=forebay.ResizeOn.GPU"):
        fb.Pipeline(fb.Plan(_UNREAD)).image(jpeg=fb.Jpeg.GPU, resize_on=fb.ResizeOn.CPU).transform(fb.RandomResizedCrop(224), fb.HFlip())


def test_wire_names_round_trip():
    assert all(m.value for e in Option.__subclasses__() for m in e)
    k = fb.kinds.Kind(fb.Codec.RAW, fb.Role.VECTOR_FIELD, np.float32, (436, 1024, 2))
    d = k.as_dict()
    assert d == {"codec": "raw", "role": "vector_field", "dtype": "float32", "shape": [436, 1024, 2]}
    assert fb.kinds.Kind.from_dict(d) == k
    for s in (fb.Shuffle.GLOBAL, fb.Shuffle.NONE, fb.Runs(16), fb.Blocks(8), fb.Blocks(8, 64)):
        assert shuffle_from_wire(s.value) == s
    assert fb.Crop("center") is fb.Crop.CENTER   # (explicit parsing of a wire name: configs, CLIs)


def test_dtypes_from_libraries():
    assert fb.Out("y", np.float32, (1,)).dtype is fb.DType.FLOAT32
    assert fb.In("x", np.dtype("int64")).dtype is fb.DType.INT64
    torch = pytest.importorskip("torch")
    assert fb.Out("y", torch.bfloat16, (1,)).dtype is fb.DType.BFLOAT16
    assert fb.Pipeline(fb.Plan(_UNREAD)).tensor("x", torch.float16)._tensors[0][1] is fb.DType.FLOAT16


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

    _rejects(lambda: Attributes({"x": np.zeros(2)}, {"x": "numeric"}, {}, {}, 2), "forebay.options.AttrKind.NUMERIC")
    _rejects(lambda: PlanView({}, {}, source="/d", batch=1, shuffle=fb.Shuffle.NONE, epoch_samples=0, kind="video"),
             "forebay.options.Lane.VIDEO")
    _rejects(lambda: fb.gop.Video(preset="slow"), "forebay.options.X264Preset.SLOW")
    _rejects(lambda: fb.priming.Image(fb.Codec.RAW, geometry=("whole", 8, 8)), "ShortSide")
    _rejects(lambda: fb.kernel.Kernel("m:f", {}, (), name="warp_{src}"), "forebay.kernel.Name")
    assert fb.kernel.Name("warp", "src").of({"src": "uint8"}) == "warp_u8"
    assert fb.kernel.Kernel("m:f", {}, (), name=fb.kernel.Name("warp", "src")).variant({"src": "float32"}) == "warp_f32"

    def geometry(*ops):
        return _lane_geometry(fb.Pipeline(fb.Plan(_UNREAD)).image().transform(*ops)._image)
    # Resize(256) is the short side (torchvision Resize(256) + CenterCrop(224)), not a squash to 256 x 224
    assert geometry(fb.Resize(256), fb.CenterCrop(224)) == ShortSide(256, (224, 224))
    assert geometry(fb.Resize((256, 320)), fb.CenterCrop(224)) == Squash((256, 320), (224, 224))
    assert geometry(fb.Resize((256, 256), fit=fb.Fit.CONTAIN), fb.CenterCrop(224)) == Letterbox((256, 256), (224, 224))
    assert geometry(fb.Resize((224, 224))) == Whole((224, 224))
    assert geometry(fb.RandomResizedCrop(224), fb.HFlip()) is None   # (random crops)
    assert ShortSide(256, (224, 224)).size(480, 640) == (256, 342)


def test_device_strings_as_torch_writes_them():
    """Trainers hand over torch's device names: "cpu:0" (Accelerate's CPU processes) is the CPU."""
    import pytest

    from forebay import _device_index

    assert [_device_index(d) for d in ("cpu", "cpu:0", "cpu:3", None, "cuda", "cuda:1", 2)] == [None] * 4 + [0, 1, 2]
    with pytest.raises(ValueError, match="'cpu:N'"):
        _device_index("gpu:0")


def test_plan_names_forebay_spelling_of_dataloader_keywords(tmp_path):
    ds = fb.Pack(str(tmp_path))
    for kw, hint in [("batch_size", "pass global_batch_size=, the batch over all ranks"), ("drop_last", "pass last=forebay.Last.DROP"),
                     ("sampler", "pass weights=, rows= or order="), ("num_workers", "threads are a runtime setting"),
                     ("pin_memory", "batches arrive on the output device")]:
        _rejects(lambda: fb.Plan(ds, **{kw: 1}), f"Plan() takes no {kw}=: {hint}")
    _rejects(lambda: fb.Plan(fb.Pack(str(tmp_path)), shuffle=True), "pass forebay.Shuffle.GLOBAL or forebay.Shuffle.NONE")


def test_plan_source_must_be_a_forebay_dataset(tmp_path):
    _rejects(lambda: fb.Plan(str(tmp_path)), f"pass forebay.Dataset({str(tmp_path)!r})")

    class ImageFolder:
        root = str(tmp_path)

    _rejects(lambda: fb.Plan(ImageFolder()), f'forebay.index.files(out, "{tmp_path}/**/*.jpg", path=forebay.index.IMAGE_FOLDER)')
    _rejects(lambda: fb.Plan(object()), "expected a forebay.Dataset or forebay.Pack, got object")

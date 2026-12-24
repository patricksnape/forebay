import numpy as np
import pytest

torch = pytest.importorskip("torch")

import forebay as fb  # noqa: E402
from forebay import mixup as M  # noqa: E402


def test_mixup_matches_timm_given_the_same_draws():
    timm_mixup = pytest.importorskip("timm.data.mixup")
    mx = fb.Mixup(num_classes=10)
    x = torch.rand(8, 3, 32, 48)
    y = torch.arange(8) % 10
    # Many steps: mixup and cutmix both occur.
    for start in range(0, 400, 8):
        pos = np.arange(start, start + 8)
        pr = M.params(mx, pos, 32, 48)
        out, t = M.apply(x, y, mx, pos)
        lam = float(pr["lam"][0])
        ref = x.clone()
        if pr["cutmix"][0]:
            yl, yh, xl, xh = pr["box"][0]
            ref[:, :, yl:yh, xl:xh] = x.flip(0)[:, :, yl:yh, xl:xh]
        elif lam != 1.0:
            ref = x * lam + x.flip(0) * (1 - lam)
        assert torch.allclose(out, ref, atol=1e-6)
        assert torch.allclose(t, timm_mixup.mixup_target(y, 10, lam, 0.1), atol=1e-6)
        assert torch.allclose(t.sum(1), torch.ones(8))


def test_mixup_statistics():
    mx = fb.Mixup(num_classes=10)
    cut, lams_mix = [], []
    for start in range(0, 40000, 8):
        pr = M.params(mx, np.arange(start, start + 8), 224, 224)
        cut.append(pr["cutmix"][0])
        if not pr["cutmix"][0]:
            lams_mix.append(pr["lam"][0])
    # Matches switch_prob.
    assert abs(np.mean(cut) - 0.5) < 0.03
    # Beta(0.8, 0.8): mean 0.5, var 1 / (4 (2a + 1)) = 0.0962.
    lm = np.asarray(lams_mix)
    assert abs(lm.mean() - 0.5) < 0.02 and abs(lm.var() - 0.25 / 2.6) < 0.01


def test_mixup_elem_and_pair():
    for mode in (fb.MixupMode.ELEM, fb.MixupMode.PAIR):
        mx = fb.Mixup(num_classes=5, mode=mode)
        pr = M.params(mx, np.arange(16), 20, 20)
        if mode is fb.MixupMode.PAIR:
            assert (pr["lam"] == pr["lam"][::-1]).all()
        out, t = M.apply(torch.rand(16, 3, 20, 20), torch.arange(16) % 5, mx, np.arange(16))
        assert torch.allclose(t.sum(1), torch.ones(16), atol=1e-6)


@pytest.mark.parametrize("mode", list(fb.MixupMode))
def test_rust_mixup_draws_equal_reference(mode):
    """forebay_plan::augment::mixup_params == params_reference (the same keyed draws)."""
    for mx in (
        fb.Mixup(mode=mode, num_classes=7),
        fb.Mixup(num_classes=1000, mode=mode, mixup_alpha=0.2, cutmix_alpha=0.0),
        fb.Mixup(num_classes=1000, mode=mode, mixup_alpha=0.0, cutmix_minmax=(0.2, 0.8)),
        fb.Mixup(num_classes=1000, mode=mode, prob=0.5),
    ):
        for start in range(0, 2000, 16):
            pos = np.arange(start, start + 16)
            a, b = M.params(mx, pos, 224, 192), M.params_reference(mx, pos, 224, 192)
            assert np.array_equal(a["cutmix"], b["cutmix"]) and np.array_equal(
                a["box"], b["box"]
            ), (mx, start)
            assert np.allclose(a["lam"], b["lam"], rtol=1e-12, atol=1e-12), (mx, start)


def test_mixup_stage_converts_uint8_images():
    x = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
    batch = {"image": x, "label": torch.arange(8), "draw": np.arange(8)}
    stage = M.MixupStage(fb.Mixup(num_classes=8))
    out, ref = stage(batch), stage({**batch, "image": x.float() / 255})
    assert (
        out["image"].dtype == torch.float32 and 0 <= out["image"].min() <= out["image"].max() <= 1
    )
    assert torch.equal(out["image"], ref["image"]) and torch.equal(out["target"], ref["target"])

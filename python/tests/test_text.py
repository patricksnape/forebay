"""forebay.text ops: uniform / deterministic draws keyed by (seed, position, op), kohya semantics."""
import numpy as np

from forebay.text import CaptionDropout, Choice, TagDropout, TagShuffle, apply


def test_choice_uniform_and_keyed():
    t = "\n".join("abcde")
    picks = ["abcde".index(apply(t, [Choice()], 0, p)) for p in range(20000)]
    h = np.bincount(picks, minlength=5) / len(picks)
    assert np.abs(h - 0.2).max() < 0.012
    assert [apply(t, [Choice()], 0, p) for p in range(50)] == [apply(t, [Choice()], 0, p) for p in range(50)]
    assert [apply(t, [Choice()], 0, p) for p in range(50)] != [apply(t, [Choice()], 1, p) for p in range(50)]


def test_tag_shuffle_keeps_head_and_tags():
    for p in range(200):
        out = apply("a, b, c, d, e", [TagShuffle(keep=2)], 3, p).split(", ")
        assert out[:2] == ["a", "b"] and sorted(out) == list("abcde")


def test_tag_dropout_rate_and_keep():
    outs = [apply("a, b, c, d, e", [TagDropout(0.3, keep=1)], 0, p).split(", ") for p in range(5000)]
    assert all(o[0] == "a" for o in outs)
    kept = np.mean([len(o) - 1 for o in outs]) / 4
    assert abs(kept - 0.7) < 0.02


def test_caption_dropout():
    d = np.mean([apply("x", [CaptionDropout(0.1, "<empty>")], 0, p) == "<empty>" for p in range(20000)])
    assert abs(d - 0.1) < 0.01

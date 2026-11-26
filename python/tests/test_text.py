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


def _toy_tokenizer(texts):  # (module level: pickles into the spawned workers)
    return np.asarray([[len(t), sum(map(ord, t)) % 997] for t in texts], np.int64)


def test_tokenize_workers_equal_serial():
    import pickle

    from forebay.text import Text

    texts = [f"caption {i} " * (i % 7) for i in range(64)]
    t = Text("txt", (), 0, None, _toy_tokenizer, None, workers=2)
    try:
        assert np.array_equal(t._tokenize(texts), _toy_tokenizer(texts))
        assert pickle.loads(pickle.dumps(t))._pool is None  # (a copy starts its own pool)
    finally:
        if t._pool is not None:
            t._pool.shutdown()


def test_tokenize_workers_do_not_rerun_unguarded_main(tmp_path):
    """Spawned tokenizer workers must not re-run a script without `if __name__ == "__main__"`."""
    import subprocess
    import sys

    script = tmp_path / "unguarded.py"
    script.write_text(
        "import functools, numpy as np\n"
        "from forebay.text import Text\n"
        "print('body', flush=True)\n"
        "t = Text('txt', (), 0, None, functools.partial(np.char.str_len), None, workers=3)\n"
        "texts = [f't{i}' * (i % 5 + 1) for i in range(60)]\n"
        "assert np.array_equal(t._tokenize(texts), np.char.str_len(texts))\n"
        "t._pool.shutdown()\n")
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.count("body") == 1

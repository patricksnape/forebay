"""forebay.text ops: uniform / deterministic draws keyed by (draw key, op), kohya semantics."""

import numpy as np
import pytest

import forebay
from forebay.text import CaptionDropout, Choice, TagDropout, TagShuffle, apply


def test_choice_uniform_and_keyed():
    t = "\n".join("abcde")
    picks = ["abcde".index(apply(t, [Choice()], p)) for p in range(20000)]
    h = np.bincount(picks, minlength=5) / len(picks)
    assert np.abs(h - 0.2).max() < 0.012
    assert [apply(t, [Choice()], p) for p in range(50)] == [
        apply(t, [Choice()], p) for p in range(50)
    ]
    assert [apply(t, [Choice()], p) for p in range(50)] != [
        apply(t, [Choice()], p) for p in range(50, 100)
    ]


def test_tag_shuffle_keeps_head_and_tags():
    for p in range(200):
        out = apply("a, b, c, d, e", [TagShuffle(keep=2)], p).split(", ")
        assert out[:2] == ["a", "b"] and sorted(out) == list("abcde")


def test_tag_dropout_rate_and_keep():
    outs = [apply("a, b, c, d, e", [TagDropout(0.3, keep=1)], p).split(", ") for p in range(5000)]
    assert all(o[0] == "a" for o in outs)
    kept = np.mean([len(o) - 1 for o in outs]) / 4
    assert abs(kept - 0.7) < 0.02


def test_caption_dropout():
    d = np.mean(
        [apply("x", [CaptionDropout(0.1, "<empty>")], p) == "<empty>" for p in range(20000)]
    )
    assert abs(d - 0.1) < 0.01


# Module level: pickles into the spawned workers.
def _toy_tokenizer(texts):
    return np.asarray([[len(t), sum(map(ord, t)) % 997] for t in texts], np.int64)


def test_tokenize_workers_equal_serial():
    import pickle

    from forebay.text import Text

    texts = [f"caption {i} " * (i % 7) for i in range(64)]
    t = Text("txt", (), None, _toy_tokenizer, None, workers=2)
    try:
        assert np.array_equal(t._tokenize(texts), _toy_tokenizer(texts))
        # A copy starts its own pool.
        assert pickle.loads(pickle.dumps(t))._pool is None
    finally:
        t.close()


def test_tokenize_workers_do_not_rerun_unguarded_main(tmp_path):
    """Spawned tokenizer workers must not re-run a script without `if __name__ == "__main__"`,
    also when they start slowly (open_clip's tokenizer: concurrent.futures then spawned a worker
    on demand after the stub was gone, and that worker re-ran the script)."""
    import os
    import subprocess
    import sys

    (tmp_path / "slowtok.py").write_text(
        "import time, numpy as np\n"
        "class SlowTok:\n"
        "    def __setstate__(self, s):\n"
        "        time.sleep(1.0)  # (slow worker start-up)\n"
        "    def __call__(self, texts):\n"
        "        return np.char.str_len(texts)\n"
    )
    script = tmp_path / "unguarded.py"
    script.write_text(
        "import numpy as np\n"
        "from forebay.text import Text\n"
        "from slowtok import SlowTok\n"
        "print('body', flush=True)\n"
        "t = Text('txt', (), None, SlowTok(), None, workers=4)\n"
        "texts = [f't{i}' * (i % 5 + 1) for i in range(64)]\n"
        "for _ in range(3):\n"
        "    assert np.array_equal(t._tokenize(texts), np.char.str_len(texts))\n"
        "t.close()\n"
    )
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")])
    )
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120, env=env
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.count("body") == 1


def test_longest_and_list_columns():
    """`Longest` picks the longest alternative (the first on a tie); lists of strings join with
    newlines."""
    import forebay
    from forebay.text import StringColumn, apply

    assert apply("a dog\na big dog\nbig dogs", [forebay.text.Longest()], 0) == "a big dog"
    assert apply("abc\nxyz", [forebay.text.Longest()], 0) == "abc"
    col = StringColumn.from_list([["a cat", "a black cat", None], None, ["x"]])
    assert col.take([0, 2]) == ["a cat\na black cat", "x"]
    assert apply(col.take([0])[0], [forebay.text.Longest()], 0) == "a black cat"


def test_column_rows_with_ops_match_apply():
    """A batch's rows taken with the ops in Rust equal `apply` per row; a missing row is "" before
    the ops."""
    import forebay
    from forebay.text import StringColumn, _ops, apply

    ops = [
        forebay.text.Choice(),
        forebay.text.TagShuffle(keep=1),
        forebay.text.TagDropout(0.2),
        forebay.text.CaptionDropout(0.1, "-"),
    ]
    vals = [
        None if i % 7 == 3 else f"cap {i}, tag a, tag b, tag c\nalt {i}, x, y" for i in range(40)
    ]
    col = StringColumn.from_list(vals)
    rows = np.array([5, 3, 39, 0, 5, 12], np.int64)
    draws = np.array([100, 7, -8, 2**63 - 9, 101, 0], np.int64)
    got = col.take_ops(rows, draws, _ops(ops))
    want = [apply(t, ops, int(d)) for t, d in zip(col.take(rows), draws)]
    assert got == want


#: A word-level tokenizer.json as the `tokenizers` library writes it, by format version.
_WORDS = {"[UNK]": 0, "<eos>": 1, "a": 2, "photo": 3, "of": 4, "cat": 5}
_COMMON = {
    "truncation": None,
    "padding": None,
    "added_tokens": [],
    "normalizer": {"type": "Lowercase"},
    "pre_tokenizer": {"type": "Whitespace"},
    "decoder": None,
    "model": {"type": "WordLevel", "vocab": _WORDS, "unk_token": "[UNK]"},
}


def _tokenizer_json(version: str) -> str:
    import json

    new = {"role_to_token": None, "piece_normalizer": None} if version == "2.0" else {}
    return json.dumps({"version": version, **new, **_COMMON, "post_processor": None})


@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("threads", [1, 3])
def test_tokenizer_json_of_either_version(tmp_path, version, threads):
    """Both formats of tokenizer.json give the same ids, cut and padded to `max_length`."""
    import pickle

    path = tmp_path / "tokenizer.json"
    path.write_text(_tokenizer_json(version))
    t = forebay.text.Tokenizer(str(path), max_length=4, pad_id=9, threads=threads)
    texts = ["A photo of a cat", "cat", "", "a dog"]
    want = np.array([[2, 3, 4, 2], [5, 9, 9, 9], [9, 9, 9, 9], [2, 0, 9, 9]], np.int64)
    assert np.array_equal(t(texts), want)
    assert np.array_equal(pickle.loads(pickle.dumps(t))(texts), want)


@pytest.mark.parametrize("version", ["1.0", "2.0"])
def test_a_corpus_tokenized_by_either_version(tmp_path, version):
    path = tmp_path / "tokenizer.json"
    path.write_text(_tokenizer_json(version))
    (tmp_path / "a.txt").write_text("a photo of a cat")
    ix = forebay.ingest.tokenize(str(tmp_path / "tok"), str(tmp_path / "a.txt"), str(path), eos=1)
    plan = forebay.Plan(ix.dataset, global_batch_size=1, units=forebay.TokenWindows(5))
    pipe = forebay.Pipeline(plan, forebay.Tokens()).to_numpy()
    assert pipe.batch_at(0)["tokens"].tolist() == [[2, 3, 4, 2, 5, 1]]


def test_a_file_that_is_no_tokenizer(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text('{"version": "9.0"}')
    with pytest.raises(ValueError, match="tokenizer.json: "):
        forebay.text.Tokenizer(str(path), max_length=4)


def test_tokenizer_attention_mask_and_token_type_ids(tmp_path):
    import pickle

    path = tmp_path / "tokenizer.json"
    path.write_text(_tokenizer_json("1.0"))
    tok = forebay.text.Tokenizer(
        str(path), max_length=4, pad_id=9, attention_mask=True, token_type_ids=True
    )
    tok = pickle.loads(pickle.dumps(tok))
    assert tok.attention_mask and tok.token_type_ids
    ds_dir = tmp_path / "ds"
    forebay.index.table(str(ds_dir), {"caption": ["A photo of a cat", "cat", "", "a dog"]})
    pipe = forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset(str(ds_dir)), global_batch_size=4, shuffle=forebay.Shuffle.NONE
        ),
        forebay.Text("caption", tokenizer=tok),
    ).to_numpy()
    _, b = next(iter(pipe.epoch(0)))
    ids = b[forebay.keys.tokens_of("caption")]
    am = b[forebay.keys.attention_mask_of("caption")]
    tt = b[forebay.keys.token_type_ids_of("caption")]
    np.testing.assert_array_equal(am, (ids != 9).astype(np.int64))
    np.testing.assert_array_equal(tt, np.zeros_like(ids, dtype=np.int64))

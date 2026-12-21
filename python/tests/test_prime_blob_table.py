"""priming._blob_table (sorts) numbers blobs exactly as the per-row definition does."""

import numpy as np

from forebay.priming import _blob_table


def _reference(perm, cols, loc, transcode, derived, videos):
    """The definition: rows in the new order, a row's columns together; a blob is (transcode,
    object, offset, len), a derived index blob is its video's blob."""
    uid, uid_row, seq, first = {}, {}, [], []
    refs = {c: np.empty(len(perm), np.int64) for c in cols}
    for new, r in enumerate(perm):
        for c in cols:
            o, off, ln = int(loc[c][0][r]), int(loc[c][1][r]), int(loc[c][2][r])
            if c in derived:
                vu = int(refs[derived[c]][new])
                key = ("index of", vu)
            else:
                key, vu = (repr(transcode.get(c)), o, off, ln), None
            if key not in uid:
                uid[key] = len(seq)
                if c in videos:
                    uid_row[len(seq)] = int(r)
                seq.append((cols.index(c), o, off, ln, -1 if vu is None else vu))
                first.append(new)
            refs[c][new] = uid[key]
    return seq, first, refs, [uid_row.get(u, -1) for u in range(len(seq))]


def test_blob_table_matches_the_definition():
    rng = np.random.default_rng(0)
    for trial in range(20):
        n = int(rng.integers(1, 60))
        cols = ["a", "b", "v", "v_index"]
        loc = {}
        # Few distinct ranges: blobs repeat across rows and columns.
        for c in cols:
            loc[c] = (rng.integers(0, 3, n), rng.integers(0, 4, n) * 10, rng.integers(1, 3, n))
        # a and b share every blob and its transcode.
        loc["b"] = loc["a"] if trial % 2 else loc["b"]
        transcode = {"b": "jpeg"} if trial % 3 == 0 else {}
        derived = {"v_index": "v"}
        perm = rng.permutation(n) if trial % 4 else rng.integers(0, n, n)
        seq, first, refs, srow = _reference(perm, cols, loc, transcode, derived, {"v"})
        bt = _blob_table(perm, cols, loc, transcode, derived, {"v"})
        assert bt.col.tolist() == [q[0] for q in seq], trial
        assert bt.obj.tolist() == [q[1] for q in seq] and bt.off.tolist() == [q[2] for q in seq]
        assert bt.len.tolist() == [q[3] for q in seq] and bt.vu.tolist() == [q[4] for q in seq]
        assert bt.first.tolist() == first and bt.srow.tolist() == srow
        for c in cols:
            assert bt.refs[c].tolist() == refs[c].tolist(), (trial, c)

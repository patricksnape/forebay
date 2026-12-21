"""The core workflow needs no pyarrow: indexing, annotations, attributes / where=, row keys, union,
the plan view and the text cache all read and write forebay's Arrow files through the native
extension. (pyarrow is optional: Parquet inputs and pandas / Arrow interop.)"""

import subprocess
import sys
import tempfile
import textwrap


def test_core_workflow_without_pyarrow(tmp_path):
    # The subprocess's code stays unwrapped: wrapping it would change the string.
    code = textwrap.dedent(f"""
        import sys
        sys.modules["pyarrow"] = None          # any import of pyarrow now fails
        sys.modules["lance"] = None
        import numpy as np
        from PIL import Image
        import forebay as fb
        import forebay as fb
        from forebay.tools.union import union
        from forebay.text import column_strings

        root = {str(tmp_path)!r}
        for c in ("cat", "dog"):
            import os
            os.makedirs(f"{{root}}/img/{{c}}", exist_ok=True)
            for i in range(6):
                Image.fromarray(np.full((8, 8, 3), i * 9, np.uint8)).save(f"{{root}}/img/{{c}}/{{i}}.jpg")
        fb.index.files(f"{{root}}/a", f"{{root}}/img/cat/*.jpg", fields_from_path=fb.index.PARENT)
        fb.index.files(f"{{root}}/b", f"{{root}}/img/dog/*.jpg", fields_from_path=fb.index.PARENT)
        ds = fb.Dataset(f"{{root}}/a")
        keys = fb.row_keys(ds)
        ann = fb.annotations.annotate(ds, "q")
        ann.from_table({{"source": keys, "quality": [i / 10 for i in range(6)], "split": ["tr"] * 4 + ["va"] * 2}},
                       on="source", columns={{"quality": fb.annotations.Numeric(), "split": fb.annotations.Category()}})
        ann.commit()
        a = fb.attributes(ds)
        assert list(a["quality"]) == [i / 10 for i in range(6)] and a.names["split"] == ["tr", "va"]
        pipe = fb.Pipeline(fb.Plan(ds, global_batch_size=2, where="split == 'va'", shuffle=fb.Shuffle.NONE), fb.Image()).transform(fb.RandomResizedCrop(8), fb.HFlip())
        v = pipe.view(steps=1, columns=["quality"])
        assert sorted(v.samples["row"].tolist()) == [4, 5]
        u = union(f"{{root}}/u", [fb.Dataset(f"{{root}}/a"), fb.Dataset(f"{{root}}/b")], names=["a", "b"])
        ua = fb.attributes(fb.Dataset(f"{{root}}/u"))
        assert ua.rows == 12 and ua.names["dataset"] == ["a", "b"]
        fb.index.table(f"{{root}}/t", {{"img": [f"{{root}}/img/cat/{{i}}.jpg" for i in range(6)],
                                    "caption": [f"a photo {{i}}" for i in range(6)]}}, file_columns={{"img": fb.index.File()}})
        import forebay.text
        forebay.text.CACHE_DIR = f"{{root}}/cache"
        assert column_strings(fb.Dataset(f"{{root}}/t"), "caption") == [f"a photo {{i}}" for i in range(6)]
        print("ok")
    """)  # noqa: E501
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=tempfile.gettempdir(),
    )
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]

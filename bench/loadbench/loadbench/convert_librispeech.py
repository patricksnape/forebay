"""LibriSpeech split -> forebay Lance (FLAC bytes as the `audio` blob + duration / speaker / text) and a
NeMo manifest (JSON lines: audio_filepath, duration, text) over the same files.

    python -m loadbench.convert_librispeech LIBRISPEECH_SPLIT_DIR OUT_LANCE NEMO_MANIFEST_JSON
The dataset is then indexed (forebay.lance.index: blob audio, columns duration and speaker).
"""
import json
import os
import struct
import sys


def flac_duration(path):
    """Seconds from the FLAC STREAMINFO block (no decoding)."""
    with open(path, "rb") as f:
        head = f.read(42)
    assert head[:4] == b"fLaC" and head[4] & 0x7F == 0, path
    si = head[8:42]
    rate = (si[10] << 12) | (si[11] << 4) | (si[12] >> 4)
    total = ((si[13] & 0x0F) << 32) | struct.unpack(">I", si[14:18])[0]
    return total / rate


def main():
    import lance
    import lance.blob
    import pyarrow as pa
    from lance.blob import blob_array

    root, out, nemo = sys.argv[1:4]
    rows = []
    for spk in sorted(os.listdir(root), key=int):
        for chap in sorted(os.listdir(os.path.join(root, spk)), key=int):
            d = os.path.join(root, spk, chap)
            for line in open(os.path.join(d, f"{spk}-{chap}.trans.txt")):
                uid, text = line.rstrip("\n").split(" ", 1)
                p = os.path.join(d, uid + ".flac")
                rows.append((p, flac_duration(p), int(spk), text))
    with open(nemo, "w") as f:
        for p, dur, _, text in rows:
            f.write(json.dumps({"audio_filepath": p, "duration": dur, "text": text.lower()}) + "\n")
    big = 1 << 40
    sch = pa.schema([pa.field("id", pa.int64()), pa.field("source", pa.string()),
                     pa.field("duration", pa.float64()), pa.field("speaker", pa.int64()),
                     pa.field("text", pa.string()), lance.blob.blob_field("audio", dedicated_size_threshold=big)])

    def batches(n=256):
        for s in range(0, len(rows), n):
            ch = rows[s:s + n]
            yield pa.record_batch([
                pa.array(range(s, s + len(ch)), pa.int64()), pa.array([r[0] for r in ch]),
                pa.array([r[1] for r in ch], pa.float64()), pa.array([r[2] for r in ch], pa.int64()),
                pa.array([r[3] for r in ch]), blob_array([open(r[0], "rb").read() for r in ch])], schema=sch)

    lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches()), out, schema=sch, mode="overwrite")
    import forebay.lance

    forebay.lance.index(out, blobs=["audio"], columns=["duration", "speaker"])
    hours = sum(r[1] for r in rows) / 3600
    print(f"{len(rows)} utterances, {hours:.1f} h -> {out}; NeMo manifest {nemo}")


if __name__ == "__main__":
    main()

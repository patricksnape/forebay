"""GOP over-read simulation from a real packet index (ffprobe).

For each random clip [t0, t0+clip): the reader must start at the last keyframe <= t0 (decode order)
and read/decode through the last packet whose pts falls in the clip. Reports:
  read amp   = bytes fetched / bytes of the clip's own packets
  decode amp = frames decoded / frames the clip needs (all frames, or `use` subsampled frames)
"""
import json, random, subprocess, sys, statistics as st

def index(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "packet=pts_time,pos,size,flags", "-of", "json", path], capture_output=True, text=True).stdout
    pk = [p for p in json.loads(out)["packets"] if "pts_time" in p]
    return [(float(p["pts_time"]), int(p["pos"]), int(p["size"]), "K" in p["flags"]) for p in pk]  # decode order

def sim(pk, clip, use, n, seed=0, aligned=False):
    rng = random.Random(seed)
    t_min = min(p[0] for p in pk); t_max = max(p[0] for p in pk) - clip
    keys = [i for i, p in enumerate(pk) if p[3]]
    ra, da, da_use, kb = [], [], [], []
    for _ in range(n):
        t0 = rng.choice([pk[k][0] for k in keys if pk[k][0] <= t_max]) if aligned else rng.uniform(t_min, t_max)
        t1 = t0 + clip - 1e-6
        inside = [i for i, p in enumerate(pk) if t0 <= p[0] < t1]
        last = max(inside)
        start = max(k for k in keys if k <= min(inside) and pk[k][0] <= t0 + 1e-9) if any(k <= min(inside) and pk[k][0] <= t0 + 1e-9 for k in keys) else keys[0]
        fetched = pk[last][1] + pk[last][2] - pk[start][1]
        own = sum(pk[i][2] for i in inside)
        decoded = last - start + 1
        ra.append(fetched / own); da.append(decoded / len(inside)); da_use.append(decoded / use); kb.append(fetched / 1024)
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
    return dict(read_med=st.median(ra), read_amp=st.mean(ra), read_amp_p95=q(ra, .95), dec_amp=st.mean(da), dec_amp_p95=q(da, .95),
                dec_per_used=st.mean(da_use), kib_per_clip=st.mean(kb))

if __name__ == "__main__":
    clip, use, n = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    aligned = sys.argv[4] == "aligned"; sys.argv.pop(4)
    print(f"clip={clip}s, frames used per clip={use}, {n} {'keyframe-aligned' if aligned else 'random'} clips")
    print(f"{'file':14} {'GOPs(s)':>8} {'read_med':>9} {'mean':>6} {'p95':>6} {'dec_amp':>8} {'p95':>6} {'dec/used':>9} {'KiB/clip':>9}")
    for f in sys.argv[4:]:
        pk = index(f); keys = [p[0] for p in pk if p[3]]
        gop = st.mean(b - a for a, b in zip(sorted(keys), sorted(keys)[1:]))
        r = sim(pk, clip, use, n, aligned=aligned)
        print(f"{f.rsplit('/',1)[-1]:14} {gop:8.2f} {r['read_med']:9.2f} {r['read_amp']:6.2f} {r['read_amp_p95']:6.2f} {r['dec_amp']:8.2f} {r['dec_amp_p95']:6.2f} {r['dec_per_used']:9.2f} {r['kib_per_clip']:9.0f}", flush=True)

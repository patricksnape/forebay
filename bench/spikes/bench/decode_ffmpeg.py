"""NVDEC vs CPU decode throughput via ffmpeg (frames stay on GPU in gpu mode)."""
import subprocess, sys, time
F = 1800
def dec(mode, f, par):
    if mode == "gpu":
        cmd = ["ffmpeg","-hide_banner","-loglevel","error","-hwaccel","cuda","-hwaccel_output_format","cuda","-i",f,"-an","-f","null","-"]
    else:
        cmd = ["ffmpeg","-hide_banner","-loglevel","error","-threads",str(max(1,12//par)),"-i",f,"-an","-f","null","-"]
    t = time.perf_counter()
    ps = [subprocess.Popen(cmd) for _ in range(par)]
    assert all(p.wait() == 0 for p in ps)
    fps = F*par/(time.perf_counter()-t)
    print(f"{mode:4} {f:16} x{par:<2} {fps:7.0f} fps", flush=True)
for f in sys.argv[1:]:
    for p in (1, 4): dec("gpu", f, p)
    dec("cpu", f, 1)

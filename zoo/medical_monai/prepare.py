"""8 MSD Spleen cases ingested twice: with image_threshold (MONAI's image_key / image_threshold
background: label 0 and HU > -57, i.e. > 0 after the tutorial's ScaleIntensityRange(-57, 164)) and
without. python zoo/medical_monai/prepare.py TASK09_SPLEEN OUT_DIR"""
import os
import shutil
import sys

from forebay.tools.ingest_volumes import ingest, msd_cases

task, out = sys.argv[1:3]
cases = list(msd_cases(task))[:8]
for name, thr in (("thr", -57.0), ("plain", None)):
    d = os.path.join(out, f"spleen8-{name}")
    shutil.rmtree(d, ignore_errors=True)
    ingest(d, cases, image_threshold=thr)
    print(d)

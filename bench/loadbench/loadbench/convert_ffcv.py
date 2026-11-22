"""ImageFolder -> FFCV .beton, with ffcv-imagenet's write_imagenet.py settings.

Canonical ResNet-50 settings (`./write_imagenet.sh 500 0.50 90`): write_mode=proportion,
max_resolution=500, compress_probability=0.5, jpeg_quality=90. FFCV re-encodes images (resized to
<= max_resolution; a `compress_probability` share as JPEG, the rest raw pixels).

    python -m loadbench.convert_ffcv <imagefolder root> <out.beton> [--max-res 500 --compress 0.5 --quality 90]
"""
import argparse


def main():
    from ffcv.fields import IntField, RGBImageField
    from ffcv.writer import DatasetWriter
    from torchvision.datasets import ImageFolder

    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--max-res", type=int, default=500)
    ap.add_argument("--compress", type=float, default=0.5)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--mode", default="proportion")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    w = DatasetWriter(a.out, {"image": RGBImageField(write_mode=a.mode, max_resolution=a.max_res,
                                                     compress_probability=a.compress, jpeg_quality=a.quality),
                              "label": IntField()}, num_workers=a.workers)
    w.from_indexed_dataset(ImageFolder(a.root), chunksize=100)


if __name__ == "__main__":
    main()

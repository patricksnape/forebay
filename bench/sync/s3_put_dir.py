"""Upload a local directory tree to S3 (rustfs bench bucket by default), in parallel.

    python bench/sync/s3_put_dir.py LOCAL_DIR s3://bucket/prefix [--endpoint http://localhost:9000]
Credentials from the environment (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY).
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor


def main():
    import boto3
    from boto3.s3.transfer import TransferConfig

    src, dst = sys.argv[1], sys.argv[2]
    endpoint = sys.argv[sys.argv.index("--endpoint") + 1] if "--endpoint" in sys.argv else "http://localhost:9000"
    bucket, _, prefix = dst.removeprefix("s3://").partition("/")
    s3 = boto3.client("s3", endpoint_url=endpoint)
    cfg = TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=8)
    files = [os.path.join(d, f) for d, _, fs in os.walk(src) for f in fs]

    def put(p):
        key = f"{prefix}/{os.path.relpath(p, src)}".lstrip("/")
        s3.upload_file(p, bucket, key, Config=cfg)
        return os.path.getsize(p)

    with ThreadPoolExecutor(8) as ex:
        total = sum(ex.map(put, files))
    print(f"{len(files)} files, {total / 1e9:.2f} GB -> s3://{bucket}/{prefix}")


if __name__ == "__main__":
    main()

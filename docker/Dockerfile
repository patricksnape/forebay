# syntax=docker/dockerfile:1
# forebay's Linux release wheel, built the way the release workflow builds it (.github/workflows/release.yml):
# the manylinux_2_28 image cibuildwheel uses, the same before-all script (LGPL FFmpeg, dav1d and libjpeg-turbo from
# source; CUDA's build-time parts; Rust), the Triton kernels' baseline PTX, auditwheel and ci/release/check_wheel.py.
#
#   docker build -f docker/Dockerfile --output dist .                          # x86_64
#   docker build -f docker/Dockerfile --build-arg ARCH=aarch64 --output dist .  # on an arm64 host
#
# The wheel lands in dist/. No GPU is needed to build it.
ARG ARCH=x86_64
FROM quay.io/pypa/manylinux_2_28_${ARCH} AS build
ARG TRITON_VERSION=3.8.0

# Dependencies first (their own layer: source edits do not rebuild them).
COPY ci/release /project/ci/release
RUN mkdir -p /project/python/forebay && bash /project/ci/release/before-all-linux.sh /project

# The environment [tool.cibuildwheel.linux.environment] in python/pyproject.toml sets.
ENV PATH=/root/.cargo/bin:/usr/local/cuda/bin:/opt/python/cp312-cp312/bin:$PATH \
    CUDA_PATH=/usr/local/cuda \
    PKG_CONFIG_PATH=/opt/forebay-deps/lib/pkgconfig \
    LD_LIBRARY_PATH=/opt/forebay-deps/lib
RUN pip install -q "maturin>=1.16,<2" numpy "triton==${TRITON_VERSION}" auditwheel

COPY . /project
WORKDIR /project/python
# Pass 1: a wheel to compile the built-in Triton kernels with (compute 7.5 PTX; no GPU needed).
RUN maturin build --release --features cuda -o /first \
 && pip install -q /first/*.whl \
 && (cd / && python -m forebay.kernels.aot --baseline /project/.triton-baseline)
# Pass 2: the release wheel, with the baseline embedded; repaired and checked as in CI.
RUN FOREBAY_TRITON_BASELINE=/project/.triton-baseline \
    maturin build --release --features cuda --strip --auditwheel skip -o /built \
 && auditwheel repair -w /wheelhouse /built/*.whl \
 && python /project/ci/release/check_wheel.py /wheelhouse/*.whl

FROM scratch
COPY --from=build /wheelhouse /

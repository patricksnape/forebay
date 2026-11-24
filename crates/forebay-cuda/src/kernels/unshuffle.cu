// Byte un-shuffle: each input row holds all elements' byte 0, then all byte 1, ... (`elem` planes
// of `n` bytes); the output row gets the elements back in order. Input rows are `in_stride` bytes
// apart, output rows `out_stride`. Grid (ceil(n / 256), rows), block 256: one thread per element.
extern "C" __global__ void unshuffle(const unsigned char* in, unsigned char* out, unsigned long long n,
                                     int elem, unsigned long long in_stride,
                                     unsigned long long out_stride) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned char* src = in + (unsigned long long)blockIdx.y * in_stride;
    unsigned char* dst = out + (unsigned long long)blockIdx.y * out_stride + i * elem;
    if (elem == 4) {
        uchar4 v = make_uchar4(src[i], src[n + i], src[2 * n + i], src[3 * n + i]);
        if ((((unsigned long long)dst) & 3) == 0) {
            *(uchar4*)dst = v;
        } else {
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
    } else {
        for (int k = 0; k < elem; k++) dst[k] = src[k * n + i];
    }
}

// Undo forebay_codec's Rgb8 filter in place: the stored bytes are (R - G, G, B - G) minus the row
// above (mod 256). A running sum down each column restores (R - G, G, B - G); adding G back gives
// RGB. One thread per pixel column of each image (grid (ceil(max_w / 128), images), block 128);
// neighbouring threads touch neighbouring pixels in every row.
struct Rgb8Image {
    unsigned long long offset;
    int width;
    int height;
};
extern "C" __global__ void unfilter_rgb8(unsigned char* base, const Rgb8Image* images) {
    Rgb8Image m = images[blockIdx.y];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= m.width) return;
    unsigned char* p = base + m.offset + 3ull * x;
    unsigned long long stride = 3ull * m.width;
    unsigned char r = 0, g = 0, b = 0;
    for (int y = 0; y < m.height; y++) {
        unsigned char* q = p + y * stride;
        r += q[0]; g += q[1]; b += q[2];
        q[0] = (unsigned char)(r + g);
        q[1] = g;
        q[2] = (unsigned char)(b + g);
    }
}

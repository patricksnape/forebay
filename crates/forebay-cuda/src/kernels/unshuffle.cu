// Byte un-shuffle: `in` holds, per row, all elements' byte 0, then all byte 1, ... (`elem` planes of
// `n` bytes); `out` gets the elements back in order. Rows are `n * elem` bytes apart in both.
// Grid (ceil(n / 256), rows), block 256: one thread per element.
extern "C" __global__ void unshuffle(const unsigned char* in, unsigned char* out, unsigned long long n,
                                     int elem) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long row = (unsigned long long)blockIdx.y * n * elem;
    const unsigned char* src = in + row;
    unsigned char* dst = out + row + i * elem;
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

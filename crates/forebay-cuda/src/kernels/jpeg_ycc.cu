// JPEG planes (nvJPEG NVJPEG_OUTPUT_YUV: Y, Cb, Cr at their sampled sizes) -> interleaved RGB with
// libjpeg-turbo's default (TurboJPEG, fancy upsampling) arithmetic: the upsamplers of jdsample.c
// (h2v1 / h2v2 / h1v2 fancy, replication otherwise, fullsize for 4:4:4) and the integer YCbCr -> RGB
// of jdcolor.c (ycc_rgb_convert). nvJPEG's own RGB output replicates chroma (~8 levels mean error at
// sharp colour edges of 4:2:0 images); with this kernel every layout differs from the CPU decoder
// only by nvJPEG's IDCT (not libjpeg's islow: <= 3 levels on a few % of pixels, as for 4:4:4).

__device__ __forceinline__ int clamp255(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

// Chroma at output pixel (x, y): plane `p` of cw x ch at pitch cp, sampled hs x vs (1, 2 or 4) times
// coarser than luma; fancy (h2v1 / h2v2 / h1v2 with libjpeg's conditions) or replicated.
__device__ int chroma(const unsigned char* p, int cp, int cw, int ch, int hs, int vs, int x, int y) {
    if (hs == 1 && vs == 1) return p[y * cp + x];
    if (hs == 2 && vs == 2 && cw > 2) {
        // h2v2_fancy_upsample: column sums of this row x 3 + the row above (even y) / below (odd y),
        // rows past the edges replicated (libjpeg's context rows).
        int r = y >> 1;
        int r1 = (y & 1) ? min(r + 1, ch - 1) : max(r - 1, 0);
        int c = x >> 1;
        const unsigned char* a = p + r * cp;
        const unsigned char* b = p + r1 * cp;
        int t = a[c] * 3 + b[c];
        if ((x & 1) == 0) {
            if (c == 0) return (t * 4 + 8) >> 4;
            int l = a[c - 1] * 3 + b[c - 1];
            return (t * 3 + l + 8) >> 4;
        }
        if (c == cw - 1) return (t * 4 + 7) >> 4;
        int n = a[c + 1] * 3 + b[c + 1];
        return (t * 3 + n + 7) >> 4;
    }
    if (hs == 2 && vs == 1 && cw > 2) {
        // h2v1_fancy_upsample.
        const unsigned char* a = p + y * cp;
        int c = x >> 1;
        int v = a[c];
        if ((x & 1) == 0) return c == 0 ? v : (v * 3 + a[c - 1] + 1) >> 2;
        return c == cw - 1 ? v : (v * 3 + a[c + 1] + 2) >> 2;
    }
    if (hs == 1 && vs == 2) {
        // h1v2_fancy_upsample (no width condition): bias 1 for the upper row, 2 for the lower.
        int r = y >> 1;
        int r1 = (y & 1) ? min(r + 1, ch - 1) : max(r - 1, 0);
        int t = p[r * cp + x] * 3 + p[r1 * cp + x];
        return (t + ((y & 1) ? 2 : 1)) >> 2;
    }
    // h2v1 / h2v2 on narrow planes, 4:1:1, 4:1:0: int_upsample (replication).
    return p[min(y / vs, ch - 1) * cp + min(x / hs, cw - 1)];
}

extern "C" __global__ void jpeg_ycc_to_rgbi(const unsigned char* py, int yp, const unsigned char* pcb,
                                            const unsigned char* pcr, int cp, int cw, int ch, int hs, int vs,
                                            int gray, unsigned char* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int Y = py[y * yp + x];
    unsigned char* o = out + ((size_t)y * w + x) * 3;
    if (gray) {
        o[0] = o[1] = o[2] = (unsigned char)Y;
        return;
    }
    int cb = chroma(pcb, cp, cw, ch, hs, vs, x, y) - 128;
    int cr = chroma(pcr, cp, cw, ch, hs, vs, x, y) - 128;
    // jdcolor.c: SCALEBITS 16, FIX(x) = x * 65536 + 0.5, ONE_HALF = 32768, arithmetic right shifts.
    int r = Y + ((91881 * cr + 32768) >> 16);
    int g = Y + ((-22554 * cb + 32768 - 46802 * cr) >> 16);
    int b = Y + ((116130 * cb + 32768) >> 16);
    o[0] = (unsigned char)clamp255(r);
    o[1] = (unsigned char)clamp255(g);
    o[2] = (unsigned char)clamp255(b);
}

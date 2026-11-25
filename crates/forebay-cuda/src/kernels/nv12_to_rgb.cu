// NV12 (pitched, as mapped from NVDEC) -> RGB uint8, with optional bilinear resize.
// One thread per output pixel. Sampling uses pixel centres (align_corners = false).
// Chroma is sampled bilinearly at its own (half) resolution with the same convention.

struct ColorParams {
    float y_off, y_scale;      // Y' = (Y - y_off) * y_scale
    float c_scale;             // C' = (C - 128) * c_scale
    float r_cr, g_cb, g_cr, b_cb;
    int gbr;                   // identity matrix: Y = G, Cb = B, Cr = R (full range)
    int pad;                   // crops: -1 = edge pixels outside the frame, else 0xRRGGBB there
};

__device__ __forceinline__ bool outside(float sx, float sy, int sw, int sh) {
    return sx < -0.5f || sy < -0.5f || sx > sw - 0.5f || sy > sh - 0.5f;
}

__device__ __forceinline__ void store_bytes(unsigned char* out, int dw, int dh, int dx, int dy, int planar,
                                            unsigned char r, unsigned char g, unsigned char b) {
    size_t i = (size_t)dy * dw + dx;
    if (planar) {
        size_t plane = (size_t)dw * dh;
        out[i] = r; out[plane + i] = g; out[2 * plane + i] = b;
    } else {
        out[3 * i] = r; out[3 * i + 1] = g; out[3 * i + 2] = b;
    }
}

__device__ __forceinline__ float sample(const unsigned char* p, int pitch, int w, int h, int stride, int comp,
                                        float x, float y) {
    x = fminf(fmaxf(x, 0.f), (float)(w - 1));
    y = fminf(fmaxf(y, 0.f), (float)(h - 1));
    int x0 = (int)x, y0 = (int)y;
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float fx = x - x0, fy = y - y0;
    float a = p[y0 * pitch + x0 * stride + comp], b = p[y0 * pitch + x1 * stride + comp];
    float c = p[y1 * pitch + x0 * stride + comp], d = p[y1 * pitch + x1 * stride + comp];
    return (a * (1.f - fx) + b * fx) * (1.f - fy) + (c * (1.f - fx) + d * fx) * fy;
}

__device__ __forceinline__ unsigned char clamp_u8(float v) {
    return (unsigned char)fminf(fmaxf(rintf(v), 0.f), 255.f);
}

extern "C" __global__ void nv12_to_rgb(const unsigned char* luma, const unsigned char* chroma, int pitch,
                                       int sw, int sh, unsigned char* out, int dw, int dh, int planar,
                                       ColorParams cp) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dw || dy >= dh) return;
    float sx = (dx + 0.5f) * (float)sw / (float)dw - 0.5f;
    float sy = (dy + 0.5f) * (float)sh / (float)dh - 0.5f;
    float Y = (sw == dw && sh == dh) ? (float)luma[dy * pitch + dx] : sample(luma, pitch, sw, sh, 1, 0, sx, sy);
    int cw = (sw + 1) / 2, ch = (sh + 1) / 2;
    float cx = (sx + 0.5f) * 0.5f - 0.5f, cy = (sy + 0.5f) * 0.5f - 0.5f;
    float U = sample(chroma, pitch, cw, ch, 2, 0, cx, cy);
    float V = sample(chroma, pitch, cw, ch, 2, 1, cx, cy);
    float y = (Y - cp.y_off) * cp.y_scale;
    float u = (U - 128.f) * cp.c_scale, v = (V - 128.f) * cp.c_scale;
    unsigned char r = clamp_u8(y + cp.r_cr * v);
    unsigned char g = clamp_u8(y + cp.g_cb * u + cp.g_cr * v);
    unsigned char b = clamp_u8(y + cp.b_cb * u);
    size_t i = (size_t)dy * dw + dx;
    if (planar) {
        size_t plane = (size_t)dw * dh;
        out[i] = r; out[plane + i] = g; out[2 * plane + i] = b;
    } else {
        out[3 * i] = r; out[3 * i + 1] = g; out[3 * i + 2] = b;
    }
}

// Same, sampling the source rectangle (rx, ry, rw, rh) (display pixels; may extend past the frame:
// edge pixels repeat) into the dw x dh output: a crop + resize in one pass.
extern "C" __global__ void nv12_to_rgb_crop(const unsigned char* luma, const unsigned char* chroma, int pitch,
                                            int sw, int sh, unsigned char* out, int dw, int dh, int planar,
                                            ColorParams cp, float rx, float ry, float rw, float rh) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dw || dy >= dh) return;
    float sx = rx + (dx + 0.5f) * rw / (float)dw - 0.5f;
    float sy = ry + (dy + 0.5f) * rh / (float)dh - 0.5f;
    if (cp.pad >= 0 && outside(sx, sy, sw, sh)) {
        store_bytes(out, dw, dh, dx, dy, planar, (cp.pad >> 16) & 255, (cp.pad >> 8) & 255, cp.pad & 255);
        return;
    }
    float Y = sample(luma, pitch, sw, sh, 1, 0, sx, sy);
    int cw = (sw + 1) / 2, ch = (sh + 1) / 2;
    float cx = (sx + 0.5f) * 0.5f - 0.5f, cy = (sy + 0.5f) * 0.5f - 0.5f;
    float U = sample(chroma, pitch, cw, ch, 2, 0, cx, cy);
    float V = sample(chroma, pitch, cw, ch, 2, 1, cx, cy);
    float y = (Y - cp.y_off) * cp.y_scale;
    float u = (U - 128.f) * cp.c_scale, v = (V - 128.f) * cp.c_scale;
    unsigned char r = clamp_u8(y + cp.r_cr * v);
    unsigned char g = clamp_u8(y + cp.g_cb * u + cp.g_cr * v);
    unsigned char b = clamp_u8(y + cp.b_cb * u);
    size_t i = (size_t)dy * dw + dx;
    if (planar) {
        size_t plane = (size_t)dw * dh;
        out[i] = r; out[plane + i] = g; out[2 * plane + i] = b;
    } else {
        out[3 * i] = r; out[3 * i + 1] = g; out[3 * i + 2] = b;
    }
}

__device__ __forceinline__ void store_rgb(unsigned char* out, int dw, int dh, int dx, int dy, int planar,
                                          ColorParams cp, float Y, float U, float V) {
    unsigned char r, g, b;
    if (cp.gbr) {
        r = clamp_u8(V); g = clamp_u8(Y); b = clamp_u8(U);
    } else {
        float y = (Y - cp.y_off) * cp.y_scale;
        float u = (U - 128.f) * cp.c_scale, v = (V - 128.f) * cp.c_scale;
        r = clamp_u8(y + cp.r_cr * v);
        g = clamp_u8(y + cp.g_cb * u + cp.g_cr * v);
        b = clamp_u8(y + cp.b_cb * u);
    }
    size_t i = (size_t)dy * dw + dx;
    if (planar) {
        size_t plane = (size_t)dw * dh;
        out[i] = r; out[plane + i] = g; out[2 * plane + i] = b;
    } else {
        out[3 * i] = r; out[3 * i + 1] = g; out[3 * i + 2] = b;
    }
}

// Planar 8-bit 4:4:4 (Y, U, V planes of `pitch` bytes per row, as NVDEC's YUV444 surfaces and
// libavcodec's yuv444p / gbrp): source rectangle (rx, ry, rw, rh) -> dw x dh RGB. A rectangle equal to
// the frame at the frame's size samples exact pixel centres (a lossless RGB stream comes out exact).
extern "C" __global__ void yuv444_to_rgb_crop(const unsigned char* py, const unsigned char* pu,
                                              const unsigned char* pv, int pitch, int sw, int sh,
                                              unsigned char* out, int dw, int dh, int planar, ColorParams cp,
                                              float rx, float ry, float rw, float rh) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dw || dy >= dh) return;
    float sx = rx + (dx + 0.5f) * rw / (float)dw - 0.5f;
    float sy = ry + (dy + 0.5f) * rh / (float)dh - 0.5f;
    if (cp.pad >= 0 && outside(sx, sy, sw, sh)) {
        store_bytes(out, dw, dh, dx, dy, planar, (cp.pad >> 16) & 255, (cp.pad >> 8) & 255, cp.pad & 255);
        return;
    }
    float Y = sample(py, pitch, sw, sh, 1, 0, sx, sy);
    float U = sample(pu, pitch, sw, sh, 1, 0, sx, sy);
    float V = sample(pv, pitch, sw, sh, 1, 0, sx, sy);
    store_rgb(out, dw, dh, dx, dy, planar, cp, Y, U, V);
}

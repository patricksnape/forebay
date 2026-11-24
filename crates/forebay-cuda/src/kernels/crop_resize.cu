// Batched crop + resize: packed RGB images of different sizes (one staging buffer) -> planar uint8
// [B, 3, dh, dw]. One thread per output pixel (all three channels). Downscaling averages n x n
// bilinear samples spread over the output pixel's footprint (n = ceil(scale), capped at 4): close to
// area resampling (OpenCV INTER_AREA, as FFCV uses) without a separate filter pass.

struct CropDesc {
    unsigned long long offset;  // byte offset of the image in the staging buffer
    int width, height;          // decoded image size (packed RGB, pitch = width * 3)
    float x, y, w, h;           // crop inside the decoded image, in pixels
    int flip;                   // bit 0: mirror horizontally; bit 1: black outside the image (letterbox)
};

__device__ __forceinline__ void bilinear(const unsigned char* p, int w, int h, float x, float y, float* rgb) {
    x = fminf(fmaxf(x, 0.f), (float)(w - 1));
    y = fminf(fmaxf(y, 0.f), (float)(h - 1));
    int x0 = (int)x, y0 = (int)y;
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float fx = x - x0, fy = y - y0;
    const unsigned char* a = p + (y0 * w + x0) * 3;
    const unsigned char* b = p + (y0 * w + x1) * 3;
    const unsigned char* c = p + (y1 * w + x0) * 3;
    const unsigned char* d = p + (y1 * w + x1) * 3;
    for (int k = 0; k < 3; ++k)
        rgb[k] += (a[k] * (1.f - fx) + b[k] * fx) * (1.f - fy) + (c[k] * (1.f - fx) + d[k] * fx) * fy;
}

extern "C" __global__ void crop_resize(const unsigned char* staging, const CropDesc* descs, unsigned char* out,
                                       int dw, int dh) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    if (dx >= dw || dy >= dh) return;
    CropDesc d = descs[b];
    const unsigned char* img = staging + d.offset;
    float sx = d.w / dw, sy = d.h / dh;
    int nx = min(4, max(1, (int)ceilf(sx))), ny = min(4, max(1, (int)ceilf(sy)));
    int ox = (d.flip & 1) ? dw - 1 - dx : dx;
    bool pad = (d.flip & 2) != 0;
    float rgb[3] = {0.f, 0.f, 0.f};
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            float x = d.x + (ox + (i + 0.5f) / nx) * sx - 0.5f;
            float y = d.y + (dy + (j + 0.5f) / ny) * sy - 0.5f;
            // Letterbox: samples past the image are black (else the edge repeats).
            if (pad && (x < -0.5f || y < -0.5f || x > d.width - 0.5f || y > d.height - 0.5f)) continue;
            bilinear(img, d.width, d.height, x, y, rgb);
        }
    float inv = 1.f / (nx * ny);
    size_t plane = (size_t)dw * dh, base = (size_t)b * 3 * plane + (size_t)dy * dw + dx;
    for (int k = 0; k < 3; ++k) out[base + k * plane] = (unsigned char)fminf(fmaxf(rintf(rgb[k] * inv), 0.f), 255.f);
}

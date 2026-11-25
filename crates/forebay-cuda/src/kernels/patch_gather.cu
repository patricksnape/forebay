// Patch assembly from GPU-decompressed volume chunks (forebay patch lane, decompress="gpu").
// Each chunk's image / label FBZC blob was decompressed by nvCOMP into `dec`, still byte-shuffled
// (img_elem > 1: byte k of element i at k * n + i); the gather reads the shuffled bytes directly, so
// there is no separate unshuffle pass. Voxels outside the volume (or of a failed slot / chunk) get
// the pad value (image) and 0 (label).
struct SlotDesc {
    long long start[3];  // box start in the volume (may be negative / past the end)
    int dims[3];         // volume (D, H, W)
    int chunk[3];        // chunk grid size
    int c0[3];           // first chunk coordinate of the table
    int tn[3];           // table extent (chunks per axis); 0 = box outside the volume
    int table;           // first ChunkDesc of this slot
    int valid;           // 0: the slot failed (all pad)
};
struct ChunkDesc {
    unsigned long long img;  // byte offset in dec of the (shuffled) image chunk
    unsigned long long lab;  // byte offset in dec of the label chunk
    int img_elem;            // shuffle element size of the image blob (<= 1: not shuffled)
    int lab_elem;            // (label blobs: 1 byte per voxel; > 1 shuffled)
    int cs[3];               // this chunk's size (edge chunks are smaller)
    int ok;                  // 0: missing / failed chunk (pad)
};

// grid (ceil(pw / 64), ph, pd * B), block 64. Image out [B, C, pd, ph, pw] of esize-byte elements,
// label out [B, 1, pd, ph, pw] uint8.
extern "C" __global__ void patch_gather(const unsigned char* __restrict__ dec, const SlotDesc* __restrict__ slots,
                                        const ChunkDesc* __restrict__ chunks, unsigned char* __restrict__ out_img,
                                        unsigned char* __restrict__ out_lab, int pd, int ph, int pw, int channels,
                                        int esize, unsigned long long padv) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= pw) return;
    int y = blockIdx.y;
    int z = blockIdx.z % pd;
    int b = blockIdx.z / pd;
    const SlotDesc s = slots[b];
    long long g[3] = {s.start[0] + z, s.start[1] + y, s.start[2] + x};
    size_t pvox = (size_t)pd * ph * pw;
    size_t vox = ((size_t)z * ph + y) * pw + x;
    unsigned char* oi = out_img + (size_t)b * channels * pvox * esize;
    unsigned char* ol = out_lab + (size_t)b * pvox;
    bool inside = s.valid && s.tn[0] > 0 && g[0] >= 0 && g[1] >= 0 && g[2] >= 0 && g[0] < s.dims[0] &&
                  g[1] < s.dims[1] && g[2] < s.dims[2];
    const ChunkDesc* c = 0;
    int l[3];
    if (inside) {
        int cc[3];
        for (int k = 0; k < 3; k++) {
            cc[k] = (int)(g[k] / s.chunk[k]);
            l[k] = (int)(g[k] - (long long)cc[k] * s.chunk[k]);
        }
        int ti = ((cc[0] - s.c0[0]) * s.tn[1] + (cc[1] - s.c0[1])) * s.tn[2] + (cc[2] - s.c0[2]);
        c = &chunks[s.table + ti];
        if (!c->ok) inside = false;
    }
    if (!inside) {
        for (int ch = 0; ch < channels; ch++)
            for (int k = 0; k < esize; k++) oi[((size_t)ch * pvox + vox) * esize + k] = (unsigned char)(padv >> (8 * k));
        ol[vox] = 0;
        return;
    }
    size_t n = (size_t)channels * c->cs[0] * c->cs[1] * c->cs[2];
    for (int ch = 0; ch < channels; ch++) {
        size_t i = (((size_t)ch * c->cs[0] + l[0]) * c->cs[1] + l[1]) * c->cs[2] + l[2];
        for (int k = 0; k < esize; k++) {
            unsigned char v = c->img_elem > 1 ? dec[c->img + (size_t)k * n + i] : dec[c->img + i * esize + k];
            oi[((size_t)ch * pvox + vox) * esize + k] = v;
        }
    }
    size_t il = ((size_t)l[0] * c->cs[1] + l[1]) * c->cs[2] + l[2];
    ol[vox] = dec[c->lab + il];
}

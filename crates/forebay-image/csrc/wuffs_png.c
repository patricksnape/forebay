/* PNG -> packed 8-bit RGB with Wuffs (vendor/wuffs). Wuffs picks its SIMD paths at run time. */
#define WUFFS_IMPLEMENTATION
#define WUFFS_CONFIG__MODULES
#define WUFFS_CONFIG__MODULE__BASE
#define WUFFS_CONFIG__MODULE__ADLER32
#define WUFFS_CONFIG__MODULE__CRC32
#define WUFFS_CONFIG__MODULE__DEFLATE
#define WUFFS_CONFIG__MODULE__PNG
#define WUFFS_CONFIG__MODULE__ZLIB
#include "../vendor/wuffs/wuffs-v0.4.c"

#include <stdlib.h>

/* Decode `data` into `out` (capacity `cap` bytes, packed RGB). Returns 0 on success, writing the size
 * to *w, *h; -1 on a decode error, -2 if `out` is too small (then *w, *h hold the size). */
int forebay_wuffs_png_rgb(const uint8_t *data, size_t len, uint8_t *out, size_t cap, uint32_t *w,
                          uint32_t *h) {
    wuffs_png__decoder *dec = wuffs_png__decoder__alloc();
    if (!dec) return -1;
    int rc = -1;
    uint8_t *wb = NULL;
    wuffs_base__io_buffer src = wuffs_base__ptr_u8__reader((uint8_t *)data, len, true);
    wuffs_base__image_config ic;
    if (wuffs_png__decoder__decode_image_config(dec, &ic, &src).repr) goto done;
    *w = wuffs_base__pixel_config__width(&ic.pixcfg);
    *h = wuffs_base__pixel_config__height(&ic.pixcfg);
    if ((uint64_t)*w * *h * 3 > cap) { rc = -2; goto done; }
    wuffs_base__pixel_config__set(&ic.pixcfg, WUFFS_BASE__PIXEL_FORMAT__RGB,
                                  WUFFS_BASE__PIXEL_SUBSAMPLING__NONE, *w, *h);
    wuffs_base__pixel_buffer pb;
    if (wuffs_base__pixel_buffer__set_from_slice(
            &pb, &ic.pixcfg, wuffs_base__make_slice_u8(out, (size_t)*w * *h * 3)).repr)
        goto done;
    size_t need = wuffs_png__decoder__workbuf_len(dec).max_incl;
    wb = need ? malloc(need) : NULL;
    if (need && !wb) goto done;
    if (wuffs_png__decoder__decode_frame(dec, &pb, &src, WUFFS_BASE__PIXEL_BLEND__SRC,
                                         wuffs_base__make_slice_u8(wb, need), NULL).repr)
        goto done;
    rc = 0;
done:
    free(wb);
    free(dec);
    return rc;
}

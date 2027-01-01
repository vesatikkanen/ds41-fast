#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Bounded-memory allocator for PNG + JPEG decoding via stb_image.h.
// Prevents decompression bombs from exhausting host RAM on DGX Spark / macOS.
static _Thread_local size_t g_budget = 0;

static void *bounded_malloc(size_t size) {
    if (size > g_budget) return NULL;
    g_budget -= size;
    return malloc(size);
}

static void *bounded_realloc_sized(void *ptr, size_t oldsz, size_t newsz) {
    if (!ptr) return bounded_malloc(newsz);
    if (newsz == 0) {
        free(ptr);
        return NULL;
    }
    if (newsz > oldsz) {
        size_t delta = newsz - oldsz;
        if (delta > g_budget) return NULL;
        g_budget -= delta;
    }
    return realloc(ptr, newsz);
}

static void bounded_free(void *ptr) {
    free(ptr);
}

#define STBI_MALLOC(sz)                  bounded_malloc(sz)
#define STBI_REALLOC_SIZED(p, old, nw)   bounded_realloc_sized((p), (old), (nw))
#define STBI_FREE(p)                     bounded_free(p)
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_SIMD
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "vendor/stb_image.h"

int ds41_img_info(const unsigned char *data, int len, int *w, int *h, size_t budget) {
    if (!data || len <= 0 || !w || !h) return 0;
    g_budget = budget;
    int comp = 0;
    return stbi_info_from_memory(data, len, w, h, &comp);
}

int ds41_img_decode_rgb(
    const unsigned char *data,
    int len,
    unsigned char *dst_rgb,
    int expected_w,
    int expected_h,
    size_t budget
) {
    if (!data || len <= 0 || !dst_rgb || expected_w <= 0 || expected_h <= 0) return 0;
    g_budget = budget;
    int w = 0, h = 0, comp = 0;
    unsigned char *pixels = stbi_load_from_memory(data, len, &w, &h, &comp, 3);
    if (!pixels) return 0;
    if (w != expected_w || h != expected_h) {
        stbi_image_free(pixels);
        return 0;
    }
    const size_t nbytes = (size_t)w * (size_t)h * 3u;
    memcpy(dst_rgb, pixels, nbytes);
    stbi_image_free(pixels);
    return 1;
}

// ============================================================================
// WebP decoding via the vendored single-file libwebp decoder (vendor/webpdec.h): portable C without SIMD and file I/O.
// Where it comes from is in CREDITS.md.
//
// libwebp has no allocator hooks, so malloc and calloc are replaced by macros for this file only and count against the same
// budget as above. It calls no realloc. An allocation over the budget returns NULL, and libwebp fails the decode cleanly.
//
// The result is what Pillow's convert('RGB') gives for the first frame: the alpha channel is dropped, not blended.
#include <math.h>
#include <assert.h>
#include <limits.h>

static void *bounded_webp_malloc(size_t size) {
    if (size > g_budget) return NULL;
    g_budget -= size;
    return malloc(size ? size : 1);
}

static void *bounded_webp_calloc(size_t n, size_t sz) {
    if (n != 0 && sz > SIZE_MAX / n) return NULL;
    const size_t total = n * sz;
    if (total > g_budget) return NULL;
    g_budget -= total;
    return calloc(n ? n : 1, sz ? sz : 1);
}

#define malloc(sz) bounded_webp_malloc(sz)
#define calloc(n, sz) bounded_webp_calloc(n, sz)
// libwebp fills its tables of functions at the first picture, and two pictures may be the first at the same moment. This
// define puts a lock around that. libwebp starts a thread only if `use_threads` is set, which nothing here does.
#define WEBP_USE_THREAD
#define WEBPDEC_IMPLEMENTATION
#include "vendor/webpdec.h"
#undef malloc
#undef calloc
_Static_assert(sizeof(VP8LDspInit_body_lock) == sizeof(pthread_mutex_t), "libwebp must set itself up under a lock");

int ds41_webp_info(const unsigned char *data, int len, int *w, int *h, size_t budget) {
    if (!data || len <= 0 || !w || !h) return 0;
    g_budget = budget;
    return WebPGetInfo(data, (size_t)len, w, h) ? 1 : 0;
}

int ds41_webp_decode_rgb(
    const unsigned char *data,
    int len,
    unsigned char *dst_rgb,
    int expected_w,
    int expected_h,
    size_t budget
) {
    if (!data || len <= 0 || !dst_rgb || expected_w <= 0 || expected_h <= 0) return 0;
    g_budget = budget;

    // A still file is one frame that fills the picture. The first frame of an animated one may be smaller, the rest is black
    // (transparent black in libwebp's own canvas). So each is decoded into its place, without a canvas of its own.
    const WebPData file = {data, (size_t)len};
    WebPDemuxer *demux = WebPDemux(&file);
    WebPIterator frame;
    int ok = 0;
    if (demux && WebPDemuxGetI(demux, WEBP_FF_CANVAS_WIDTH) == (uint32_t)expected_w &&
        WebPDemuxGetI(demux, WEBP_FF_CANVAS_HEIGHT) == (uint32_t)expected_h && WebPDemuxGetFrame(demux, 1, &frame)) {
        const size_t stride = (size_t)expected_w * 3u, size = stride * (size_t)expected_h;
        const size_t start = (size_t)frame.y_offset * stride + (size_t)frame.x_offset * 3u;
        // Alpha is dropped, so its chunk before the image is skipped: decoding it can take more memory than the picture.
        const uint8_t *image = frame.fragment.bytes;
        size_t left = frame.fragment.size;
        while (left > 8 && memcmp(image, "VP8", 3) != 0) {
            const size_t payload = GetLE32(image + 4), chunk = 8 + payload + (payload & 1);
            if (chunk > left) break;
            image += chunk;
            left -= chunk;
        }
        memset(dst_rgb, 0, size);
        ok = start < size && WebPDecodeRGBInto(image, left, dst_rgb + start, size - start, (int)stride) != NULL;
        WebPDemuxReleaseIterator(&frame);
    }
    WebPDemuxDelete(demux);
    return ok;
}

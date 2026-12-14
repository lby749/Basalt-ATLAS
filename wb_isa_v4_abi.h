#ifndef WB_ISA_V4_ABI_H
#define WB_ISA_V4_ABI_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if CHAR_BIT < 8 || CHAR_BIT > 8
#error WB-Lang v4 requires 8-bit bytes
#endif

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define WB4_STATIC_ASSERT(e, name) _Static_assert((e), #name)
#else
#define WB4_STATIC_ASSERT(e, name) \
    typedef char wb4_static_assert_##name[(e) ? 1 : -1]
#endif

#define WB4_VERSION_MAJOR 4u
#define WB4_VERSION_MINOR 0u
#define WB4_HEADER_BYTES 128u
#define WB4_DIRECTORY_BYTES 32u
#define WB4_SHA_BYTES 32u
#define WB4_MAX_SECTIONS 4u
#define WB4_RANK 16u
#define WB4_GIVENS_COUNT 120u
#define WB4_LATCH_T0 32u
#define WB4_ADAPTER_ABI 1u
#define WB4_SM75_SMEM_MAX UINT32_C(65536)

/* ASCII octets, independent of the C execution character set. */
#define WB4_MAGIC_WP "\x57\x42\x57\x50\x30\x30\x30\x32"
#define WB4_MAGIC_RP "\x57\x42\x52\x50\x30\x30\x30\x32"
#define WB4_MAGIC_BK "\x57\x42\x49\x53\x41\x42\x4b\x32"

#define WB4_F_GATE     UINT32_C(0x04)
#define WB4_F_ORTH_ADD UINT32_C(0x08)
#define WB4_F_LATCH    UINT32_C(0x10)
#define WB4_F_ROTATE   UINT32_C(0x20)
#define WB4_F_DFLASH2  UINT32_C(0x40)
#define WB4_F_LAYER    UINT32_C(0x3c)
#define WB4_F_ALL      UINT32_C(0x7c)

#define WB4_D_GATE   UINT32_C(0x01)
#define WB4_D_ORTH   UINT32_C(0x02)
#define WB4_D_ROTATE UINT32_C(0x04)
#define WB4_D_LATCH  UINT32_C(0x08)
#define WB4_D_ALL    UINT32_C(0x0f)

#define WB4_P_WEIGHT     UINT32_C(0x01)
#define WB4_P_CONNECT    UINT32_C(0x02)
#define WB4_P_RESIDUAL   UINT32_C(0x04)
#define WB4_P_ACTIVATION UINT32_C(0x08)
#define WB4_P_ALL        UINT32_C(0x0f)

enum wb4_kind {
    WB4_KIND_NONE = 0,
    WB4_KIND_WP = 1,
    WB4_KIND_RP = 2,
    WB4_KIND_BK = 3
};

enum wb4_section {
    WB4_S_LAYER = 1,
    WB4_S_OP = 2,
    WB4_S_TENSOR = 3,
    WB4_S_DATA = 4,
    WB4_S_PATCH_META = 5,
    WB4_S_EDIT = 6,
    WB4_S_BACKEND = 7
};

enum wb4_opcode {
    WB4_OP_WEIGHT = 1,
    WB4_OP_CONNECT = 2,
    WB4_OP_RESIDUAL = 3,
    WB4_OP_ACTIVATION = 4
};

enum wb4_activation {
    WB4_ACT_IDENTITY = 0,
    WB4_ACT_RELU = 1
};

enum wb4_dtype {
    WB4_DTYPE_F32 = 1
};

enum wb4_gate_result {
    WB4_GATE_CLOSED = 0,
    WB4_GATE_POS = 1,
    WB4_GATE_NEG = 2
};

enum wb4_sm {
    WB4_SM_TURING = 75,
    WB4_SM_AMPERE = 80,
    WB4_SM_ADA = 89,
    WB4_SM_BLACKWELL = 120
};

enum wb4_status {
    WB4_OK = 0,
    WB4_ERR_ARGUMENT = 1,
    WB4_ERR_FORMAT = 2,
    WB4_ERR_CRC = 3,
    WB4_ERR_SHA_HOOK = 4,
    WB4_ERR_SHA = 5
};

/* These are octet arrays, not native integers or native floats. */
typedef unsigned char wb4_le16[2];
typedef unsigned char wb4_le32[4];
typedef unsigned char wb4_le64[8];
typedef unsigned char wb4_f32le[4];
typedef unsigned char wb4_f64le[8];

typedef struct wb4_header {
    unsigned char magic[8];
    wb4_le16 major;
    wb4_le16 minor;
    wb4_le32 header_bytes;
    wb4_le64 file_bytes;
    wb4_le64 directory_offset;
    wb4_le32 directory_count;
    wb4_le32 directory_entry_bytes;
    wb4_le32 features;
    wb4_le32 crc32;
    unsigned char sha256[WB4_SHA_BYTES];
    unsigned char bind_sha256[WB4_SHA_BYTES];
    unsigned char reserved[16];
} wb4_header;

typedef struct wb4_dirent {
    wb4_le32 kind;
    wb4_le32 stride;
    wb4_le64 offset;
    wb4_le64 bytes;
    wb4_le64 count;
} wb4_dirent;

typedef struct wb4_layer {
    wb4_le32 hook_id;
    wb4_le32 width;
    wb4_le32 first_op;
    wb4_le32 op_count;
    wb4_le32 flags;
    wb4_le32 diagnostics;
    wb4_le32 axis_pos;
    wb4_le32 axis_neg;
    wb4_le32 basis;
    wb4_le32 givens;
    wb4_le16 rotation_rank;
    wb4_le16 latch_t0;
    wb4_f32le mu_pos;
    wb4_f32le mu_neg;
    wb4_f32le tau_deadzone;
    unsigned char reserved[8];
} wb4_layer;

typedef struct wb4_op {
    wb4_le16 opcode;
    wb4_le16 variant;
    wb4_le32 tensor_id;
    unsigned char reserved[8];
} wb4_op;

typedef struct wb4_tensor {
    wb4_le32 rows;
    wb4_le32 cols;
    wb4_le64 data_offset;
    wb4_le64 data_bytes;
    wb4_le16 dtype;
    unsigned char reserved[6];
} wb4_tensor;

typedef struct wb4_patch_meta {
    wb4_le64 expected_step;
} wb4_patch_meta;

typedef struct wb4_edit {
    wb4_le32 op_index;
    wb4_le32 tensor_id;
} wb4_edit;

typedef struct wb4_backend {
    wb4_le32 impl_id;
    wb4_le16 sm;
    wb4_le16 adapter_abi;
    wb4_le32 features;
    wb4_le32 primitive_mask;
    wb4_le32 diagnostics;
    wb4_le32 min_width;
    wb4_le32 max_width;
    wb4_le32 static_smem;
    wb4_le32 dynamic_smem;
    wb4_le16 block_threads;
    unsigned char reserved0[2];
    wb4_le32 priority;
    unsigned char reserved1[4];
} wb4_backend;

/* Optional diagnostic export record, not a file section. */
typedef struct wb4_diag_record {
    wb4_le32 hook_id;
    wb4_le32 valid_mask;
    wb4_le64 committed_step;
    unsigned char raw_gate;
    unsigned char effective_gate;
    unsigned char rank;
    unsigned char latch_samples;
    unsigned char reserved[4];
    wb4_f64le score_pos;
    wb4_f64le score_neg;
    wb4_f64le orth_error_max;
    wb4_f64le norm2_delta;
    wb4_f64le coord_before[WB4_RANK];
    wb4_f64le coord_after[WB4_RANK];
} wb4_diag_record;

WB4_STATIC_ASSERT(sizeof(wb4_header) == 128u, header_size);
WB4_STATIC_ASSERT(sizeof(wb4_dirent) == 32u, dirent_size);
WB4_STATIC_ASSERT(sizeof(wb4_layer) == 64u, layer_size);
WB4_STATIC_ASSERT(sizeof(wb4_op) == 16u, op_size);
WB4_STATIC_ASSERT(sizeof(wb4_tensor) == 32u, tensor_size);
WB4_STATIC_ASSERT(sizeof(wb4_patch_meta) == 8u, patch_meta_size);
WB4_STATIC_ASSERT(sizeof(wb4_edit) == 8u, edit_size);
WB4_STATIC_ASSERT(sizeof(wb4_backend) == 48u, backend_size);
WB4_STATIC_ASSERT(sizeof(wb4_diag_record) == 312u, diag_size);

WB4_STATIC_ASSERT(offsetof(wb4_header, crc32) == 44u, crc_offset);
WB4_STATIC_ASSERT(offsetof(wb4_header, sha256) == 48u, sha_offset);
WB4_STATIC_ASSERT(offsetof(wb4_header, bind_sha256) == 80u, bind_offset);
WB4_STATIC_ASSERT(offsetof(wb4_layer, mu_pos) == 44u, mu_offset);
WB4_STATIC_ASSERT(offsetof(wb4_backend, priority) == 40u, priority_offset);
WB4_STATIC_ASSERT(offsetof(wb4_diag_record, coord_before) == 56u,
                  diag_coord_offset);

static inline uint16_t wb4_get16(const unsigned char *p)
{
    uint32_t x = (uint32_t)p[0] | ((uint32_t)p[1] << 8);
    return (uint16_t)x;
}

static inline uint32_t wb4_get32(const unsigned char *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t wb4_get64(const unsigned char *p)
{
    return (uint64_t)wb4_get32(p) | ((uint64_t)wb4_get32(p + 4) << 32);
}

static inline void wb4_put16(unsigned char *p, uint16_t x)
{
    p[0] = (unsigned char)x;
    p[1] = (unsigned char)(x >> 8);
}

static inline void wb4_put32(unsigned char *p, uint32_t x)
{
    p[0] = (unsigned char)x;
    p[1] = (unsigned char)(x >> 8);
    p[2] = (unsigned char)(x >> 16);
    p[3] = (unsigned char)(x >> 24);
}

static inline void wb4_put64(unsigned char *p, uint64_t x)
{
    wb4_put32(p, (uint32_t)x);
    wb4_put32(p + 4, (uint32_t)(x >> 32));
}

/* Unfinalized reflected CRC state, initialized with UINT32_MAX. */
static inline uint32_t wb4_crc32_update(uint32_t c,
                                       const unsigned char *p, size_t n)
{
    size_t i;
    unsigned j;

    for (i = 0; i < n; ++i) {
        c ^= (uint32_t)p[i];
        for (j = 0; j < 8u; ++j) {
            uint32_t poly = (c & UINT32_C(1)) ?
                            UINT32_C(0xedb88320) : UINT32_C(0);
            c = (c >> 1) ^ poly;
        }
    }
    return c;
}

static inline uint32_t wb4_crc32(const unsigned char *p, size_t n)
{
    return wb4_crc32_update(UINT32_MAX, p, n) ^ UINT32_MAX;
}

typedef struct wb4_span {
    const unsigned char *data;
    size_t bytes;
} wb4_span;

/* Hash the concatenated spans. Return exactly 1 on success. */
typedef int (*wb4_sha256_fn)(void *ctx, const wb4_span *spans,
                            size_t span_count,
                            unsigned char out[WB4_SHA_BYTES]);

/* Caller supplies at least eight readable octets. */
static inline enum wb4_kind wb4_kind_from_magic(const unsigned char *p)
{
    if (memcmp(p, WB4_MAGIC_WP, 8u) == 0) return WB4_KIND_WP;
    if (memcmp(p, WB4_MAGIC_RP, 8u) == 0) return WB4_KIND_RP;
    if (memcmp(p, WB4_MAGIC_BK, 8u) == 0) return WB4_KIND_BK;
    return WB4_KIND_NONE;
}

static inline uint32_t wb4_section_stride(uint32_t kind)
{
    switch (kind) {
    case WB4_S_LAYER:      return (uint32_t)sizeof(wb4_layer);
    case WB4_S_OP:         return (uint32_t)sizeof(wb4_op);
    case WB4_S_TENSOR:     return (uint32_t)sizeof(wb4_tensor);
    case WB4_S_DATA:       return UINT32_C(1);
    case WB4_S_PATCH_META: return (uint32_t)sizeof(wb4_patch_meta);
    case WB4_S_EDIT:       return (uint32_t)sizeof(wb4_edit);
    case WB4_S_BACKEND:    return (uint32_t)sizeof(wb4_backend);
    default:              return UINT32_C(0);
    }
}

static inline int wb4_section_set_ok(enum wb4_kind kind, uint32_t seen)
{
    const uint32_t wp = (UINT32_C(1) << WB4_S_LAYER) |
                        (UINT32_C(1) << WB4_S_OP);
    const uint32_t td = (UINT32_C(1) << WB4_S_TENSOR) |
                        (UINT32_C(1) << WB4_S_DATA);
    const uint32_t rp = td | (UINT32_C(1) << WB4_S_PATCH_META) |
                            (UINT32_C(1) << WB4_S_EDIT);
    const uint32_t bk = UINT32_C(1) << WB4_S_BACKEND;

    if (kind == WB4_KIND_WP) return seen == wp || seen == (wp | td);
    if (kind == WB4_KIND_RP) return seen == rp;
    if (kind == WB4_KIND_BK) return seen == bk;
    return 0;
}

/* Checks framing and integrity only, not record semantics or bindings.
 * The caller owns an immutable readable buffer of n octets.
 */
static inline enum wb4_status
wb4_verify_envelope(const void *data, size_t n, wb4_sha256_fn sha, void *ctx)
{
    static const unsigned char zero_digest_fields[36] = { 0 };
    const unsigned char *p = (const unsigned char *)data;
    const uint64_t nn = (uint64_t)n;
    unsigned char digest[WB4_SHA_BYTES];
    wb4_span spans[3];
    enum wb4_kind kind;
    uint64_t cursor;
    uint32_t dir_count, features, seen = 0, previous = 0;
    uint32_t crc = UINT32_MAX;
    uint32_t i;

    if (p == NULL || sha == NULL) return WB4_ERR_ARGUMENT;
    if (n < WB4_HEADER_BYTES || nn > UINT64_MAX / UINT64_C(8) ||
        ((size_t)nn == n) == 0) return WB4_ERR_FORMAT;

    kind = wb4_kind_from_magic(p);
    if (kind == WB4_KIND_NONE ||
        (wb4_get16(p + 8) == WB4_VERSION_MAJOR) == 0 ||
        (wb4_get16(p + 10) == WB4_VERSION_MINOR) == 0 ||
        (wb4_get32(p + 12) == WB4_HEADER_BYTES) == 0 ||
        (wb4_get64(p + 16) == nn) == 0 ||
        (wb4_get64(p + 24) == WB4_HEADER_BYTES) == 0 ||
        (wb4_get32(p + 36) == WB4_DIRECTORY_BYTES) == 0) {
        return WB4_ERR_FORMAT;
    }

    dir_count = wb4_get32(p + 32);
    features = wb4_get32(p + 40);
    if (dir_count == 0 || dir_count > WB4_MAX_SECTIONS ||
        ((features & WB4_F_ALL) == features) == 0) return WB4_ERR_FORMAT;

    for (i = 112u; i < WB4_HEADER_BYTES; ++i) {
        if (p[i] > 0) return WB4_ERR_FORMAT;
    }

    cursor = WB4_HEADER_BYTES + (uint64_t)dir_count * WB4_DIRECTORY_BYTES;
    if (cursor > nn) return WB4_ERR_FORMAT;

    for (i = 0; i < dir_count; ++i) {
        const unsigned char *e = p + WB4_HEADER_BYTES +
                                 (size_t)i * WB4_DIRECTORY_BYTES;
        const uint32_t sk = wb4_get32(e);
        const uint32_t stride = wb4_get32(e + 4);
        const uint64_t off = wb4_get64(e + 8);
        const uint64_t bytes = wb4_get64(e + 16);
        const uint64_t count = wb4_get64(e + 24);
        const uint64_t aligned = ((cursor + 7u) / 8u) * 8u;

        if (sk <= previous || stride == 0 ||
            (stride == wb4_section_stride(sk)) == 0 ||
            count == 0 || count > UINT64_MAX / stride ||
            (bytes == count * stride) == 0 ||
            aligned > nn || (off == aligned) == 0 ||
            bytes > nn - aligned) return WB4_ERR_FORMAT;

        while (cursor < aligned) {
            if (p[(size_t)cursor] > 0) return WB4_ERR_FORMAT;
            ++cursor;
        }

        seen |= UINT32_C(1) << sk;
        previous = sk;
        cursor = aligned + bytes;
    }

    if ((cursor == nn) == 0 || wb4_section_set_ok(kind, seen) == 0) {
        return WB4_ERR_FORMAT;
    }

    spans[0].data = p;
    spans[0].bytes = 44u;
    spans[1].data = zero_digest_fields;
    spans[1].bytes = sizeof(zero_digest_fields);
    spans[2].data = p + 80u;
    spans[2].bytes = n - 80u;

    for (i = 0; i < 3u; ++i) {
        crc = wb4_crc32_update(crc, spans[i].data, spans[i].bytes);
    }
    crc ^= UINT32_MAX;
    if ((crc == wb4_get32(p + 44)) == 0) return WB4_ERR_CRC;
    if ((sha(ctx, spans, 3u, digest) == 1) == 0) return WB4_ERR_SHA_HOOK;
    if (memcmp(digest, p + 48, WB4_SHA_BYTES) == 0) return WB4_OK;
    return WB4_ERR_SHA;
}

static inline int wb4_sm_supported(uint16_t sm)
{
    return sm == WB4_SM_TURING || sm == WB4_SM_AMPERE ||
           sm == WB4_SM_ADA || sm == WB4_SM_BLACKWELL;
}

/* Limits are queried usable bytes, not marketing capacity. */
static inline int
wb4_smem_fits(uint16_t sm, uint32_t static_bytes, uint32_t dynamic_bytes,
              uint32_t block_limit, uint32_t sm_limit,
              uint32_t function_dynamic_limit)
{
    const uint64_t total = (uint64_t)static_bytes + dynamic_bytes;

    if (wb4_sm_supported(sm) == 0 || block_limit == 0 || sm_limit == 0) {
        return 0;
    }
    if (sm == WB4_SM_TURING && total > WB4_SM75_SMEM_MAX) return 0;
    return total <= block_limit && total <= sm_limit &&
           dynamic_bytes <= function_dynamic_limit;
}

#undef WB4_STATIC_ASSERT
#endif

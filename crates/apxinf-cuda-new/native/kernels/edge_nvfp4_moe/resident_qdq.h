#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define QWEN4_QDQ_INLINE __host__ __device__ __forceinline__
#else
#define QWEN4_QDQ_INLINE inline
#endif

namespace qwen4::resident_qdq {

QWEN4_QDQ_INLINE size_t gate_up_row(size_t canonical_row, size_t intermediate) {
    const size_t part = canonical_row / intermediate;
    const size_t part_row = canonical_row % intermediate;
    return (part_row / 64) * 128 + (1 - part) * 64 + part_row % 64;
}

QWEN4_QDQ_INLINE size_t scale_index(size_t row, size_t group, size_t scale_cols) {
    const size_t k_tiles = (scale_cols + 3) / 4;
    return (((row / 128 * k_tiles + group / 4) * 32 + row % 32) * 4 + row / 32 % 4) * 4 + group % 4;
}

QWEN4_QDQ_INLINE float code_value(uint8_t pair, size_t column) {
    constexpr float magnitudes[] = {0.0f,0.5f,1.0f,1.5f,2.0f,3.0f,4.0f,6.0f};
    const uint8_t code = pair >> (4 * (column % 2));
    const float magnitude = magnitudes[code & 7];
    return code & 8 ? -magnitude : magnitude;
}

QWEN4_QDQ_INLINE float positive_e4m3(uint8_t scale) {
    const unsigned exponent = scale >> 3;
    const unsigned mantissa = scale & 7;
    return exponent == 0 ? static_cast<float>(mantissa) / 512.0f
                         : ldexpf(1.0f + static_cast<float>(mantissa) / 8.0f,
                                  static_cast<int>(exponent)-7);
}

QWEN4_QDQ_INLINE float rounded_product(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a,b);
#else
    return a*b;
#endif
}

// Expert weights are stored in the decode-repacked nibble order (a pure byte
// permutation of the canonical layout; see nvfp4_weights.rs). FC1 (k=2048):
// each 16-byte chunk at `(t/8)*128 + u*16` holds 8 chunks of 32 columns, chunk
// `c` packing nibbles for columns `32*(8*(t/8)+c)+u+{0,8,16,24}`. FC2 (k=512):
// byte `u*16 + t` packs nibbles for columns `32*t+u` and `32*t+u+16`.
QWEN4_QDQ_INLINE float weight(const uint8_t* packed, const uint8_t* scales, float global,
                             size_t canonical_row, size_t column, size_t k, size_t intermediate) {
    const size_t row = intermediate ? gate_up_row(canonical_row,intermediate) : canonical_row;
    const size_t t = column / 32;
    const size_t rem = column % 32;
    size_t offset, nibble;
    if (k == 2048) {
        const size_t u = rem % 8, quad = rem / 8;
        offset = row * (k / 2) + (t / 8) * 128 + u * 16 + 2 * (t % 8) + quad / 2;
        nibble = quad % 2;
    } else {
        const size_t u = rem % 16, hi = rem / 16;
        offset = row * (k / 2) + u * 16 + t;
        nibble = hi;
    }
    const uint8_t code = (packed[offset] >> (4 * nibble)) & 15;
    constexpr float magnitudes[] = {0.0f,0.5f,1.0f,1.5f,2.0f,3.0f,4.0f,6.0f};
    const float magnitude = magnitudes[code & 7];
    const float level = code & 8 ? -magnitude : magnitude;
    const float block = positive_e4m3(scales[scale_index(row,column/16,k/16)]);
    return rounded_product(rounded_product(level,block),global);
}

QWEN4_QDQ_INLINE float activation(const uint8_t* packed, const uint8_t* linear_scales, float global,
                                 size_t route_row, size_t column, size_t k) {
    const float level = code_value(packed[route_row*(k/2)+column/2],column);
    const float block = positive_e4m3(linear_scales[route_row*(k/16)+column/16]);
    return rounded_product(level,rounded_product(block,global));
}

}  // namespace qwen4::resident_qdq

#undef QWEN4_QDQ_INLINE

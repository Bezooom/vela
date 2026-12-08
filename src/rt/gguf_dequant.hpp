// GGUF K-quant (Q4_K / Q6_K), host-скалярный деквант.
//
// Формулы дословно из ggml-quants.c (dequantize_row_q4_K,
// dequantize_row_q6_K, get_scale_min_k4); FP16->FP32 целочисленно
// из битов — те же биты на host и CUDA, детерминизм без libm.
//
// Раскладки:
//   Q4_K: d(2) dmin(2) scales[12] qs[128]  -> 256 весов, блок 144 байта
//   Q6_K: ql[128] qh[64] scales[16] d(2)  -> 256 весов, блок 210 байт
//   смещения: ql 0, qh 128, scales 192, d 208 (ggml block_q6_K)
#pragma once

#include <cstdint>

#include <rt/gguf.hpp>

namespace vela::rt {

inline float bits_to_f32(uint32_t bits) {
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;

    if (e == 0) {
        if (m == 0) {
            return bits_to_f32(s << 31);
        }
        // субнормала: m * 2^-24; умножение на степень двойки точно в fp32
        const float v = (float) m * 0x1p-24f;
        return s ? -v : v;
    }
    if (e == 31) {
        // inf / nan: биты сохраняем как есть
        return bits_to_f32((s << 31) | (255u << 23) | (m << 13));
    }
    return bits_to_f32((s << 31) | ((e - 15 + 127) << 23) | (m << 13));
}

inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// 256 весов из блока Q4_K (144 байта)
inline void dequant_q4_k(const uint8_t * blk, float * y) {
    const float d = fp16_to_fp32((uint16_t) blk[0] | ((uint16_t) blk[1] << 8));
    const float dmin = fp16_to_fp32((uint16_t) blk[2] | ((uint16_t) blk[3] << 8));
    const uint8_t * scales = blk + 4;
    const uint8_t * q = blk + 16;

    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < 256; j += 64) {
        get_scale_min_k4(is + 0, scales, &sc, &m);
        const float d1 = d * sc;
        const float m1 = dmin * m;
        get_scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * sc;
        const float m2 = dmin * m;
        for (int l = 0; l < 32; ++l) y[l] = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) y[32 + l] = d2 * (q[l] >> 4) - m2;
        q += 32;
        y += 64;
        is += 2;
    }
}

// 256 весов из блока Q6_K (210 байт)
inline void dequant_q6_k(const uint8_t * blk, float * y) {
    // d в Q6_K лежит в хвосте блока (ggml block_q6_K), не в начале
    const float d = fp16_to_fp32(
        (uint16_t) blk[208] | ((uint16_t) blk[209] << 8));
    const uint8_t * ql = blk + 0;
    const uint8_t * qh = blk + 128;
    const int8_t * sc = (const int8_t *) (blk + 192);

    for (int n = 0; n < 256; n += 128) {
        const uint8_t * cql = ql + n / 2;
        const uint8_t * cqh = qh + n / 4;
        const int8_t * csc = sc + n / 16;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int8_t) ((cql[l] & 0xF) | (((cqh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int8_t) ((cql[l + 32] & 0xF) | (((cqh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int8_t) ((cql[l] >> 4) | (((cqh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int8_t) ((cql[l + 32] >> 4) | (((cqh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * csc[is + 0] * q1;
            y[32 + l] = d * csc[is + 2] * q2;
            y[64 + l] = d * csc[is + 4] * q3;
            y[96 + l] = d * csc[is + 6] * q4;
        }
        y += 128;
    }
}

// --- поблочный матвектор по квантованным весам (host, stream-без копий) ---

// Типы ggml, которые умеет читать хост-путь: F32, F16, Q4_K, Q6_K.
inline bool type_supported(uint32_t type) {
    return type == 0 || type == 1 || type == 12 || type == 14;
}

// Декод одного 256-элементного блока по типу ggml.
inline void dequant_block(uint32_t type, const uint8_t * data, float * out) {
    if (type == 12) {
        dequant_q4_k(data, out);
    } else if (type == 14) {
        dequant_q6_k(data, out);
    } else if (type == 0) {
        const float * src = reinterpret_cast<const float *>(data);
        for (uint32_t i = 0; i < 256; ++i) out[i] = src[i];
    } else {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(data);
        for (uint32_t i = 0; i < 256; ++i) out[i] = f16_to_f32(src[i]);
    }
}

// Один сегмент ряда (256 элементов) в out: блоки лежат row-major подряд,
// cols должен кратен 256.
inline void dequant_row_segment(uint32_t type, const uint8_t * data, uint32_t cols,
                                uint32_t row, uint32_t col_off, float * out) {
    const uint32_t bprr = cols / 256;
    const uint64_t block = static_cast<uint64_t>(row) * bprr + col_off / 256;
    const uint32_t bytes = type == 12 ? 144 : (type == 14 ? 210 : 1024);
    dequant_block(type, data + block * bytes, out);
}

// Столбец матрицы [rows, cols] в out[rows]: token-ось — cols.
inline void dequant_column(uint32_t type, const uint8_t * data, uint32_t rows,
                           uint32_t cols, uint32_t col_idx, float * out) {
    const uint32_t bprr = cols / 256;
    const uint32_t bytes = type == 12 ? 144 : (type == 14 ? 210 : 1024);
    const uint32_t seg = col_idx / 256;
    const uint32_t pick = col_idx % 256;
    float buf[256];
    for (uint32_t j = 0; j < rows; ++j) {
        dequant_block(type, data + (static_cast<uint64_t>(j) * bprr + seg) * bytes, buf);
        out[j] = buf[pick];
    }
}

// dot(W[row, :], x) без промежуточной копии ряда.
inline void matvec_row(uint32_t type, const uint8_t * data, uint32_t cols,
                       uint32_t row, const float * x, float * out) {
    float scratch[256];
    double acc = 0.0;
    for (uint32_t off = 0; off < cols; off += 256) {
        dequant_row_segment(type, data, cols, row, off, scratch);
        for (uint32_t i = 0; i < 256; ++i) acc += (double) scratch[i] * x[off + i];
    }
    *out = (float) acc;
}

}  // namespace vela::rt
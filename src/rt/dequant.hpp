// Форматы весов Inkling-2-NVFP4/MXFP8. Всё выведено из самой шапки safetensors
// (koh: 2026-11-30, файл nokeepai/Inkling-2-Mini-Unbound, layer 0 / layer 20).
//
// Раскладка одного эксперта, строка-майор:
//   NVFP4 (слои 0..19):  codes  U8 [rows][cols/2]  — байт j это значения 2j (младший ниббл) и 2j+1
//                        scales F8_E4M3 [rows][cols/16]
//                        amax   F32 [1] на эксперта, outer_scale_denominator F32 [1] = 2688
//                        value = e2m1(nibble) * e4m3(scale) * (amax / denom)
//   MXFP8 (слои 20..23): values F8_E4M3 [rows][cols]
//                        scales U8 E8M0 [rows][cols/32]
//                        value = e4m3(byte) * 2^(scale - 127)
//
// int: outer-скейл проверен на реальном файле — amax[0]=0.1211, denom=2688, max|dequant| совпал.
#pragma once

#include <cmath>
#include <cstdint>

namespace vela::rt {

// E2M1: 1 знак, 2 экспоненты (bias 1), 1 мантисса. Значения 0, 0.5, 1, 1.5, 2, 3, 4, 6.
inline float e2m1_decode(uint8_t code) {
    const float sign = (code & 0x8) ? -1.0f : 1.0f;
    const uint8_t e = (code >> 1) & 0x3;
    const uint8_t m = code & 0x1;
    if (e == 0) return sign * (m ? 0.5f : 0.0f);
    const float base = static_cast<float>(1u << (e - 1));  // 1, 2, 4
    return sign * base * (1.0f + 0.5f * static_cast<float>(m));
}

// E4M3FN: 1 знак, 4 экспоненты (bias 7), 3 мантиссы, S.1111.111 = NaN, бесконечностей нет.
inline float e4m3_decode(uint8_t v) {
    const uint32_t s = v >> 7;
    const uint32_t e = (v >> 3) & 0xF;
    const uint32_t m = v & 0x7;
    float mag;
    if (e == 0xF && m == 0x7) {
        mag = std::nanf("");
    } else if (e == 0) {
        mag = static_cast<float>(m) * 0.001953125f;  // 2^-9: subnormal шаг 2^-6 / 8
    } else {
        mag = std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
    }
    return s ? -mag : mag;
}

// E8M0: только экспонента, bias 127. 255 = NaN.
inline float e8m0_decode(uint8_t v) {
    if (v == 0xFF) return std::nanf("");
    return std::ldexp(1.0f, static_cast<int>(v) - 127);
}

inline float bf16_to_float(uint16_t v) {
    const uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f;
    static_assert(sizeof(f) == sizeof(bits), "float must be 32-bit");
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint8_t e2m1_low(uint8_t byte) { return byte & 0xF; }
inline uint8_t e2m1_high(uint8_t byte) { return byte >> 4; }

// Одна строка NVFP4. codes — начало строки (cols/2 байт), scales — начало строки скейлов (cols/16).
inline void dequant_nvfp4_row(const uint8_t* codes, const uint8_t* scales, uint32_t cols, float outer,
                              float* out) {
    const uint32_t blocks = cols / 16;
    for (uint32_t b = 0; b < blocks; ++b) {
        const float s = e4m3_decode(scales[b]) * outer;
        const uint8_t* c = codes + static_cast<size_t>(b) * 8;
        float* o = out + static_cast<size_t>(b) * 16;
        for (uint32_t k = 0; k < 8; ++k) {
            o[2 * k] = e2m1_decode(e2m1_low(c[k])) * s;
            o[2 * k + 1] = e2m1_decode(e2m1_high(c[k])) * s;
        }
    }
}

// Одна строка MXFP8. values — начало строки (cols байт), scales — cols/32 байт E8M0.
inline void dequant_mxfp8_row(const uint8_t* values, const uint8_t* scales, uint32_t cols, float* out) {
    const uint32_t blocks = cols / 32;
    for (uint32_t b = 0; b < blocks; ++b) {
        const float s = e8m0_decode(scales[b]);
        const uint8_t* v = values + static_cast<size_t>(b) * 32;
        float* o = out + static_cast<size_t>(b) * 32;
        for (uint32_t k = 0; k < 32; ++k) o[k] = e4m3_decode(v[k]) * s;
    }
}

// Деквант одного эксперта целиком: rows строк по cols значений. out — rows*cols float.
inline void dequant_nvfp4_expert(const uint8_t* codes, const uint8_t* scales, uint32_t rows,
                                 uint32_t cols, float outer, float* out) {
    const size_t code_row = cols / 2;
    const size_t scale_row = cols / 16;
    for (uint32_t r = 0; r < rows; ++r) {
        dequant_nvfp4_row(codes + r * code_row, scales + r * scale_row, cols, outer,
                          out + static_cast<size_t>(r) * cols);
    }
}

inline void dequant_mxfp8_expert(const uint8_t* values, const uint8_t* scales, uint32_t rows,
                                 uint32_t cols, float* out) {
    const size_t scale_row = cols / 32;
    for (uint32_t r = 0; r < rows; ++r) {
        dequant_mxfp8_row(values + static_cast<size_t>(r) * cols, scales + r * scale_row, cols,
                          out + static_cast<size_t>(r) * cols);
    }
}

inline float row_amax(const float* v, size_t n) {
    float a = 0.0f;
    for (size_t k = 0; k < n; ++k) {
        const float x = std::fabs(v[k]);
        if (x > a) a = x;
    }
    return a;
}

}  // namespace vela::rt

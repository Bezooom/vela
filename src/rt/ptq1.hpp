// PTQ1_0 (ggml type 143): тернарный вес, группа 128, блок 28 байт.
// Раскладка по спецификации PrismML/llama.cpp (PR #29077, block_ptq1_0):
//   qs[24] — 5 тритов на байт, стадии 16 и 8 байт (стадия 32 для 128 не срабатывает)
//   qh[2]  — 4 трита на байт, старший трит в младшем разряде слова
//   d      — f16, скейл группы = amax блока
// Трит: xi = ((uint16_t)(qs[j+m] * 3^n) * 3) >> 8, значение (xi - 1) * d.
#pragma once

#include <rt/gguf.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace vela::rt {

inline constexpr uint32_t kPtq1Group = 128;
inline constexpr uint32_t kPtq1BlockBytes = 28;

inline void ptq1_dequant_block(const uint8_t* blk, float* out) {
    static constexpr uint8_t kPow3[6] = {1, 3, 9, 27, 81, 243};
    static constexpr size_t kStages[3] = {32, 16, 8};
    const uint8_t* qs = blk;
    const uint8_t* qh = blk + 24;
    const float d = f16_to_f32(static_cast<uint16_t>(blk[26] | (blk[27] << 8)));

    size_t j = 0;
    size_t o = 0;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = kStages[s];
        for (; j + c <= 24; j += c) {
            for (size_t n = 0; n < 5; ++n) {
                for (size_t m = 0; m < c; ++m) {
                    const uint8_t q = static_cast<uint8_t>(qs[j + m] * kPow3[n]);
                    const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                    out[o++] = static_cast<float>(xi - 1) * d;
                }
            }
        }
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < 2; ++h) {
            const uint8_t q = static_cast<uint8_t>(qh[h] * kPow3[n]);
            const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
            out[o++] = static_cast<float>(xi - 1) * d;
        }
    }
}

// Деквант n блоков подряд: out — n * 128 float.
inline void ptq1_dequant(const uint8_t* bytes, uint64_t nblocks, float* out) {
    for (uint64_t b = 0; b < nblocks; ++b) {
        ptq1_dequant_block(bytes + b * kPtq1BlockBytes, out + b * kPtq1Group);
    }
}

// Обратная упаковка (нужна тестам и упаковщику): из 128 значений {-1,0,1}*d.
// Формула кодирования из эталона: слово в базе 3, старший трит первым,
// байт = ceil(word * 256 / 243).
inline void ptq1_quantize_block(const float* w, float d, uint8_t* blk) {
    std::memset(blk, 0, kPtq1BlockBytes);
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    auto to_trit = [&](float v) {
        long q = lroundf(v * id);
        if (q < -1) q = -1;
        if (q > 1) q = 1;
        return static_cast<unsigned>(q + 1);  // 0,1,2
    };
    size_t j = 0, o = 0;
    static constexpr size_t kStages[3] = {32, 16, 8};
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = kStages[s];
        for (; j + c <= 24; j += c) {
            for (size_t m = 0; m < c; ++m) {
                unsigned word = 0;
                for (size_t n = 0; n < 5; ++n) word = word * 3 + to_trit(w[o + n * c + m]);
                blk[j + m] = static_cast<uint8_t>((word * 256u + 242u) / 243u);
            }
            o += 5 * c;
        }
    }
    for (size_t h = 0; h < 2; ++h) {
        unsigned word = 0;
        for (size_t n = 0; n < 4; ++n) word = word * 3 + to_trit(w[o + n * 2 + h]);
        word *= 3;
        blk[24 + h] = static_cast<uint8_t>((word * 256u + 242u) / 243u);
    }
    const uint16_t h = [&]() {
        // fp16 от d: округление к ближайшему, без нормализации subnormal-крайностей
        const uint32_t bits = [&] {
            uint32_t b;
            std::memcpy(&b, &d, sizeof(b));
            return b;
        }();
        const uint32_t sign = (bits >> 16) & 0x8000;
        const int32_t e = static_cast<int32_t>((bits >> 23) & 0xFF);
        uint32_t man = bits & 0x7FFFFF;
        if (e == 0) return static_cast<uint16_t>(sign);
        int32_t he = e - 127 + 15;
        if (he <= 0) return static_cast<uint16_t>(sign);
        if (he >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(he) << 10) | (man >> 13));
    }();
    blk[26] = static_cast<uint8_t>(h & 0xFF);
    blk[27] = static_cast<uint8_t>(h >> 8);
}

}  // namespace vela::rt

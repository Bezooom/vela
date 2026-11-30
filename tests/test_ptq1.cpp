// PTQ1_0: кодовые крайности, ручной блок, round-trip упаковки, f16.
#include <rt/ptq1.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace vela::rt;

static int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

int main() {
    // f16
    {
        CHECK(f16_to_f32(0x3C00) == 1.0f);
        CHECK(f16_to_f32(0xC000) == -2.0f);
        CHECK(f16_to_f32(0x0000) == 0.0f);
        CHECK(f16_to_f32(0x7C00) == INFINITY);
        CHECK(std::fabs(f16_to_f32(0x7BFF) - 65504.0f) == 0.0f);
        CHECK(f16_to_f32(0x0001) == 5.960464477539063e-08f);
    }
    // Все триты 0: слово из единиц 121 -> байт 128, qh 40*3 -> 127.
    {
        uint8_t blk[kPtq1BlockBytes];
        std::memset(blk, 128, 24);
        blk[24] = blk[25] = 127;
        blk[26] = 0x00;
        blk[27] = 0x3C;  // d = 1.0
        float out[kPtq1Group];
        ptq1_dequant_block(blk, out);
        for (uint32_t k = 0; k < kPtq1Group; ++k) {
            if (out[k] != 0.0f) {
                std::printf("FAIL zeros at %u: %g\n", k, out[k]);
                ++failures;
                break;
            }
        }
    }
    // Все +1: кодовые слова байтов = ceil(242*256/243)=255 и ceil(240*256/243)=253.
    {
        uint8_t blk[kPtq1BlockBytes];
        std::memset(blk, 255, 24);
        blk[24] = blk[25] = 253;
        blk[26] = 0x00;
        blk[27] = 0x3C;
        float out[kPtq1Group];
        ptq1_dequant_block(blk, out);
        for (uint32_t k = 0; k < kPtq1Group; ++k) {
            if (out[k] != 1.0f) {
                std::printf("FAIL all-ones at %u: %g\n", k, out[k]);
                ++failures;
                break;
            }
        }
    }
    // Все -1.
    {
        uint8_t blk[kPtq1BlockBytes];
        std::memset(blk, 0, sizeof(blk));
        blk[26] = 0x00;
        blk[27] = 0x3C;
        float out[kPtq1Group];
        ptq1_dequant_block(blk, out);
        for (uint32_t k = 0; k < kPtq1Group; ++k) CHECK(out[k] == -1.0f);
    }
    // Round-trip: позиционно-зависимый узор ловит перестановку индексов.
    {
        const float d = 0.03125f;
        std::vector<float> w(kPtq1Group);
        for (uint32_t k = 0; k < kPtq1Group; ++k) {
            const int trit = static_cast<int>((k * 7 + 3) % 3) - 1;
            w[k] = static_cast<float>(trit) * d;
        }
        uint8_t blk[kPtq1BlockBytes];
        ptq1_quantize_block(w.data(), d, blk);
        std::vector<float> back(kPtq1Group);
        ptq1_dequant_block(blk, back.data());
        for (uint32_t k = 0; k < kPtq1Group; ++k) {
            if (back[k] != w[k]) {
                std::printf("FAIL roundtrip at %u: %g != %g\n", k, back[k], w[k]);
                ++failures;
                break;
            }
        }
        // и ещё два случайных узора
        for (int seed = 1; seed <= 2; ++seed) {
            for (uint32_t k = 0; k < kPtq1Group; ++k) {
                const int trit = static_cast<int>((k * (seed * 11 + 5) + seed) % 3) - 1;
                w[k] = static_cast<float>(trit) * d;
            }
            ptq1_quantize_block(w.data(), d, blk);
            ptq1_dequant_block(blk, back.data());
            for (uint32_t k = 0; k < kPtq1Group; ++k) CHECK(back[k] == w[k]);
        }
    }
    // Скейл: значение масштабируется d из блока.
    {
        uint8_t blk[kPtq1BlockBytes];
        std::memset(blk, 255, 24);
        blk[24] = blk[25] = 253;
        std::memcpy(blk + 26, "\x00\x30", 2);  // 0x3000 = 0.125
        float out[kPtq1Group];
        ptq1_dequant_block(blk, out);
        CHECK(out[0] == 0.125f);
        CHECK(out[kPtq1Group - 1] == 0.125f);
    }

    // Оракул цифр: обращаем кодировщик (word -> byte = ceil(word*256/243)) и сверяем
    // с формулой декода. Проверяются и значения, и порядок: цифра n снаружи, байт m внутри.
    {
        int inv[256];
        for (int& v : inv) v = -1;
        for (int w = 0; w <= 242; ++w) {
            const int b = (w * 256 + 242) / 243;
            CHECK(b >= 0 && b < 256);
            if (inv[b] < 0) inv[b] = w;
        }
        int mapped = 0;
        for (int b = 0; b < 256; ++b) {
            if (inv[b] >= 0) ++mapped;
        }
        CHECK(mapped == 243);
        const int pow3[5] = {81, 27, 9, 3, 1};  // цифра n = (word / 3^(4-n)) % 3
        for (int b = 0; b < 256; ++b) {
            const int w = inv[b];
            if (w < 0) continue;
            for (int p = 0; p < 16; ++p) {
                uint8_t blk[kPtq1BlockBytes];
                std::memset(blk, 0, sizeof(blk));
                blk[p] = static_cast<uint8_t>(b);
                blk[26] = 0x00;
                blk[27] = 0x3C;  // d = 1.0
                float out[kPtq1Group];
                ptq1_dequant_block(blk, out);
                for (int n = 0; n < 5; ++n) {
                    const int digit = (w / pow3[n]) % 3;
                    const float want = static_cast<float>(digit - 1);
                    const float got = out[n * 16 + p];
                    if (got != want) {
                        std::printf("FAIL trit b=%d p=%d n=%d: got %g want %g\n", b, p, n, got, want);
                        ++failures;
                        break;
                    }
                }
                if (failures) break;
            }
            if (failures) break;
        }
        // qh: те же цифры, порядок «цифра снаружи, байт h внутри», индексы 120..127.
        for (int b = 0; b < 256 && !failures; ++b) {
            const int w = inv[b];
            if (w < 0) continue;
            for (int h = 0; h < 2; ++h) {
                uint8_t blk[kPtq1BlockBytes];
                std::memset(blk, 0, sizeof(blk));
                blk[24 + h] = static_cast<uint8_t>(b);
                blk[26] = 0x00;
                blk[27] = 0x3C;
                float out[kPtq1Group];
                ptq1_dequant_block(blk, out);
                for (int n = 0; n < 4; ++n) {
                    const int digit = (w / pow3[n]) % 3;
                    const float want = static_cast<float>(digit - 1);
                    const float got = out[120 + n * 2 + h];
                    if (got != want) {
                        std::printf("FAIL qh b=%d h=%d n=%d: got %g want %g\n", b, h, n, got, want);
                        ++failures;
                        break;
                    }
                }
            }
        }
    }
    if (failures == 0) std::printf("OK: rt ptq1\n");
    return failures == 0 ? 0 : 1;
}

// Деквант NVFP4/MXFP8: кодовые таблицы, порядок нибблов, блоки, страйды экспертов.
#include <rt/dequant.hpp>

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

#define NEAR(a, b, eps) CHECK(std::fabs((a) - (b)) <= (eps))

int main() {
    // E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 и отрицания.
    {
        const float pos[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        for (int c = 0; c < 8; ++c) {
            NEAR(e2m1_decode(static_cast<uint8_t>(c)), pos[c], 0.0f);
            NEAR(e2m1_decode(static_cast<uint8_t>(c | 8)), -pos[c], 0.0f);
        }
    }
    // E4M3FN: 1.0, 448, subnormal, отрицание, NaN.
    {
        NEAR(e4m3_decode(0x00), 0.0f, 0.0f);
        NEAR(e4m3_decode(0x38), 1.0f, 0.0f);
        NEAR(e4m3_decode(0xB8), -1.0f, 0.0f);
        NEAR(e4m3_decode(0x7E), 448.0f, 0.0f);
        NEAR(e4m3_decode(0x08), 0.015625f, 0.0f);     // 2^-6, первый нормальный
        NEAR(e4m3_decode(0x01), 0.001953125f, 0.0f);  // 2^-9, минимальный subnormal
        CHECK(std::isnan(e4m3_decode(0x7F)));
        NEAR(e4m3_decode(0x3C), 1.5f, 0.0f);
    }
    // E8M0: степени двойки, 255 = NaN.
    {
        NEAR(e8m0_decode(127), 1.0f, 0.0f);
        NEAR(e8m0_decode(130), 8.0f, 0.0f);
        NEAR(e8m0_decode(124), 0.125f, 0.0f);
        CHECK(std::isnan(e8m0_decode(255)));
    }
    // BF16 — старшие 16 бит float.
    {
        NEAR(bf16_to_float(0x3F80), 1.0f, 0.0f);
        NEAR(bf16_to_float(0xC000), -2.0f, 0.0f);
        NEAR(bf16_to_float(0x0000), 0.0f, 0.0f);
    }
    // Одна строка NVFP4: младший ниббл — чётный элемент, старший — нечётный; свой скейл на блок 16.
    {
        const uint32_t cols = 32;
        std::vector<uint8_t> codes(cols / 2, 0x21);  // low=1 (0.5), high=2 (1.0)
        std::vector<uint8_t> scales{0x38, 0x40};     // 1.0, 2.0
        std::vector<float> out(cols);
        const float outer = 0.5f;
        dequant_nvfp4_row(codes.data(), scales.data(), cols, outer, out.data());
        for (uint32_t k = 0; k < 8; ++k) {
            NEAR(out[2 * k], 0.5f * 1.0f * outer, 1e-7f);
            NEAR(out[2 * k + 1], 1.0f * 1.0f * outer, 1e-7f);
        }
        for (uint32_t k = 8; k < 16; ++k) {
            NEAR(out[2 * k], 0.5f * 2.0f * outer, 1e-7f);
            NEAR(out[2 * k + 1], 1.0f * 2.0f * outer, 1e-7f);
        }
    }
    // Строка MXFP8: скейл на блок 32.
    {
        const uint32_t cols = 64;
        std::vector<uint8_t> vals(cols, 0x38);  // 1.0
        std::vector<uint8_t> scales{127, 129};  // 1.0, 4.0
        std::vector<float> out(cols);
        dequant_mxfp8_row(vals.data(), scales.data(), cols, out.data());
        for (uint32_t k = 0; k < 32; ++k) NEAR(out[k], 1.0f, 0.0f);
        for (uint32_t k = 32; k < 64; ++k) NEAR(out[k], 4.0f, 0.0f);
    }
    // Страйды эксперта: вторая строка берёт свой ряд скейлов, а не первый.
    {
        const uint32_t rows = 2, cols = 16;
        std::vector<uint8_t> codes(rows * cols / 2, 0x77);  // 6.0
        std::vector<uint8_t> scales{0x38, 0x40};            // 1.0, 2.0
        std::vector<float> out(rows * cols);
        dequant_nvfp4_expert(codes.data(), scales.data(), rows, cols, 1.0f, out.data());
        for (uint32_t k = 0; k < cols; ++k) NEAR(out[k], 6.0f, 0.0f);
        for (uint32_t k = cols; k < 2 * cols; ++k) NEAR(out[k], 12.0f, 0.0f);
    }
    // amax из файла воспроизводится: код 6 * скейл 448 * outer(amax/2688) == amax при amax 1.0.
    {
        const uint32_t rows = 1, cols = 16;
        std::vector<uint8_t> codes(cols / 2, 0x77);
        std::vector<uint8_t> scales{0x7E};
        std::vector<float> out(cols);
        const float amax = 1.0f, denom = 2688.0f;
        dequant_nvfp4_expert(codes.data(), scales.data(), rows, cols, amax / denom, out.data());
        NEAR(row_amax(out.data(), out.size()), amax, 1e-6f);
    }
    // NaN в скейле не превращается в число.
    {
        const uint32_t cols = 16;
        std::vector<uint8_t> codes(cols / 2, 0x77);
        std::vector<uint8_t> scales{0x7F};
        std::vector<float> out(cols);
        dequant_nvfp4_row(codes.data(), scales.data(), cols, 1.0f, out.data());
        CHECK(std::isnan(out[0]));
    }
    if (failures == 0) std::printf("OK: rt dequant\n");
    return failures == 0 ? 0 : 1;
}

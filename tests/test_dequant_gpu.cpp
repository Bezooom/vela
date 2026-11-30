// Паритет CUDA-ядер декванта с хостом: одинаковые байты -> одинаковые float.
#include <rt/dequant.hpp>
#include <rt/dequant_cuda.hpp>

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
    {
        const uint32_t rows = 37, cols = 128;
        std::vector<uint8_t> codes(rows * cols / 2), scales(rows * cols / 16);
        uint32_t x = 123456789u;
        auto rnd = [&]() {
            x = x * 1664525u + 1013904223u;
            return static_cast<uint8_t>(x >> 24);
        };
        for (auto& c : codes) c = rnd();
        for (auto& s : scales) {
            s = rnd();
            if ((s & 0x7F) == 0x7F) s ^= 0x01;  // без NaN: весь остальной диапазон E4M3
        }
        const float outer = 1.5f;
        std::vector<float> host(rows * cols), dev(rows * cols);
        dequant_nvfp4_expert(codes.data(), scales.data(), rows, cols, outer, host.data());
        CHECK(dequant_nvfp4_cuda(codes.data(), scales.data(), rows, cols, outer, dev.data()));
        for (size_t k = 0; k < host.size(); ++k) {
            if (std::isnan(host[k]) && std::isnan(dev[k])) continue;
            if (std::isinf(host[k]) && std::isinf(dev[k]) && std::signbit(host[k]) == std::signbit(dev[k])) continue;
            if (host[k] != dev[k]) {
                std::printf("FAIL nvfp4[%zu] host=%a dev=%a\n", k, host[k], dev[k]);
                ++failures;
                break;
            }
        }
    }
    {
        const uint32_t rows = 19, cols = 256;
        std::vector<uint8_t> vals(rows * cols), scales(rows * cols / 32);
        uint32_t x = 987654321u;
        auto rnd = [&]() {
            x = x * 1103515245u + 12345u;
            return static_cast<uint8_t>(x >> 16);
        };
        for (auto& c : vals) {
            c = rnd();
            if ((c & 0x7F) == 0x7F) c ^= 0x01;  // без NaN в значениях
        }
        for (auto& s : scales) {
            s = rnd();
            if (s == 0xFF) s = 0xFE;  // весь диапазон E8M0, без NaN
        }
        std::vector<float> host(rows * cols), dev(rows * cols);
        dequant_mxfp8_expert(vals.data(), scales.data(), rows, cols, host.data());
        CHECK(dequant_mxfp8_cuda(vals.data(), scales.data(), rows, cols, dev.data()));
        for (size_t k = 0; k < host.size(); ++k) {
            if (std::isnan(host[k]) && std::isnan(dev[k])) continue;
            if (std::isinf(host[k]) && std::isinf(dev[k]) && std::signbit(host[k]) == std::signbit(dev[k])) continue;
            if (host[k] != dev[k]) {
                std::printf("FAIL mxfp8[%zu] host=%a dev=%a\n", k, host[k], dev[k]);
                ++failures;
                break;
            }
        }
    }
    if (failures == 0) std::printf("OK: rt dequant gpu\n");
    return failures == 0 ? 0 : 1;
}

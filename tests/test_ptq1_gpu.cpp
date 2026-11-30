// Паритет CUDA-ядра PTQ1_0 с хостом на случайных блоках.
#include <rt/ptq1.hpp>
#include <rt/ptq1_cuda.hpp>

#include <cstdio>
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
    const uint32_t blocks = 257;
    std::vector<uint8_t> raw(static_cast<size_t>(blocks) * kPtq1BlockBytes);
    uint32_t x = 20261130u;
    for (auto& b : raw) {
        x = x * 1664525u + 1013904223u;
        b = static_cast<uint8_t>(x >> 24);
    }
    // нормальные скейлы: 0x2C00..0x3C00 (0.0625..1.0)
    for (uint32_t k = 0; k < blocks; ++k) {
        const uint16_t h = static_cast<uint16_t>(0x2C00 + (x >> 20) % 0x1000);
        raw[k * kPtq1BlockBytes + 26] = static_cast<uint8_t>(h & 0xFF);
        raw[k * kPtq1BlockBytes + 27] = static_cast<uint8_t>(h >> 8);
    }
    std::vector<float> host(static_cast<size_t>(blocks) * kPtq1Group);
    ptq1_dequant(raw.data(), blocks, host.data());
    std::vector<float> dev(host.size());
    CHECK(ptq1_dequant_cuda(raw.data(), blocks, dev.data()));
    for (size_t i = 0; i < host.size(); ++i) {
        if (host[i] != dev[i]) {
            std::printf("FAIL at %zu: host %a dev %a\n", i, host[i], dev[i]);
            ++failures;
            break;
        }
    }
    if (failures == 0) std::printf("OK: rt ptq1 gpu\n");
    return failures == 0 ? 0 : 1;
}

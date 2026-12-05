// M3: PTQ1_0 деквант пишет прямо в 4-МиБ страницу на GPU; паритет с хостом
// бит-в-бит, запись по смещению внутри страницы и H2D из pinned-памяти.
#include <rt/ptq1.hpp>
#include <rt/ptq1_cuda.hpp>

#include <cuda_runtime.h>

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
    const uint32_t page_bytes = 4u << 20;
    const uint32_t blocks = page_bytes / (kPtq1Group * sizeof(float));  // 8192
    std::vector<uint8_t> raw(static_cast<size_t>(blocks) * kPtq1BlockBytes);
    uint32_t x = 20261205u;
    for (auto& b : raw) {
        x = x * 1664525u + 1013904223u;
        b = static_cast<uint8_t>(x >> 24);
    }
    // Нормальные скейлы: 0x2C00..0x3C00 (0.0625..1.0), как в тесте ядра.
    for (uint32_t k = 0; k < blocks; ++k) {
        const uint16_t h = static_cast<uint16_t>(0x2C00 + (x >> 20) % 0x1000);
        raw[k * kPtq1BlockBytes + 26] = static_cast<uint8_t>(h & 0xFF);
        raw[k * kPtq1BlockBytes + 27] = static_cast<uint8_t>(h >> 8);
    }
    std::vector<float> host(static_cast<size_t>(blocks) * kPtq1Group);
    ptq1_dequant(raw.data(), blocks, host.data());

    uint8_t* d_in = nullptr;
    float* d_page = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_in), raw.size()) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_page), page_bytes) == cudaSuccess);
    CHECK(cudaMemcpy(d_in, raw.data(), raw.size(), cudaMemcpyHostToDevice) == cudaSuccess);

    // Вся страница: 8192 блока по 512 Б float.
    CHECK(ptq1_dequant_cuda_into(d_in, blocks, d_page));
    std::vector<float> dev(host.size());
    CHECK(cudaMemcpy(dev.data(), d_page, host.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    for (size_t i = 0; i < host.size(); ++i) {
        if (host[i] != dev[i]) {
            std::printf("FAIL page at %zu: host %a dev %a\n", i, host[i], dev[i]);
            ++failures;
            break;
        }
    }

    // Смещение внутри страницы: вторая половина блоков пишется со середины.
    const uint32_t half = blocks / 2;
    CHECK(ptq1_dequant_cuda_into(d_in + static_cast<size_t>(half) * kPtq1BlockBytes,
                                 blocks - half, d_page + static_cast<size_t>(half) * kPtq1Group));
    std::vector<float> tail(static_cast<size_t>(blocks - half) * kPtq1Group);
    CHECK(cudaMemcpy(tail.data(), d_page + static_cast<size_t>(half) * kPtq1Group,
                     tail.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (size_t i = 0; i < tail.size(); ++i) {
        if (tail[i] != host[static_cast<size_t>(half) * kPtq1Group + i]) {
            std::printf("FAIL offset at %zu\n", i);
            ++failures;
            break;
        }
    }

    // H2D из pinned: страница уходит на GPU и возвращается байт-в-байт.
    float* h_pin = nullptr;
    CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_pin), page_bytes) == cudaSuccess);
    std::memcpy(h_pin, host.data(), page_bytes);
    CHECK(cudaMemcpy(d_page, h_pin, page_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    std::vector<float> back(host.size());
    CHECK(cudaMemcpy(back.data(), d_page, page_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::memcmp(back.data(), h_pin, page_bytes) == 0);

    cudaFreeHost(h_pin);
    cudaFree(d_in);
    cudaFree(d_page);
    if (failures == 0) std::printf("OK: rt page dequant\n");
    return failures == 0 ? 0 : 1;
}

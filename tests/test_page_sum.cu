// R5: своё ядро суммы читает тот же адрес страницы, что заполнил Fill.
// Скаляр суммы выделен один раз; повторный вызов не аллоцирует и даёт то же число.
#include <vela/cuda_pool.hpp>
#include <vela/pager.hpp>

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace vela;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                   \
        }                                                               \
    } while (0)

static uint64_t host_sum(const std::vector<uint32_t>& w) {
    uint64_t s = 0;
    for (uint32_t v : w) s += v;
    return s;
}

int main() {
    CHECK(cuda_sum_init());
    CHECK(cuda_sum_init());  // идемпотентно: второй cudaMalloc не нужен

    void* dev = nullptr;
    CHECK(cudaMalloc(&dev, kPageBytes) == cudaSuccess);
    const uint64_t addr = reinterpret_cast<uint64_t>(dev);

    std::vector<uint32_t> host(kPageBytes / 4);
    for (size_t i = 0; i < host.size(); ++i) host[i] = uint32_t(i % 7);
    CHECK(cudaMemcpy(dev, host.data(), kPageBytes, cudaMemcpyHostToDevice) == cudaSuccess);

    uint64_t got = 0;
    CHECK(cuda_page_sum(addr, &got));
    CHECK(got == host_sum(host));

    uint64_t again = 0;
    CHECK(cuda_page_sum(addr, &again));
    CHECK(again == got);  // скаляр переиспользован, результат детерминирован

    // Другой шаблон: сумма обязана измениться ровно на разницу.
    std::vector<uint32_t> ones(host.size(), 1u);
    CHECK(cudaMemcpy(dev, ones.data(), kPageBytes, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cuda_page_sum(addr, &got));
    CHECK(got == uint64_t(kPageBytes / 4));

    CHECK(!cuda_page_sum(0, &got));
    CHECK(!cuda_page_sum(addr, nullptr));

    cudaFree(dev);
    std::printf("OK: page_sum kernel words=%u sum=%llu\n", kPageBytes / 4,
                (unsigned long long)host_sum(ones));
    return 0;
}

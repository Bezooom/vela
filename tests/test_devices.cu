// Срез 1: два контекста CUDA, пулы device-страниц, дельта cudaMemGetInfo.
// Сборка: /usr/bin/nvcc -arch=sm_86 (13.0 не собирает, см. PITFALLS).
#include <vela/pager.hpp>

#include <cstdio>
#include <vector>

using namespace vela;

#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            return 1;                                                    \
        }                                                                \
    } while (0)

static int pool_round(int dev, uint32_t pages, size_t budget_bytes) {
    cudaSetDevice(dev);
    // Прогрев: primary context дозагружает VRAM на первом настоящем cudaMalloc;
    // без него free0 снят завышенным и раунд даёт фиктивный минус.
    {
        void* warm = nullptr;
        CHECK(cudaMalloc(&warm, kPageBytes) == cudaSuccess);
        CHECK(cudaFree(warm) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
    }
    // Контроль фонового дрейфа: два замера подряд без наших аллокаций.
    size_t free0 = 0, free_amb = 0, total = 0;
    CHECK(cudaMemGetInfo(&free0, &total) == cudaSuccess);
    CHECK(cudaMemGetInfo(&free_amb, &total) == cudaSuccess);
    std::printf("dev %d: free0=%zu total=%zu ambient=%lld MiB\n", dev, free_amb, total,
                (long long)(int64_t(free_amb) - int64_t(free0)) >> 20);
    free0 = free_amb;

    const uint32_t fit = uint32_t((free0 > kGpuSlackBytes ? free0 - kGpuSlackBytes : 0) / kPageBytes);
    if (pages > fit) pages = fit;
    if (size_t(pages) * kPageBytes > budget_bytes)
        pages = uint32_t(budget_bytes / kPageBytes);
    std::printf("dev %d: pages=%u\n", dev, pages);
    CHECK(pages > 0);

    std::vector<void*> ptrs(pages, nullptr);
    for (uint32_t i = 0; i < pages; ++i) {
        CHECK(cudaMalloc(&ptrs[i], kPageBytes) == cudaSuccess);
    }
    size_t free1 = 0;
    CHECK(cudaMemGetInfo(&free1, &total) == cudaSuccess);
    const int64_t used = int64_t(free0) - int64_t(free1);
    std::printf("dev %d: after alloc, delta=%lld MiB\n", dev, (long long)used >> 20);
    CHECK(used >= int64_t(pages) * kPageBytes);

    // Каждый буфер проходим записью: страницы реальные.
    for (uint32_t i = 0; i < pages; ++i) {
        CHECK(cudaMemset(ptrs[i], 0xA5, kPageBytes) == cudaSuccess);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    for (uint32_t i = 0; i < pages; ++i) CHECK(cudaFree(ptrs[i]) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    size_t free2 = 0;
    CHECK(cudaMemGetInfo(&free2, &total) == cudaSuccess);
    const int64_t back = int64_t(free2) - int64_t(free0);
    std::printf("dev %d: after free, back=%lld MiB\n", dev, (long long)back >> 20);
    // Приёмка: ровно ноль. Чужой процесс (Strata) двигает free между замерами,
    // поэтому грязный раунд не прощаем допуском, а повторяем весь раунд.
    CHECK(back == 0);
    return 0;
}

int main() {
    int n = 0;
    CHECK(cudaGetDeviceCount(&n) == cudaSuccess);
    CHECK(n >= 2);

    // Раунд повторяется до чистого нуля: шум вносит не наш код, см. ambient.
    int rc = 1;
    for (int attempt = 0; attempt < 3 && rc != 0; ++attempt) {
        if (attempt) std::printf("retry %d\n", attempt + 1);
        rc = 0;
        if (rc == 0) rc = pool_round(0, kMaxPages, size_t(32) * 1024 * 1024 * 1024);
        // GPU1 резидент: заглушка бюджета 8 ГиБ, не цифра из переписки.
        if (rc == 0) rc = pool_round(1, kMaxPages, size_t(8) * 1024 * 1024 * 1024);
    }
    if (rc != 0) return rc;

    std::printf("OK: devices slice 1\n");
    return 0;
}

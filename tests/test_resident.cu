// Срез 4, частичный бюджет: страницы GGUF на GPU1 в пределах free-slack.
// Полные 5.6 ГиБ — только на пустой карте. Сборка: /usr/bin/nvcc -arch=sm_86 -Isrc.
#include <vela/gguf.hpp>

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

using namespace vela;

#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            return 1;                                                    \
        }                                                                \
    } while (0)

static constexpr const char* kPath =
    "/home/bezoom/storage/vela/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf";
static constexpr uint32_t kOwner = 1;
static constexpr uint64_t kStubBytes = 8ull * 1024ull * 1024ull * 1024ull;

static int load_round(const GgufMap& map) {
    size_t free_gpu0 = 0, total = 0;
    CHECK(cudaSetDevice(0) == cudaSuccess);
    CHECK(cudaMemGetInfo(&free_gpu0, &total) == cudaSuccess);

    CHECK(cudaSetDevice(1) == cudaSuccess);
    {
        void* warm = nullptr;
        CHECK(cudaMalloc(&warm, kPageBytes) == cudaSuccess);
        CHECK(cudaFree(warm) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
    }
    size_t free0 = 0, free_amb = 0;
    CHECK(cudaMemGetInfo(&free0, &total) == cudaSuccess);
    CHECK(cudaMemGetInfo(&free_amb, &total) == cudaSuccess);
    free0 = free_amb;

    const uint64_t room = free0 > kGpuSlackBytes ? free0 - kGpuSlackBytes : 0;
    const uint64_t budget = room < kStubBytes ? room : kStubBytes;
    uint32_t pages = 0;
    uint64_t need = 0;
    for (const FilePage& p : map.pages) {
        if (need + p.nbytes > budget) break;
        need += p.nbytes;
        ++pages;
    }
    std::printf("gpu1 free=%zu MiB budget=%llu MiB pages=%u of %zu\n", free0 >> 20,
                (unsigned long long)(budget >> 20), pages, map.pages.size());
    CHECK(pages > 0);
    if (free0 >= map.file_size + kGpuSlackBytes) CHECK(pages == map.pages.size());

    Pager pager(pages);
    std::vector<uint32_t> ids;
    std::vector<void*> ptrs;
    ids.reserve(pages);
    ptrs.reserve(pages);
    void* stage = nullptr;
    CHECK(cudaMallocHost(&stage, kPageBytes) == cudaSuccess);

    const int fd = open(kPath, O_RDONLY);
    CHECK(fd >= 0);
    for (uint32_t i = 0; i < pages; ++i) {
        const auto got = pager.alloc(kOwner, Device::Gpu1);
        CHECK(got.status == Status::Ok);
        ids.push_back(got.page_id);
        CHECK(pager.page(got.page_id).host_off == uint64_t(got.page_id) * kPageBytes);
        const FilePage& pg = map.pages[i];
        void* dev = nullptr;
        CHECK(cudaMalloc(&dev, pg.nbytes) == cudaSuccess);
        ptrs.push_back(dev);
        CHECK(pread(fd, stage, pg.nbytes, off_t(pg.file_off)) == (ssize_t)pg.nbytes);
        CHECK(cudaMemcpy(dev, stage, pg.nbytes, cudaMemcpyHostToDevice) == cudaSuccess);
    }

    auto check_page = [&](uint32_t index) {
        const uint32_t n = map.pages[index].nbytes;
        std::vector<uint8_t> back(n), file(n);
        CHECK(cudaMemcpy(back.data(), ptrs[index], n, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(pread(fd, file.data(), n, off_t(map.pages[index].file_off)) == (ssize_t)n);
        CHECK(std::memcmp(back.data(), file.data(), n) == 0);
        return 0;
    };
    CHECK(check_page(0) == 0);
    CHECK(check_page(pages - 1) == 0);

    // LIFO: free последней выделенной возвращает тот же id.
    const uint32_t last = ids.back();
    CHECK(pager.free_page(last, kOwner).status == Status::Ok);
    CHECK(cudaFree(ptrs.back()) == cudaSuccess);
    ptrs.pop_back();
    ids.pop_back();
    const auto again = pager.alloc(kOwner, Device::Gpu1);
    CHECK(again.status == Status::Ok && again.page_id == last);
    void* re = nullptr;
    CHECK(cudaMalloc(&re, kPageBytes) == cudaSuccess);
    ids.push_back(again.page_id);
    ptrs.push_back(re);

    while (!ids.empty()) {
        CHECK(pager.free_page(ids.back(), kOwner).status == Status::Ok);
        CHECK(cudaFree(ptrs.back()) == cudaSuccess);
        ids.pop_back();
        ptrs.pop_back();
    }
    CHECK(pager.free_count() == pages);
    const auto top = pager.alloc(kOwner, Device::Gpu1);
    CHECK(top.status == Status::Ok && top.page_id == pages - 1);
    CHECK(pager.free_page(top.page_id, kOwner).status == Status::Ok);

    CHECK(cudaFreeHost(stage) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    close(fd);

    size_t free2 = 0;
    CHECK(cudaMemGetInfo(&free2, &total) == cudaSuccess);
    const int64_t back_b = int64_t(free2) - int64_t(free0);
    std::printf("gpu1 back=%lld MiB\n", (long long)back_b >> 20);
    CHECK(back_b == 0);

    size_t free_gpu0_after = 0;
    CHECK(cudaSetDevice(0) == cudaSuccess);
    CHECK(cudaMemGetInfo(&free_gpu0_after, &total) == cudaSuccess);
    CHECK(free_gpu0_after == free_gpu0);
    return 0;
}

int main() {
    GgufMap map;
    std::string err;
    if (!read_gguf(kPath, map, err)) {
        std::printf("FAIL gguf: %s\n", err.c_str());
        return 1;
    }
    int rc = 1;
    for (int attempt = 0; attempt < 3 && rc != 0; ++attempt) {
        if (attempt) std::printf("retry %d\n", attempt + 1);
        rc = load_round(map);
    }
    if (rc != 0) return rc;
    std::printf("OK: resident partial pages, file=%zu tail=%u\n", map.pages.size(),
                map.pages.back().nbytes);
    return 0;
}

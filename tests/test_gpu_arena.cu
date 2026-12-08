// Срез 3: вытеснение арены. Байты run переживают вытеснение в pinned host-зеркало
// и возврат: сперва пишем узор в run 0, затем заполняем арену так, что run 0
// вытесняется, и поднимаем его обратно. Сравнение побайтовое, счётчики – явные.
#include <rt/gpu_arena.hpp>

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

using namespace vela::rt;

namespace {

constexpr uint32_t kPage = GpuArena::kPageBytes;
constexpr uint32_t kRuns = 4;
constexpr uint32_t kRunPages = 2;
constexpr uint32_t kArenaPages = 6;  // три run из четырёх: вытеснение неизбежно

int fail(const char* what, cudaError_t e = cudaSuccess) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(e));
    } else {
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
    return 1;
}

}  // namespace

int main() {
    cudaError_t e = cudaSetDevice(0);
    if (e != cudaSuccess) return fail("cudaSetDevice", e);

    GpuArena arena;
    if (!arena.init(static_cast<uint64_t>(kArenaPages) * kPage)) return fail("arena.init");

    const uint64_t host_bytes = static_cast<uint64_t>(kRuns) * kRunPages * kPage;
    void* host = nullptr;
    e = cudaMallocHost(&host, static_cast<size_t>(host_bytes));
    if (e != cudaSuccess) return fail("cudaMallocHost", e);
    std::memset(host, 0, static_cast<size_t>(host_bytes));

    cudaStream_t stream = nullptr;
    e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return fail("stream", e);
    arena.set_stream(stream);

    if (!arena.enable_eviction(host, host_bytes)) return fail("enable_eviction");
    for (uint32_t i = 0; i < kRuns; ++i) {
        if (arena.add_run(i, kRunPages, i * kRunPages) < 0) return fail("add_run");
    }

    // Узор в run 0: каждый байт обеих страниц ненулевой.
    std::vector<uint8_t> want(static_cast<size_t>(kRunPages) * kPage);
    for (size_t i = 0; i < want.size(); ++i) {
        want[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
    }
    const int r0 = arena.acquire(0);
    if (r0 < 0) return fail("acquire run 0");
    e = cudaMemcpyAsync(arena.run_ptr(r0), want.data(), want.size(), cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return fail("write run 0", e);
    arena.mark_dirty(r0);

    // Заполняем арену: run 0 становится самым давним и уезжает в зеркало.
    for (uint32_t i = 1; i < kRuns; ++i) {
        const int r = arena.acquire(i);
        if (r < 0) return fail("acquire other run");
        e = cudaMemsetAsync(arena.run_ptr(r), static_cast<int>(i), kRunPages * kPage, stream);
        if (e != cudaSuccess) return fail("fill other run", e);
        arena.mark_dirty(r);
    }
    if (arena.evictions() == 0) return fail("no eviction happened");

    // Возврат: run 0 должен приехать из зеркала байт-в-байт.
    const int back = arena.acquire(0);
    if (back < 0) return fail("re-acquire run 0");
    std::vector<uint8_t> got(want.size());
    e = cudaMemcpyAsync(got.data(), arena.run_ptr(back), got.size(), cudaMemcpyDeviceToHost,
                        stream);
    if (e != cudaSuccess) return fail("read run 0", e);
    e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return fail("sync run 0", e);
    if (got != want) return fail("run 0 bytes changed by eviction");

    // Второй цикл: run 1 тоже должен пережить вытеснение со своим узором.
    for (uint32_t i = 2; i < kRuns; ++i) {
        if (arena.acquire(i) < 0) return fail("acquire for second cycle");
    }
    const int r1 = arena.acquire(1);
    if (r1 < 0) return fail("re-acquire run 1");
    std::vector<uint8_t> ones(static_cast<size_t>(kRunPages) * kPage, 1);
    std::vector<uint8_t> got1(ones.size());
    e = cudaMemcpyAsync(got1.data(), arena.run_ptr(r1), got1.size(), cudaMemcpyDeviceToHost,
                        stream);
    if (e != cudaSuccess) return fail("read run 1", e);
    e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return fail("sync run 1", e);
    if (got1 != ones) return fail("run 1 bytes changed by eviction");

    std::printf("OK: gpu arena eviction runs=%u faults=%llu evicts=%llu resident=%u\n", kRuns,
                static_cast<unsigned long long>(arena.faults()),
                static_cast<unsigned long long>(arena.evictions()), arena.resident_runs());
    cudaFreeHost(host);
    cudaStreamDestroy(stream);
    return 0;
}

// Срез 2: сырой файл с диска через O_DIRECT, два pinned-слота, H2D только на GPU0.
// Сборка: /usr/bin/nvcc -arch=sm_86 (см. PITFALLS про 13.0).
#include <vela/pager.hpp>

#include <cuda_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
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

static constexpr const char* kRawPath =
    "/home/bezoom/storage/vela/vela_test.raw";
static constexpr uint32_t kPages = 8;  // 32 МиБ: больше двух слотов, конвейер реален

static uint32_t lcg(uint32_t s) { return s * 1664525u + 1013904223u; }

static void fill_pattern(uint8_t* buf, size_t n, uint64_t file_off) {
    uint32_t st = static_cast<uint32_t>(file_off ^ 0x9E3779B9u);
    for (size_t i = 0; i < n / 4; ++i) {
        st = lcg(st);
        std::memcpy(buf + i * 4, &st, 4);
    }
}

int main() {
    // 1. Сырой файл на DataDrive, не шард.
    const size_t total_bytes = size_t(kPages) * kPageBytes;
    std::vector<uint8_t> expect(total_bytes);
    fill_pattern(expect.data(), total_bytes, 0);
    {
        int fd = open(kRawPath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        CHECK(fd >= 0);
        CHECK(write(fd, expect.data(), total_bytes) == (ssize_t)total_bytes);
        close(fd);
    }

    // 2. GPU1 не участвует: фиксируем его free до и сверим после.
    size_t free1_before = 0, total = 0;
    CHECK(cudaSetDevice(1) == cudaSuccess);
    CHECK(cudaMemGetInfo(&free1_before, &total) == cudaSuccess);

    CHECK(cudaSetDevice(0) == cudaSuccess);
    // Прогрев контекста (см. срез 1).
    {
        void* warm = nullptr;
        CHECK(cudaMalloc(&warm, kPageBytes) == cudaSuccess);
        CHECK(cudaFree(warm) == cudaSuccess);
    }

    // 3. Два pinned-слота; кучи на пути нет.
    void* slot[2] = {nullptr, nullptr};
    CHECK(cudaMallocHost(&slot[0], kPageBytes) == cudaSuccess);
    CHECK(cudaMallocHost(&slot[1], kPageBytes) == cudaSuccess);
    void* devbuf = nullptr;
    CHECK(cudaMalloc(&devbuf, total_bytes) == cudaSuccess);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream) == cudaSuccess);
    cudaEvent_t ev[kPages];
    for (uint32_t i = 0; i < kPages; ++i) CHECK(cudaEventCreate(&ev[i]) == cudaSuccess);

    // 4. O_DIRECT: выравнивание адреса, смещения и длины кратны 4096.
    int fd = open(kRawPath, O_RDONLY | O_DIRECT);
    CHECK(fd >= 0);

    const uint32_t done_target = kPages;
    uint32_t issued = 0, completed = 0;
    while (completed < done_target) {
        if (issued < kPages) {
            void* s = slot[issued % 2];
            // Не перезаписываем слот раньше copy: ждём событие той же чётности.
            if (issued >= 2) CHECK(cudaEventSynchronize(ev[issued - 2]) == cudaSuccess);
            const ssize_t got = pread(fd, s, kPageBytes, off_t(issued) * kPageBytes);
            CHECK(got == (ssize_t)kPageBytes);  // EINVAL/короткое чтение = провал среза
            CHECK(cudaMemcpyAsync((uint8_t*)devbuf + size_t(issued) * kPageBytes, s,
                                  kPageBytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
            CHECK(cudaEventRecord(ev[issued], stream) == cudaSuccess);
            ++issued;
        }
        while (completed < issued) {
            const cudaError_t st = cudaEventQuery(ev[completed]);
            if (st == cudaErrorNotReady) break;
            CHECK(st == cudaSuccess);
            ++completed;
        }
    }
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    close(fd);

    // 5. Приёмка: байты на GPU0 совпадают с файлом.
    std::vector<uint8_t> got(total_bytes, 0);
    CHECK(cudaMemcpy(got.data(), devbuf, total_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::memcmp(got.data(), expect.data(), total_bytes) == 0);

    // 6. GPU1 в копировании не участвовал.
    size_t free1_after = 0;
    CHECK(cudaSetDevice(1) == cudaSuccess);
    CHECK(cudaMemGetInfo(&free1_after, &total) == cudaSuccess);
    CHECK(free1_after == free1_before);

    cudaSetDevice(0);
    cudaFree(devbuf);
    cudaFreeHost(slot[0]);
    cudaFreeHost(slot[1]);
    for (uint32_t i = 0; i < kPages; ++i) cudaEventDestroy(ev[i]);
    cudaStreamDestroy(stream);
    unlink(kRawPath);

    std::printf("OK: stream slice 2, pages=%u bytes=%zu\n", kPages, total_bytes);
    return 0;
}

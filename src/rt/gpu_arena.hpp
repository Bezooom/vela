// Срез 3: единый пул 4-МиБ страниц в VRAM. Состояние SSM, история свёртки и KV
// живут здесь, а не отдельными cudaMalloc из DevPool: у пула один адрес, одна
// статистика и место под компактификацию/вытеснение в следующих шагах.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vela::rt {

class GpuArena {
public:
    static constexpr uint32_t kPageBytes = 4u << 20;

    GpuArena() = default;
    ~GpuArena() {
        if (base_) cudaFree(base_);
    }
    GpuArena(const GpuArena&) = delete;
    GpuArena& operator=(const GpuArena&) = delete;

    bool init(uint64_t bytes) {
        const uint64_t pages = bytes / kPageBytes;
        if (pages == 0) return false;
        pages_ = static_cast<uint32_t>(pages);
        if (cudaMalloc(reinterpret_cast<void**>(&base_),
                       static_cast<size_t>(pages_) * kPageBytes) != cudaSuccess) {
            base_ = nullptr;
            return false;
        }
        used_.assign(pages_, 0);
        return true;
    }

    uint32_t pages() const { return pages_; }
    uint64_t bytes() const { return static_cast<uint64_t>(pages_) * kPageBytes; }
    uint32_t used_pages() const { return used_pages_; }
    uint32_t free_pages() const { return pages_ - used_pages_; }

    // Первый подходящий непрерывный отрезок: KV-слою нужен плоский массив страниц.
    int alloc(uint32_t n) {
        if (n == 0 || n > pages_) return -1;
        uint32_t run = 0;
        for (uint32_t i = 0; i < pages_; ++i) {
            if (used_[i]) {
                run = 0;
                continue;
            }
            if (++run == n) {
                const uint32_t start = i + 1 - n;
                for (uint32_t j = start; j <= i; ++j) used_[j] = 1;
                used_pages_ += n;
                return static_cast<int>(start);
            }
        }
        return -1;
    }

    void release(int start, uint32_t n) {
        if (start < 0) return;
        for (uint32_t i = 0; i < n; ++i) used_[static_cast<uint32_t>(start) + i] = 0;
        used_pages_ -= n;
    }

    uint8_t* page(uint32_t i) { return base_ + static_cast<size_t>(i) * kPageBytes; }
    const uint8_t* page(uint32_t i) const {
        return base_ + static_cast<size_t>(i) * kPageBytes;
    }

private:
    uint8_t* base_ = nullptr;
    uint32_t pages_ = 0;
    uint32_t used_pages_ = 0;
    std::vector<uint8_t> used_;
};

}  // namespace vela::rt

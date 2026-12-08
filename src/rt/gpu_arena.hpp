// Срез 3: единый пул 4-МиБ страниц в VRAM. Состояние SSM, история свёртки и KV
// живут здесь, а не отдельными cudaMalloc из DevPool: у пула один адрес, одна
// статистика и место под компактификацию/вытеснение.
//
// Вытеснение: run (непрерывный отрезок страниц одного слоя) целиком уезжает в
// pinned host-зеркало и возвращается оттуда. Форвард идёт послойно, поэтому в
// VRAM достаточно держать состояние одного-двух слоёв, а не всего стека.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vela::rt {

class GpuArena {
public:
    static constexpr uint32_t kPageBytes = 4u << 20;
    static constexpr uint32_t kMaxRuns = 256;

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

    // --- Вытеснение -----------------------------------------------------------
    // Зеркало живёт в pinned RAM: адрес его страницы i = host_ + i * 4 МиБ.
    // Размер зеркала задаёт вызывающий; сессия не даёт ему уйти за свой лимит.
    bool enable_eviction(void* host_pages, uint64_t host_bytes) {
        if (!base_ || !host_pages) return false;
        if (host_bytes < static_cast<uint64_t>(kPageBytes)) return false;
        host_ = static_cast<uint8_t*>(host_pages);
        host_pages_ = host_bytes / kPageBytes;
        return true;
    }
    bool streaming() const { return host_ != nullptr; }
    void set_stream(cudaStream_t s) { stream_ = s; }

    // Регистрирует будущий run. tag уникален в пределах сессии; host_page – начало
    // его отрезка в зеркале. Возвращает id run или -1.
    int add_run(uint32_t tag, uint32_t n, uint32_t host_page) {
        if (!streaming() || runs_.size() >= kMaxRuns) return -1;
        if (n == 0 || n > pages_) return -1;
        if (static_cast<uint64_t>(host_page) + n > host_pages_) return -1;
        if (find(tag) >= 0) return -1;
        Runs r;
        r.tag = tag;
        r.pages = n;
        r.host_page = host_page;
        runs_.push_back(r);
        return static_cast<int>(runs_.size() - 1);
    }

    // Возвращает run в устройство. Если места нет, вытесняет самый давно
    // использованный run (грязный пишется в зеркало). Данные поднимаются из
    // зеркала в том же потоке, поэтому копия упорядочена с ядрами слоя.
    int acquire(uint32_t tag) {
        const int id = find(tag);
        if (id < 0) return -1;
        Runs& r = runs_[static_cast<size_t>(id)];
        if (r.valid) {
            r.last_use = ++clock_;
            return id;
        }
        int start = find_free(r.pages);
        while (start < 0) {
            if (!evict_one(id)) break;
            start = find_free(r.pages);
        }
        if (start < 0) return -1;
        for (uint32_t i = 0; i < r.pages; ++i) used_[static_cast<uint32_t>(start) + i] = 1;
        used_pages_ += r.pages;
        r.start = static_cast<uint32_t>(start);
        r.valid = true;
        r.dirty = false;
        r.last_use = ++clock_;
        if (cudaMemcpyAsync(page(r.start),
                            host_ + static_cast<size_t>(r.host_page) * kPageBytes,
                            static_cast<size_t>(r.pages) * kPageBytes,
                            cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            for (uint32_t i = 0; i < r.pages; ++i) used_[r.start + i] = 0;
            used_pages_ -= r.pages;
            r.valid = false;
            return -1;
        }
        ++faults_;
        return id;
    }

    uint8_t* run_ptr(int id) {
        if (id < 0 || static_cast<size_t>(id) >= runs_.size()) return nullptr;
        return page(runs_[static_cast<size_t>(id)].start);
    }

    void touch(int id) {
        if (id < 0 || static_cast<size_t>(id) >= runs_.size()) return;
        runs_[static_cast<size_t>(id)].last_use = ++clock_;
    }

    // Слой писал в страницы run (состояние GDN, окно свёртки или KV).
    void mark_dirty(int id) {
        if (id < 0 || static_cast<size_t>(id) >= runs_.size()) return;
        runs_[static_cast<size_t>(id)].dirty = true;
    }

    uint64_t faults() const { return faults_; }
    uint64_t evictions() const { return evictions_; }
    uint32_t resident_runs() const {
        uint32_t n = 0;
        for (const Runs& r : runs_) n += r.valid ? 1u : 0u;
        return n;
    }

private:
    struct Runs {
        uint32_t start = 0;
        uint32_t pages = 0;
        uint32_t host_page = 0;
        uint32_t tag = 0;
        bool valid = false;
        bool dirty = false;
        uint64_t last_use = 0;
    };

    int find(uint32_t tag) const {
        for (size_t i = 0; i < runs_.size(); ++i) {
            if (runs_[i].tag == tag) return static_cast<int>(i);
        }
        return -1;
    }

    int find_free(uint32_t n) const {
        uint32_t run = 0;
        for (uint32_t i = 0; i < pages_; ++i) {
            if (used_[i]) {
                run = 0;
                continue;
            }
            if (++run == n) return static_cast<int>(i + 1 - n);
        }
        return -1;
    }

    bool evict_one(int keep) {
        int victim = -1;
        uint64_t best = UINT64_MAX;
        for (size_t i = 0; i < runs_.size(); ++i) {
            const Runs& r = runs_[i];
            if (static_cast<int>(i) == keep || !r.valid) continue;
            if (r.last_use < best) {
                best = r.last_use;
                victim = static_cast<int>(i);
            }
        }
        if (victim < 0) return false;
        Runs& r = runs_[static_cast<size_t>(victim)];
        if (r.dirty &&
            cudaMemcpyAsync(host_ + static_cast<size_t>(r.host_page) * kPageBytes,
                            page(r.start), static_cast<size_t>(r.pages) * kPageBytes,
                            cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
            return false;
        }
        for (uint32_t i = 0; i < r.pages; ++i) used_[r.start + i] = 0;
        used_pages_ -= r.pages;
        r.valid = false;
        r.dirty = false;
        ++evictions_;
        return true;
    }

    uint8_t* base_ = nullptr;
    uint8_t* host_ = nullptr;
    cudaStream_t stream_ = nullptr;
    uint32_t pages_ = 0;
    uint32_t host_pages_ = 0;
    uint32_t used_pages_ = 0;
    uint64_t clock_ = 0;
    uint64_t faults_ = 0;
    uint64_t evictions_ = 0;
    std::vector<uint8_t> used_;
    std::vector<Runs> runs_;
};

}  // namespace vela::rt

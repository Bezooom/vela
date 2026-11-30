// Реализация старта CUDA. Сборка: /usr/bin/nvcc -arch=sm_86 -Isrc -c.
// Контракт: docs/contract.md, «Старт CUDA». На hot path CUDA-вызовов нет.
#include <vela/cuda_pool.hpp>
#include <vela/pager.hpp>

#include <cuda_runtime.h>

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace vela {
namespace {

void* g_h2d_host[kH2dHostSlots] = {nullptr};
cudaStream_t g_h2d_stream = nullptr;
cudaEvent_t g_h2d_ev[kH2dHostSlots] = {};
bool g_h2d_pending[kH2dHostSlots] = {};

void set_err(char* err, size_t len, const char* msg) {
    if (err != nullptr && len != 0) {
        std::snprintf(err, len, "%s", msg);
    }
}

// Чужие compute-процессы по nvidia-smi. Свой pid не считаем.
// Вызов только на старте, не на hot path.
int foreign_apps(std::string* listing) {
    FILE* p = popen("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null", "r");
    if (p == nullptr) return -1;
    char line[256];
    int foreign = 0;
    while (std::fgets(line, sizeof(line), p) != nullptr) {
        const int pid = std::atoi(line);
        if (pid == 0 || pid == int(getpid())) continue;
        ++foreign;
        if (listing != nullptr) {
            if (!listing->empty()) listing->append("; ");
            const char* nl = std::strchr(line, '\n');
            const size_t n = nl != nullptr ? size_t(nl - line) : std::strlen(line);
            listing->append(line, n);
        }
    }
    pclose(p);
    return foreign;
}

bool init_one(CudaPool& pool, int dev, uint32_t cap, bool strict,
              const std::string& apps, char* err, size_t err_len) {
    pool.device = dev;
    const cudaError_t sd = cudaSetDevice(dev);
    if (sd != cudaSuccess) {
        std::snprintf(err, err_len, "cudaSetDevice(%d): %s", dev, cudaGetErrorString(sd));
        return false;
    }
    // Primary context дозагружает VRAM на первом настоящем cudaMalloc:
    // без прогрева free снят завышенным (см. PITFALLS / срез 1).
    void* warm = nullptr;
    if (cudaMalloc(&warm, kPageBytes) != cudaSuccess ||
        cudaFree(warm) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        set_err(err, err_len, "cuda warm-up failed");
        return false;
    }
    size_t free0 = 0, free_amb = 0, total = 0;
    if (cudaMemGetInfo(&free0, &total) != cudaSuccess ||
        cudaMemGetInfo(&free_amb, &total) != cudaSuccess) {
        set_err(err, err_len, "cudaMemGetInfo failed");
        return false;
    }
    free0 = free_amb;  // контроль фонового дрейфа, как в test_devices.cu
    pool.free_bytes = free0;
    pool.total_bytes = total;
    std::printf("cuda dev %d: free=%zu total=%zu MiB, foreign=%s\n", dev, free0 >> 20, total >> 20,
                apps.empty() ? "no" : apps.c_str());
    if (strict && !apps.empty()) {
        set_err(err, err_len, "foreign compute apps with --strict");
        return false;
    }
    const uint64_t usable = free0 > kGpuSlackBytes ? uint64_t(free0 - kGpuSlackBytes) : 0;
    uint32_t fit = uint32_t(usable / kPageBytes);
    if (fit > cap) fit = cap;
    if (fit == 0) {
        set_err(err, err_len, "no VRAM left after slack");
        return false;
    }
    pool.pages = fit;
    if (cudaMalloc(&pool.base, size_t(fit) * kPageBytes) != cudaSuccess) {
        pool.base = nullptr;
        pool.pages = 0;
        set_err(err, err_len, "cudaMalloc pool failed");
        return false;
    }
    // Дотрагиваемся до первой и последней страницы: память реальна, а не резервация.
    auto* bytes = static_cast<uint8_t*>(pool.base);
    const size_t last = (size_t(fit) - 1) * kPageBytes;
    if (cudaMemset(bytes, 0, 1) != cudaSuccess ||
        cudaMemset(bytes + last, 0, 1) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(pool.base);
        pool.base = nullptr;
        pool.pages = 0;
        set_err(err, err_len, "cuda pool touch failed");
        return false;
    }
    std::printf("cuda dev %d: pages=%u base=%p\n", dev, fit, pool.base);
    return true;
}

}  // namespace

bool cuda_pools_init(CudaPool pools[2], bool strict, char* err, size_t err_len) {
    pools[0] = CudaPool{};
    pools[1] = CudaPool{};
    set_err(err, err_len, "");
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
        set_err(err, err_len, "need at least two CUDA devices");
        return false;
    }
    std::string apps;
    if (foreign_apps(&apps) < 0) {
        set_err(err, err_len, "nvidia-smi unavailable");
        return false;
    }
    if (!init_one(pools[0], 0, kGpu0BudgetPages, strict, apps, err, err_len)) {
        cuda_pools_free(pools);
        return false;
    }
    if (!init_one(pools[1], 1, kGpu1BudgetPages, strict, apps, err, err_len)) {
        cuda_pools_free(pools);
        return false;
    }
    for (uint32_t i = 0; i < kH2dHostSlots; ++i) {
        if (cudaMallocHost(&g_h2d_host[i], kPageBytes) != cudaSuccess) {
            g_h2d_host[i] = nullptr;
            set_err(err, err_len, "cudaMallocHost H2D slot failed");
            cuda_pools_free(pools);
            return false;
        }
    }
    if (cudaStreamCreateWithFlags(&g_h2d_stream, cudaStreamNonBlocking) != cudaSuccess) {
        g_h2d_stream = nullptr;
        set_err(err, err_len, "cudaStreamCreate failed");
        cuda_pools_free(pools);
        return false;
    }
    for (uint32_t i = 0; i < kH2dHostSlots; ++i) {
        if (cudaEventCreateWithFlags(&g_h2d_ev[i], cudaEventDisableTiming) != cudaSuccess) {
            g_h2d_ev[i] = nullptr;
            set_err(err, err_len, "cudaEventCreate failed");
            cuda_pools_free(pools);
            return false;
        }
    }
    // Скаляр суммы: один раз на старте, не на каждый Sum.
    if (!cuda_sum_init()) {
        set_err(err, err_len, "cuda_sum_init failed");
        cuda_pools_free(pools);
        return false;
    }
    return true;
}

void cuda_pools_free(CudaPool pools[2]) {
    for (uint32_t i = 0; i < kH2dHostSlots; ++i) {
        if (g_h2d_host[i] != nullptr) {
            cudaFreeHost(g_h2d_host[i]);
            g_h2d_host[i] = nullptr;
        }
    }
    if (g_h2d_stream != nullptr) {
        cudaStreamDestroy(g_h2d_stream);
        g_h2d_stream = nullptr;
    }
    for (uint32_t i = 0; i < kH2dHostSlots; ++i) {
        if (g_h2d_ev[i] != nullptr) {
            cudaEventDestroy(g_h2d_ev[i]);
            g_h2d_ev[i] = nullptr;
        }
        g_h2d_pending[i] = false;
    }
    for (int d = 0; d < 2; ++d) {
        if (pools[d].base != nullptr) {
            cudaSetDevice(pools[d].device);
            cudaFree(pools[d].base);
            pools[d].base = nullptr;
            pools[d].pages = 0;
        }
    }
}

void* cuda_host_slot(uint32_t slot) {
    return slot < kH2dHostSlots ? g_h2d_host[slot] : nullptr;
}

bool cuda_h2d_async(uint32_t host_slot, uint64_t dev_addr) {
    if (host_slot >= kH2dHostSlots || g_h2d_host[host_slot] == nullptr || dev_addr == 0 ||
        g_h2d_stream == nullptr || g_h2d_ev[host_slot] == nullptr) {
        return false;
    }
    if (cudaSetDevice(0) != cudaSuccess) return false;
    const cudaError_t cp = cudaMemcpyAsync(reinterpret_cast<void*>(dev_addr), g_h2d_host[host_slot],
                                           kPageBytes, cudaMemcpyHostToDevice, g_h2d_stream);
    if (cp != cudaSuccess) return false;
    if (cudaEventRecord(g_h2d_ev[host_slot], g_h2d_stream) != cudaSuccess) return false;
    g_h2d_pending[host_slot] = true;
    return true;
}

bool cuda_h2d_wait(uint32_t host_slot) {
    if (host_slot >= kH2dHostSlots) return false;
    if (!g_h2d_pending[host_slot]) return true;
    if (cudaEventSynchronize(g_h2d_ev[host_slot]) != cudaSuccess) return false;
    g_h2d_pending[host_slot] = false;
    return true;
}

bool cuda_h2d(uint32_t host_slot, uint64_t dev_addr) {
    return cuda_h2d_async(host_slot, dev_addr) && cuda_h2d_wait(host_slot);
}

bool cuda_d2h(uint64_t dev_addr, void* host_ptr) {
    if (dev_addr == 0 || host_ptr == nullptr) return false;
    if (cudaSetDevice(0) != cudaSuccess) return false;
    return cudaMemcpy(host_ptr, reinterpret_cast<void*>(dev_addr), kPageBytes,
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool cuda_h2d_pending(uint32_t host_slot) {
    if (host_slot >= kH2dHostSlots || !g_h2d_pending[host_slot]) return false;
    return cudaEventQuery(g_h2d_ev[host_slot]) == cudaErrorNotReady;
}

}  // namespace vela

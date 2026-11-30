// Сумма u32 страницы на месте: ядро на GPU0 вместо копии 4 МиБ в хост.
// Скаляр выделяется один раз при старте пула, не на каждый Sum.
#include <vela/cuda_pool.hpp>
#include <vela/pager.hpp>

#include <cuda_runtime.h>

#include <cstdint>

namespace vela {
namespace {

uint64_t* g_sum_scalar = nullptr;

__global__ void page_sum_kernel(const uint32_t* __restrict__ p, uint64_t* out, uint32_t words) {
    uint64_t acc = 0;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = blockDim.x * gridDim.x;
    for (uint32_t i = tid; i < words; i += stride) acc += uint64_t(p[i]);
    // Одна атомарная операция на поток: 1M слов на 256×1024 потоков дешёв.
    if (acc != 0) atomicAdd(reinterpret_cast<unsigned long long*>(out), (unsigned long long)acc);
}

}  // namespace

bool cuda_sum_init() {
    if (g_sum_scalar != nullptr) return true;
    if (cudaSetDevice(0) != cudaSuccess) return false;
    if (cudaMalloc(reinterpret_cast<void**>(&g_sum_scalar), sizeof(uint64_t)) != cudaSuccess) {
        g_sum_scalar = nullptr;
        return false;
    }
    return true;
}

bool cuda_page_sum(uint64_t dev_addr, uint64_t* out) {
    if (dev_addr == 0 || out == nullptr || g_sum_scalar == nullptr) return false;
    if (cudaSetDevice(0) != cudaSuccess) return false;
    if (cudaMemset(g_sum_scalar, 0, sizeof(uint64_t)) != cudaSuccess) return false;

    constexpr uint32_t kBlock = 256;
    const uint32_t words = kPageBytes / 4u;
    const uint32_t blocks = (words + kBlock - 1) / kBlock;
    page_sum_kernel<<<blocks, kBlock>>>(reinterpret_cast<const uint32_t*>(dev_addr), g_sum_scalar,
                                        words);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    return cudaMemcpy(out, g_sum_scalar, sizeof(uint64_t), cudaMemcpyDeviceToHost) == cudaSuccess;
}

}  // namespace vela

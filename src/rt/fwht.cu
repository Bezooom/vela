// Один CUDA-блок на сегмент block_size; бабочки в shared-памяти.
#include <rt/fwht_cuda.hpp>

#include <cuda_runtime.h>

namespace vela::rt {
namespace {

__global__ void fwht_kernel(float* x, uint32_t block) {
    extern __shared__ float s[];
    const uint32_t base = blockIdx.x * block;
    const uint32_t tid = threadIdx.x;
    s[tid] = x[base + tid];
    __syncthreads();
    for (uint32_t h = 1; h < block; h <<= 1) {
        if ((tid & h) == 0) {
            const float a = s[tid];
            const float b = s[tid + h];
            s[tid] = a + b;
            s[tid + h] = a - b;
        }
        __syncthreads();
    }
    x[base + tid] = s[tid] * rsqrtf(static_cast<float>(block));
}

}  // namespace

bool fwht_blocks_cuda(float* x, uint32_t width, uint32_t block_size) {
    if (!x || width == 0 || block_size == 0 || width % block_size != 0) return false;
    if (block_size > 1024) return false;  // больше потоков на блок не бывает без итераций
    const size_t bytes = static_cast<size_t>(width) * sizeof(float);
    void* d = nullptr;
    if (cudaMalloc(&d, bytes) != cudaSuccess) return false;
    bool ok = cudaMemcpy(d, x, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        fwht_kernel<<<width / block_size, block_size, static_cast<size_t>(block_size) * sizeof(float)>>>(
            static_cast<float*>(d), block_size);
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpy(x, d, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(d);
    return ok;
}

}  // namespace vela::rt

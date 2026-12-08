// Один CUDA-блок на сегмент block_size; бабочки в shared-памяти.
// Варианты: чистый FWHT, FWHT со знаками (fold) и fold с Q8-квантованием хвоста:
// знаки и квантование идут по тем же элементам, что уже лежат в shared, поэтому
// отдельные ядра знаков и квантования шагу не нужны.
#include <rt/fwht_cuda.hpp>
#include <rt/stream.hpp>

#include <cuda_runtime.h>

namespace vela::rt {
namespace {

// Бабочки над shared-сегментом; x[base+tid] уже содержит вход (со знаками).
__device__ __forceinline__ void fwht_butterflies(float* s, uint32_t block, uint32_t tid) {
    for (uint32_t h = 1; h < block; h <<= 1) {
        if ((tid & h) == 0) {
            const float a = s[tid];
            const float b = s[tid + h];
            s[tid] = a + b;
            s[tid + h] = a - b;
        }
        __syncthreads();
    }
}

__global__ void fwht_kernel(float* x, uint32_t block) {
    extern __shared__ float s[];
    const uint32_t base = blockIdx.x * block;
    const uint32_t tid = threadIdx.x;
    s[tid] = x[base + tid];
    __syncthreads();
    fwht_butterflies(s, block, tid);
    x[base + tid] = s[tid] * rsqrtf(static_cast<float>(block));
}

__global__ void fwht_signed_kernel(float* x, const float* signs, uint32_t block) {
    extern __shared__ float s[];
    const uint32_t base = blockIdx.x * block;
    const uint32_t tid = threadIdx.x;
    s[tid] = x[base + tid] * signs[base + tid];
    __syncthreads();
    fwht_butterflies(s, block, tid);
    x[base + tid] = s[tid] * rsqrtf(static_cast<float>(block));
}

// Группа Q8 – 32 соседних элемента; при blockDim == block варп совпадает
// с группой, поэтому amax считается теми же shfl, что в quantize_q8_kernel.
__global__ void fwht_fold_q8_kernel(float* x, const float* signs, uint32_t block, int8_t* q,
                                    float* d) {
    extern __shared__ float s[];
    const uint32_t base = blockIdx.x * block;
    const uint32_t tid = threadIdx.x;
    s[tid] = x[base + tid] * signs[base + tid];
    __syncthreads();
    fwht_butterflies(s, block, tid);
    const float v = s[tid] * rsqrtf(static_cast<float>(block));
    x[base + tid] = v;

    const uint32_t lane = tid & 31u;
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = amax / 127.0f;
    const float r = v / (scale != 0.0f ? scale : 1.0f);
    int val = static_cast<int>(r >= 0.0f ? floorf(r + 0.5f) : ceilf(r - 0.5f));
    val = max(-127, min(127, val));
    q[base + tid] = static_cast<int8_t>(val);
    if (lane == 0) d[(base >> 5) + (tid >> 5)] = scale;
}

// Срез 5: токен-мажорный батч. blockIdx.y = b; x/q/scale сдвигаются на b*width.
// Срез 5: fold+Q8 с масштабом RMS на входе: x не нормализуется отдельным проходом.
// Произведение то же, что у scalar-пути: x[i] * (inv[b] * w[i]).
__global__ void fwht_fold_q8_scaled_batch_kernel(float* x, const float* signs, const float* w,
                                                 const float* inv, uint32_t block, int8_t* q,
                                                 float* d, uint32_t width) {
    extern __shared__ float s[];
    const uint32_t b = blockIdx.y;
    const uint32_t base = b * width + blockIdx.x * block;
    const uint32_t tid = threadIdx.x;
    const uint32_t si = blockIdx.x * block + tid;
    const float v0 = x[base + tid] * (inv[b] * w[si]);
    s[tid] = v0 * signs[si];
    __syncthreads();
    fwht_butterflies(s, block, tid);
    const float v = s[tid] * rsqrtf(static_cast<float>(block));
    x[base + tid] = v;

    const uint32_t lane = tid & 31u;
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = amax / 127.0f;
    const float r = v / (scale != 0.0f ? scale : 1.0f);
    int val = static_cast<int>(r >= 0.0f ? floorf(r + 0.5f) : ceilf(r - 0.5f));
    val = max(-127, min(127, val));
    q[base + tid] = static_cast<int8_t>(val);
    if (lane == 0) d[(base >> 5) + (tid >> 5)] = scale;
}

__global__ void fwht_fold_q8_batch_kernel(float* x, const float* signs, uint32_t block,
                                          int8_t* q, float* d, uint32_t width) {
    extern __shared__ float s[];
    const uint32_t b = blockIdx.y;
    const uint32_t base = b * width + blockIdx.x * block;
    const uint32_t tid = threadIdx.x;
    s[tid] = x[base + tid] * signs[blockIdx.x * block + tid];
    __syncthreads();
    fwht_butterflies(s, block, tid);
    const float v = s[tid] * rsqrtf(static_cast<float>(block));
    x[base + tid] = v;

    const uint32_t lane = tid & 31u;
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = amax / 127.0f;
    const float r = v / (scale != 0.0f ? scale : 1.0f);
    int val = static_cast<int>(r >= 0.0f ? floorf(r + 0.5f) : ceilf(r - 0.5f));
    val = max(-127, min(127, val));
    q[base + tid] = static_cast<int8_t>(val);
    if (lane == 0) {
        d[(base >> 5) + (tid >> 5)] = scale;
    }
}

}  // namespace

bool fwht_blocks_cuda(float* d_x, uint32_t width, uint32_t block_size) {
    if (!d_x || width == 0 || block_size == 0 || width % block_size != 0) return false;
    if (block_size > 1024) return false;  // больше потоков на блок не бывает без итераций
    fwht_kernel<<<width / block_size, block_size, static_cast<size_t>(block_size) * sizeof(float),
                  rt_stream()>>>(d_x, block_size);
    return cudaGetLastError() == cudaSuccess;
}

bool fwht_blocks_signed_cuda(float* d_x, uint32_t width, const float* d_signs,
                             uint32_t block_size) {
    if (!d_x || !d_signs || width == 0 || block_size == 0 || width % block_size != 0)
        return false;
    if (block_size > 1024) return false;
    fwht_signed_kernel<<<width / block_size, block_size,
                         static_cast<size_t>(block_size) * sizeof(float), rt_stream()>>>(
        d_x, d_signs, block_size);
    return cudaGetLastError() == cudaSuccess;
}

bool fwht_fold_q8_cuda(float* d_x, uint32_t width, const float* d_signs, uint32_t block_size,
                       int8_t* d_q, float* d_scale) {
    if (!d_x || !d_signs || !d_q || !d_scale || width == 0 || block_size == 0 ||
        width % block_size != 0) {
        return false;
    }
    if (block_size > 1024 || block_size % 32 != 0) return false;  // группа Q8 - один варп
    fwht_fold_q8_kernel<<<width / block_size, block_size,
                          static_cast<size_t>(block_size) * sizeof(float), rt_stream()>>>(
        d_x, d_signs, block_size, d_q, d_scale);
    return cudaGetLastError() == cudaSuccess;
}

bool fwht_fold_q8_scaled_batch_cuda(float* d_x, uint32_t width, const float* d_signs,
                                    const float* d_w, const float* d_inv, uint32_t block_size,
                                    int8_t* d_q, float* d_scale, uint32_t n_batch) {
    if (!d_x || !d_signs || !d_w || !d_inv || !d_q || !d_scale || width == 0 || block_size == 0 ||
        width % block_size != 0 || n_batch == 0) {
        return false;
    }
    if (block_size > 1024 || block_size % 32 != 0) return false;
    fwht_fold_q8_scaled_batch_kernel<<<dim3(width / block_size, n_batch), block_size,
                                       static_cast<size_t>(block_size) * sizeof(float),
                                       rt_stream()>>>(d_x, d_signs, d_w, d_inv, block_size, d_q,
                                                      d_scale, width);
    return cudaGetLastError() == cudaSuccess;
}

bool fwht_fold_q8_batch_cuda(float* d_x, uint32_t width, const float* d_signs,
                             uint32_t block_size, int8_t* d_q, float* d_scale,
                             uint32_t n_batch) {
    if (!d_x || !d_signs || !d_q || !d_scale || width == 0 || block_size == 0 ||
        width % block_size != 0 || n_batch == 0) {
        return false;
    }
    if (block_size > 1024 || block_size % 32 != 0) return false;
    fwht_fold_q8_batch_kernel<<<dim3(width / block_size, n_batch), block_size,
                                static_cast<size_t>(block_size) * sizeof(float),
                                rt_stream()>>>(d_x, d_signs, block_size, d_q, d_scale, width);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace vela::rt

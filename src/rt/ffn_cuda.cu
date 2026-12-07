// M4c: FFN-ядра GPU. fold повторяет host hadamard_fold: x *= signs, затем FWHT по блокам.
#include <rt/ffn_cuda.hpp>
#include <rt/stream.hpp>

#include <rt/fwht_cuda.hpp>

#include <cuda_runtime.h>

namespace vela::rt {
namespace {

__global__ void swiglu_kernel(const float* g, const float* u, float* sw, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) sw[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
}

__global__ void add_kernel(const float* a, const float* b, float* out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

}  // namespace

bool hadamard_fold_cuda(float* d_x, uint32_t width, const float* d_signs, uint32_t block_size) {
    if (!d_x || !d_signs || width == 0 || block_size == 0) return false;
    return fwht_blocks_signed_cuda(d_x, width, d_signs, block_size);
}

bool hadamard_fold_q8_cuda(float* d_x, uint32_t width, const float* d_signs, uint32_t block_size,
                           int8_t* d_q, float* d_scale) {
    if (!d_x || !d_signs || !d_q || !d_scale || width == 0 || block_size == 0) return false;
    return fwht_fold_q8_cuda(d_x, width, d_signs, block_size, d_q, d_scale);
}

bool swiglu_cuda(const float* d_gate, const float* d_up, float* d_sw, uint32_t n) {
    if (!d_gate || !d_up || !d_sw || n == 0) return false;
    swiglu_kernel<<<(n + 255) / 256, 256, 0, rt_stream()>>>(d_gate, d_up, d_sw, n);
    return cudaGetLastError() == cudaSuccess;
}

bool add_cuda(const float* d_a, const float* d_b, float* d_out, uint32_t n) {
    if (!d_a || !d_b || !d_out || n == 0) return false;
    add_kernel<<<(n + 255) / 256, 256, 0, rt_stream()>>>(d_a, d_b, d_out, n);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace vela::rt

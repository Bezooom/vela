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

// Срез 5: token-major батч, blockIdx.y = b.
__global__ void swiglu_batch_kernel(const float* g, const float* u, float* sw, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t off = static_cast<size_t>(blockIdx.y) * n + i;
    sw[off] = g[off] / (1.0f + expf(-g[off])) * u[off];
}

__global__ void add_batch_kernel(const float* a, const float* b, float* out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t off = static_cast<size_t>(blockIdx.y) * n + i;
    out[off] = a[off] + b[off];
}

// argmax по строке голоса: меньший индекс при равных значениях, как std::max_element.
__global__ void argmax_batch_kernel(const float* logits, uint32_t vocab, uint32_t* out) {
    const uint32_t b = blockIdx.x;
    const float* row = logits + static_cast<size_t>(b) * vocab;
    const uint32_t t = threadIdx.x;
    const uint32_t T = blockDim.x;
    float bv = -INFINITY;
    uint32_t bi = 0;
    for (uint32_t i = t; i < vocab; i += T) {
        const float v = row[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    sv[t] = bv;
    si[t] = bi;
    __syncthreads();
    for (uint32_t off = T / 2; off > 0; off >>= 1) {
        if (t < off) {
            if (sv[t + off] > sv[t] || (sv[t + off] == sv[t] && si[t + off] < si[t])) {
                sv[t] = sv[t + off];
                si[t] = si[t + off];
            }
        }
        __syncthreads();
    }
    if (t == 0) out[b] = si[0];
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

bool hadamard_fold_q8_batch_cuda(float* d_x, uint32_t width, const float* d_signs,
                                 uint32_t block_size, int8_t* d_q, float* d_scale,
                                 uint32_t n_batch) {
    return fwht_fold_q8_batch_cuda(d_x, width, d_signs, block_size, d_q, d_scale, n_batch);
}

bool hadamard_fold_q8_scaled_batch_cuda(float* d_x, uint32_t width, const float* d_signs,
                                        const float* d_w, const float* d_inv,
                                        uint32_t block_size, int8_t* d_q, float* d_scale,
                                        uint32_t n_batch) {
    return fwht_fold_q8_scaled_batch_cuda(d_x, width, d_signs, d_w, d_inv, block_size, d_q,
                                          d_scale, n_batch);
}

bool swiglu_batch_cuda(const float* d_gate, const float* d_up, float* d_sw, uint32_t n,
                       uint32_t n_batch) {
    if (!d_gate || !d_up || !d_sw || n == 0 || n_batch == 0) return false;
    swiglu_batch_kernel<<<dim3((n + 255) / 256, n_batch), 256, 0, rt_stream()>>>(
        d_gate, d_up, d_sw, n);
    return cudaGetLastError() == cudaSuccess;
}

bool add_batch_cuda(const float* d_a, const float* d_b, float* d_out, uint32_t n,
                    uint32_t n_batch) {
    if (!d_a || !d_b || !d_out || n == 0 || n_batch == 0) return false;
    add_batch_kernel<<<dim3((n + 255) / 256, n_batch), 256, 0, rt_stream()>>>(d_a, d_b, d_out, n);
    return cudaGetLastError() == cudaSuccess;
}

bool argmax_batch_cuda(const float* d_logits, uint32_t vocab, uint32_t n_batch, uint32_t* d_out) {
    if (!d_logits || !d_out || vocab == 0 || n_batch == 0) return false;
    argmax_batch_kernel<<<n_batch, 256, 0, rt_stream()>>>(d_logits, vocab, d_out);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace vela::rt

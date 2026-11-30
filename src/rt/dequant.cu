// Ядра декванта. Каждая нить — один блок кодов (16 для NVFP4, 32 для MXFP8).
#include <rt/dequant_cuda.hpp>

#include <cuda_runtime.h>

namespace vela::rt {
namespace {

__device__ __forceinline__ float d_bits(uint32_t bits) { return __uint_as_float(bits); }

__device__ __forceinline__ float d_e2m1(uint8_t code) {
    const uint32_t s = (code >> 3) & 1u;
    const uint32_t e = (code >> 1) & 0x3u;
    const uint32_t m = code & 0x1u;
    uint32_t bits = s << 31;
    if (e == 0) {
        if (m) bits |= 0x3F000000u;
    } else {
        bits |= (127u + e - 1u) << 23;
        bits |= m << 22;
    }
    return d_bits(bits);
}

__device__ __forceinline__ float d_e4m3(uint8_t v) {
    const uint32_t s = (v >> 7) & 1u;
    const uint32_t e = (v >> 3) & 0xFu;
    const uint32_t m = v & 0x7u;
    if (e == 0xF && m == 0x7) return d_bits(0x7FC00000u);
    uint32_t bits = s << 31;
    if (e != 0) {
        bits |= (127u + e - 7u) << 23;
        bits |= m << 20;
    } else if (m != 0) {
        const uint32_t p = (m >= 4u) ? 2u : (m >= 2u ? 1u : 0u);
        bits |= (127u + p - 9u) << 23;
        bits |= (m - (1u << p)) << (23u - p);
    }
    return d_bits(bits);
}

__device__ __forceinline__ float d_e8m0(uint8_t v) {
    if (v == 0xFF) return d_bits(0x7FC00000u);
    return d_bits(static_cast<uint32_t>(v) << 23);
}

__global__ void nvfp4_kernel(const uint8_t* codes, const uint8_t* scales, uint32_t rows,
                             uint32_t cols, float outer, float* out) {
    const uint32_t blocks_per_row = cols / 16;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = rows * blocks_per_row;
    if (idx >= total) return;
    const uint32_t r = idx / blocks_per_row;
    const uint32_t b = idx % blocks_per_row;
    const uint8_t* c = codes + (static_cast<size_t>(r) * (cols / 2) + static_cast<size_t>(b) * 8);
    const float s = d_e4m3(scales[static_cast<size_t>(r) * blocks_per_row + b]) * outer;
    float* o = out + static_cast<size_t>(r) * cols + static_cast<size_t>(b) * 16;
    for (uint32_t k = 0; k < 8; ++k) {
        o[2 * k] = d_e2m1(c[k] & 0xF) * s;
        o[2 * k + 1] = d_e2m1(c[k] >> 4) * s;
    }
}

__global__ void mxfp8_kernel(const uint8_t* values, const uint8_t* scales, uint32_t rows,
                             uint32_t cols, float* out) {
    const uint32_t blocks_per_row = cols / 32;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = rows * blocks_per_row;
    if (idx >= total) return;
    const uint32_t r = idx / blocks_per_row;
    const uint32_t b = idx % blocks_per_row;
    const uint8_t* v = values + static_cast<size_t>(r) * cols + static_cast<size_t>(b) * 32;
    const float s = d_e8m0(scales[static_cast<size_t>(r) * blocks_per_row + b]);
    float* o = out + static_cast<size_t>(r) * cols + static_cast<size_t>(b) * 32;
    for (uint32_t k = 0; k < 32; ++k) o[k] = d_e4m3(v[k]) * s;
}

void* dev_alloc(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) return nullptr;
    return p;
}

}  // namespace

bool dequant_nvfp4_cuda(const uint8_t* codes, const uint8_t* scales, uint32_t rows, uint32_t cols,
                        float outer, float* out) {
    if (!codes || !scales || !out || rows == 0 || cols == 0 || cols % 16 != 0) return false;
    const size_t n_codes = static_cast<size_t>(rows) * (cols / 2);
    const size_t n_scales = static_cast<size_t>(rows) * (cols / 16);
    const size_t n_out = static_cast<size_t>(rows) * cols * sizeof(float);
    void *d_codes = dev_alloc(n_codes), *d_scales = dev_alloc(n_scales), *d_out = dev_alloc(n_out);
    bool ok = d_codes && d_scales && d_out;
    if (ok) {
        ok = cudaMemcpy(d_codes, codes, n_codes, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_scales, scales, n_scales, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        const uint32_t total = rows * (cols / 16);
        nvfp4_kernel<<<(total + 255) / 256, 256>>>(static_cast<const uint8_t*>(d_codes),
                                                   static_cast<const uint8_t*>(d_scales), rows, cols,
                                                   outer, static_cast<float*>(d_out));
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpy(out, d_out, n_out, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(d_codes);
    cudaFree(d_scales);
    cudaFree(d_out);
    return ok;
}

bool dequant_mxfp8_cuda(const uint8_t* values, const uint8_t* scales, uint32_t rows, uint32_t cols,
                        float* out) {
    if (!values || !scales || !out || rows == 0 || cols == 0 || cols % 32 != 0) return false;
    const size_t n_vals = static_cast<size_t>(rows) * cols;
    const size_t n_scales = static_cast<size_t>(rows) * (cols / 32);
    const size_t n_out = static_cast<size_t>(rows) * cols * sizeof(float);
    void *d_vals = dev_alloc(n_vals), *d_scales = dev_alloc(n_scales), *d_out = dev_alloc(n_out);
    bool ok = d_vals && d_scales && d_out;
    if (ok) {
        ok = cudaMemcpy(d_vals, values, n_vals, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_scales, scales, n_scales, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        const uint32_t total = rows * (cols / 32);
        mxfp8_kernel<<<(total + 255) / 256, 256>>>(static_cast<const uint8_t*>(d_vals),
                                                   static_cast<const uint8_t*>(d_scales), rows, cols,
                                                   static_cast<float*>(d_out));
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpy(out, d_out, n_out, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(d_vals);
    cudaFree(d_scales);
    cudaFree(d_out);
    return ok;
}

}  // namespace vela::rt

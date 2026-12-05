// Ядро PTQ1_0: одна нить на блок 128 весов, 28 байт входа.
#include <rt/ptq1_cuda.hpp>

#include <cuda_runtime.h>

namespace vela::rt {
namespace {

__device__ __forceinline__ float d_f16(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            uint32_t m = man;
            while ((m & 0x400) == 0) {
                m <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((m & 0x3FF) << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    return __uint_as_float(bits);
}

__global__ void ptq1_kernel(const uint8_t* blocks, uint32_t nblocks, float* out) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* blk = blocks + static_cast<size_t>(b) * 28;
    float* y = out + static_cast<size_t>(b) * 128;
    const float d = d_f16(static_cast<uint16_t>(blk[26] | (blk[27] << 8)));
    const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    uint32_t o = 0;
    for (uint32_t s = 0; s < 2; ++s) {
        const uint32_t c = s == 0 ? 16u : 8u;
        const uint32_t j = s == 0 ? 0u : 16u;
        for (uint32_t n = 0; n < 5; ++n) {
            for (uint32_t m = 0; m < c; ++m) {
                const uint8_t q = static_cast<uint8_t>(blk[j + m] * pow3[n]);
                const int xi = (static_cast<uint16_t>(q) * 3u) >> 8;
                y[o++] = static_cast<float>(xi - 1) * d;
            }
        }
    }
    for (uint32_t n = 0; n < 4; ++n) {
        for (uint32_t h = 0; h < 2; ++h) {
            const uint8_t q = static_cast<uint8_t>(blk[24 + h] * pow3[n]);
            const int xi = (static_cast<uint16_t>(q) * 3u) >> 8;
            y[o++] = static_cast<float>(xi - 1) * d;
        }
    }
}

}  // namespace

bool ptq1_dequant_cuda_into(const uint8_t* d_blocks, uint32_t nblocks, float* d_out) {
    if (!d_blocks || !d_out || nblocks == 0) return false;
    ptq1_kernel<<<(nblocks + 127) / 128, 128>>>(d_blocks, nblocks, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool ptq1_dequant_cuda(const uint8_t* blocks, uint32_t nblocks, float* out) {
    if (!blocks || !out || nblocks == 0) return false;
    const size_t in_bytes = static_cast<size_t>(nblocks) * 28;
    const size_t out_bytes = static_cast<size_t>(nblocks) * 128 * sizeof(float);
    void* d_in = nullptr;
    void* d_out = nullptr;
    bool ok = cudaMalloc(&d_in, in_bytes) == cudaSuccess && cudaMalloc(&d_out, out_bytes) == cudaSuccess;
    if (ok) {
        ok = cudaMemcpy(d_in, blocks, in_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        ptq1_kernel<<<(nblocks + 127) / 128, 128>>>(static_cast<const uint8_t*>(d_in), nblocks,
                                                    static_cast<float*>(d_out));
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(d_in);
    cudaFree(d_out);
    return ok;
}

}  // namespace vela::rt

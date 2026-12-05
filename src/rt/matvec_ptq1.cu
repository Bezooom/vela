// M4c: PTQ1_0 matvec на GPU. Та же семантика, что host matvec_q8: активация
// квантуется в Q8_0 блоками 32, веса деквантятся PTQ1-блоком 128 на лету.
#include <rt/matvec_ptq1_cuda.hpp>
#include <rt/ptq1.hpp>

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

// 28 байт -> 4 частичных суммы по 32, порядок как у host matvec_q8.
__device__ __forceinline__ void ptq1_block_dot(const uint8_t* blk, const int8_t* aq, float p[4]) {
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
                p[o >> 5] += static_cast<float>(xi - 1) * d * static_cast<float>(aq[o]);
                ++o;
            }
        }
    }
    for (uint32_t n = 0; n < 4; ++n) {
        for (uint32_t h = 0; h < 2; ++h) {
            const uint8_t q = static_cast<uint8_t>(blk[24 + h] * pow3[n]);
            const int xi = (static_cast<uint16_t>(q) * 3u) >> 8;
            p[o >> 5] += static_cast<float>(xi - 1) * d * static_cast<float>(aq[o]);
            ++o;
        }
    }
}

// Одна нить на строку: порядок сложения совпадает с host, поэтому результат бит-в-бит.
__global__ void matvec_ptq1_kernel(const uint8_t* blocks, uint32_t cols, uint32_t rows,
                                   const int8_t* aq, const float* ad, float* out) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const uint64_t w_row = static_cast<uint64_t>(cols / kPtq1Group) * kPtq1BlockBytes;
    const uint8_t* row = blocks + static_cast<uint64_t>(r) * w_row;
    float acc = 0.0f;
    for (uint32_t pb = 0; pb < cols / kPtq1Group; ++pb) {
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ptq1_block_dot(row + static_cast<uint64_t>(pb) * kPtq1BlockBytes, aq + pb * kPtq1Group, p);
        acc += p[0] * ad[pb * 4 + 0];
        acc += p[1] * ad[pb * 4 + 1];
        acc += p[2] * ad[pb * 4 + 2];
        acc += p[3] * ad[pb * 4 + 3];
    }
    out[r] = acc;
}

// Строка делится на 4 части между нитями; 32 строки на блок 128 нитей. Больше блоков,
// чем в «нить на строку», поэтому занятость SM выше на формах с малым числом строк.
__global__ void matvec_ptq1_split4_kernel(const uint8_t* blocks, uint32_t cols, uint32_t rows,
                                          const int8_t* aq, const float* ad, float* out) {
    const uint32_t lane = threadIdx.x & 3u;
    const uint32_t r = blockIdx.x * 32u + (threadIdx.x >> 2);
    if (r >= rows) return;
    const uint32_t nblk = cols / kPtq1Group;
    const uint8_t* row = blocks + static_cast<uint64_t>(r) * nblk * kPtq1BlockBytes;
    float acc = 0.0f;
    for (uint32_t pb = lane; pb < nblk; pb += 4) {
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ptq1_block_dot(row + static_cast<uint64_t>(pb) * kPtq1BlockBytes, aq + pb * kPtq1Group, p);
        acc += p[0] * ad[pb * 4 + 0];
        acc += p[1] * ad[pb * 4 + 1];
        acc += p[2] * ad[pb * 4 + 2];
        acc += p[3] * ad[pb * 4 + 3];
    }
    __shared__ float sm[32][4];
    sm[threadIdx.x >> 2][lane] = acc;
    __syncthreads();
    if (lane == 0) {
        out[r] = sm[threadIdx.x >> 2][0] + sm[threadIdx.x >> 2][1] +
                 sm[threadIdx.x >> 2][2] + sm[threadIdx.x >> 2][3];
    }
}

// Q8_0-квантование активации на GPU: блок 32, тот же порядок, что host quantize_q8.
__global__ void quantize_q8_kernel(const float* x, int8_t* q, float* d, uint32_t cols) {
    const uint32_t b = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const uint32_t i = b * 32 + t;
    if (i >= cols) return;
    const float v = x[i];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = amax / 127.0f;
    const float r = v / (scale != 0.0f ? scale : 1.0f);
    int val = static_cast<int>(r >= 0.0f ? floorf(r + 0.5f) : ceilf(r - 0.5f));
    val = max(-127, min(127, val));
    q[i] = static_cast<int8_t>(val);
    if (t == 0) d[b] = scale;
}

}  // namespace

bool matvec_ptq1_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                      const int8_t* d_aq, const float* d_ad, float* d_out) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || rows == 0 || cols == 0 || cols % 32 != 0) {
        return false;
    }
    matvec_ptq1_kernel<<<(rows + 31) / 32, 32>>>(d_blocks, cols, rows, d_aq, d_ad, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_ptq1_split4_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                            const int8_t* d_aq, const float* d_ad, float* d_out) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || rows == 0 || cols == 0 || cols % kPtq1Group != 0) {
        return false;
    }
    matvec_ptq1_split4_kernel<<<(rows + 31) / 32, 128>>>(d_blocks, cols, rows, d_aq, d_ad, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool quantize_q8_cuda(const float* d_x, int8_t* d_q, float* d_scale, uint32_t cols) {
    if (!d_x || !d_q || !d_scale || cols == 0 || cols % 32 != 0) return false;
    quantize_q8_kernel<<<cols / 32, 32>>>(d_x, d_q, d_scale, cols);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace vela::rt

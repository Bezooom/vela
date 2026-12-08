// M4c: attention-ядра GPU. Семантика повторяет host layer.cpp: RMS по головам,
// RoPE (NEOX-пары), KV с округлением к f16, softmax и гейт sigmoid.
#include <rt/attn_cuda.hpp>
#include <rt/stream.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace vela::rt {
namespace {

__device__ __forceinline__ float d_f16_to_f32(uint16_t h) {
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
            m &= 0x3FF;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t d_f32_to_f16(float f) {
    const uint32_t bits = __float_as_uint(f);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t e = static_cast<int32_t>((bits >> 23) & 0xFFu);
    const uint32_t man = bits & 0x7FFFFFu;
    if (e == 0xFF) return static_cast<uint16_t>(sign | (man ? 0x7E00u : 0x7C00u));
    int32_t he = e - 127 + 15;
    if (he >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
    if (he <= 0) {
        const uint32_t m2 = man | 0x800000u;
        const int shift = 14 - he;
        if (shift >= 32) return static_cast<uint16_t>(sign);
        const uint32_t sub = (m2 + (1u << (shift - 1))) >> shift;
        return static_cast<uint16_t>(sign | (sub & 0x3FFu));
    }
    const uint32_t m = man + 0x1000u;
    if (m & 0x800000u) return static_cast<uint16_t>(sign | ((he + 1) << 10));
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(he) << 10) | (m >> 13));
}

__device__ __forceinline__ float d_round_f16(float f) { return d_f16_to_f32(d_f32_to_f16(f)); }

// Блок на голову: потоки делят s, сумма по блоку в shared. Одна нить на голову
// с двойной точностью была узким местом (427 мкс на 5120 при heads=1).
__global__ void rms_heads_kernel(float* x, uint32_t heads, uint32_t s, const float* w,
                                 float eps) {
    const uint32_t h = blockIdx.x;
    if (h >= heads) return;
    float* p = x + static_cast<size_t>(h) * s;
    const uint32_t t = threadIdx.x;
    const uint32_t T = blockDim.x;
    float ss = 0.0f;
    for (uint32_t i = t; i < s; i += T) ss += p[i] * p[i];
    __shared__ float red[256];
    red[t] = ss;
    __syncthreads();
    for (uint32_t off = T / 2; off > 0; off >>= 1) {
        if (t < off) red[t] += red[t + off];
        __syncthreads();
    }
    const float r = 1.0f / sqrtf(red[0] / static_cast<float>(s) + eps);
    for (uint32_t i = t; i < s; i += T) p[i] *= r * w[i];
}

__global__ void rope_kernel(float* x, uint32_t heads, uint32_t head_dim, uint32_t n_rot,
                            const uint32_t* d_pos, float base) {
    const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= heads) return;
    const uint32_t pos = *d_pos;
    float* p = x + static_cast<size_t>(h) * head_dim;
    const float scale = powf(base, -2.0f / static_cast<float>(n_rot));
    const uint32_t half = n_rot / 2;
    float theta = static_cast<float>(pos);
    for (uint32_t i = 0; i < half; ++i) {
        const float c = cosf(theta);
        const float s = sinf(theta);
        const float x0 = p[i];
        const float x1 = p[i + half];
        p[i] = x0 * c - x1 * s;
        p[i + half] = x0 * s + x1 * c;
        theta *= scale;
    }
}

__global__ void kv_store_kernel(const float* k, const float* v, uint32_t n_kv, uint32_t head,
                                uint16_t* kc, uint16_t* vc, const uint32_t* d_pos, uint32_t cap) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_kv * head) return;
    const uint32_t pos = *d_pos;
    const uint32_t h = idx / head;
    const uint32_t i = idx % head;
    const size_t off = (static_cast<size_t>(h) * cap + pos) * head + i;
    kc[off] = d_f32_to_f16(k[idx]);
    vc[off] = d_f32_to_f16(v[idx]);
}

// Один блок на голову: потоки покрывают позиции score и измерения выхода.
// q/gate приходят одной полосой [голова][2*head]: q в первой половине, гейт во второй.
__global__ void split_qg_kernel(const float* qg, uint32_t n_head, uint32_t head, float* q,
                                float* gate) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n_head * head;
    if (idx >= total) return;
    const uint32_t h = idx / head;
    const uint32_t i = idx % head;
    q[idx] = qg[static_cast<size_t>(h) * 2 * head + i];
    gate[idx] = qg[static_cast<size_t>(h) * 2 * head + head + i];
}

// blockIdx.y — номер запроса в чанке: один блок на (голова, запрос), поэтому 8 запросов
// prefill идут одним запуском и занимают карту в 8 раз плотнее. token path зовёт его
// с grid.y=1 и d_pos != nullptr; чанк передаёт pos0 и d_pos = nullptr.
__global__ void attention_kernel(const float* q, const uint16_t* kc, const uint16_t* vc,
                                 uint32_t n_head, uint32_t n_kv, uint32_t head,
                                 const uint32_t* d_pos, uint32_t pos0, uint32_t cap,
                                 uint32_t ctx, const float* gate, float* out, float* scores) {
    const uint32_t h = blockIdx.x;
    const uint32_t qi = blockIdx.y;
    const uint32_t pos = d_pos ? *d_pos : pos0 + qi;
    const uint32_t t = threadIdx.x;
    const uint32_t group = n_head / n_kv;
    const uint32_t kh = h / group;
    const size_t tok = static_cast<size_t>(qi) * n_head * head;
    const float* qh = q + tok + static_cast<size_t>(h) * head;
    float* sc = scores + static_cast<size_t>(qi) * n_head * ctx +
                static_cast<size_t>(h) * ctx;
    __shared__ float red[256];
    // q округляется один раз на голову, а не pos раз внутри цикла по позициям.
    __shared__ float qr[256];
    for (uint32_t i = t; i < head; i += blockDim.x) qr[i] = d_round_f16(qh[i]);
    __syncthreads();

    float lmax = -INFINITY;
    for (uint32_t j = t; j <= pos; j += blockDim.x) {
        const uint16_t* kp = kc + (static_cast<size_t>(kh) * cap + j) * head;
        float acc = 0.0f;
        for (uint32_t i = 0; i < head; ++i) {
            acc += qr[i] * __half2float(__ushort_as_half(kp[i]));
        }
        sc[j] = acc * (1.0f / sqrtf(static_cast<float>(head)));
        lmax = fmaxf(lmax, sc[j]);
    }
    red[t] = lmax;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) red[t] = fmaxf(red[t], red[t + stride]);
        __syncthreads();
    }
    const float mx = red[0];
    float lsum = 0.0f;
    for (uint32_t j = t; j <= pos; j += blockDim.x) {
        sc[j] = expf(sc[j] - mx);
        lsum += sc[j];
    }
    red[t] = lsum;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) red[t] += red[t + stride];
        __syncthreads();
    }
    const float sum = red[0];
    for (uint32_t i = t; i < head; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t j = 0; j <= pos; ++j) {
            acc += sc[j] *
                   __half2float(__ushort_as_half(vc[(static_cast<size_t>(kh) * cap + j) * head + i]));
        }
        const float g = 1.0f / (1.0f + expf(-gate[tok + static_cast<size_t>(h) * head + i]));
        out[tok + static_cast<size_t>(h) * head + i] = acc * (1.0f / sum) * g;
    }
}

}  // namespace

bool rms_norm_heads_cuda(float* d_x, uint32_t heads, uint32_t s, const float* d_weight,
                         float eps) {
    if (!d_x || !d_weight || heads == 0 || s == 0) return false;
    rms_heads_kernel<<<heads, 256, 0, rt_stream()>>>(d_x, heads, s, d_weight, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool rope_cuda(float* d_x, uint32_t heads, uint32_t head_dim, uint32_t n_rot,
               const uint32_t* d_pos, float base) {
    if (!d_x || !d_pos || heads == 0 || head_dim == 0 || n_rot == 0 || n_rot > head_dim) {
        return false;
    }
    rope_kernel<<<(heads + 63) / 64, 64, 0, rt_stream()>>>(d_x, heads, head_dim, n_rot, d_pos,
                                                          base);
    return cudaGetLastError() == cudaSuccess;
}

bool kv_store_cuda(const float* d_k, const float* d_v, uint32_t n_kv, uint32_t head,
                   uint16_t* d_kcache, uint16_t* d_vcache, const uint32_t* d_pos, uint32_t cap) {
    if (!d_k || !d_v || !d_kcache || !d_vcache || !d_pos || n_kv == 0 || head == 0) {
        return false;
    }
    const uint32_t total = n_kv * head;
    kv_store_kernel<<<(total + 255) / 256, 256, 0, rt_stream()>>>(d_k, d_v, n_kv, head, d_kcache,
                                                                 d_vcache, d_pos, cap);
    return cudaGetLastError() == cudaSuccess;
}

bool split_qgate_cuda(const float* d_qg, uint32_t n_head, uint32_t head, float* d_q, float* d_gate) {
    if (!d_qg || !d_q || !d_gate || n_head == 0 || head == 0) return false;
    const uint32_t total = n_head * head;
    split_qg_kernel<<<(total + 255) / 256, 256, 0, rt_stream()>>>(d_qg, n_head, head, d_q, d_gate);
    return cudaGetLastError() == cudaSuccess;
}

bool attention_cuda(const float* d_q, const uint16_t* d_kcache, const uint16_t* d_vcache,
                    uint32_t n_head, uint32_t n_kv, uint32_t head, const uint32_t* d_pos,
                    uint32_t cap, uint32_t ctx, const float* d_gate, float* d_out, float* d_scores) {
    if (!d_q || !d_kcache || !d_vcache || !d_gate || !d_out || !d_scores || !d_pos || n_head == 0 ||
        n_kv == 0 || head == 0 || n_head % n_kv != 0 || head > 256) {
        return false;
    }
    attention_kernel<<<dim3(n_head, 1), 256, 0, rt_stream()>>>(
        d_q, d_kcache, d_vcache, n_head, n_kv, head, d_pos, 0, cap, ctx, d_gate, d_out, d_scores);
    return cudaGetLastError() == cudaSuccess;
}

bool attention_batch_cuda(const float* d_q, const uint16_t* d_kcache, const uint16_t* d_vcache,
                          uint32_t n_head, uint32_t n_kv, uint32_t head, uint32_t pos0,
                          uint32_t n_q, uint32_t cap, uint32_t ctx, const float* d_gate,
                          float* d_out, float* d_scores) {
    if (!d_q || !d_kcache || !d_vcache || !d_gate || !d_out || !d_scores || n_head == 0 ||
        n_kv == 0 || head == 0 || n_q == 0 || n_head % n_kv != 0 || head > 256) {
        return false;
    }
    attention_kernel<<<dim3(n_head, n_q), 256, 0, rt_stream()>>>(
        d_q, d_kcache, d_vcache, n_head, n_kv, head, nullptr, pos0, cap, ctx, d_gate, d_out,
        d_scores);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace vela::rt

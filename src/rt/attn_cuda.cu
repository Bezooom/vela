// M4c: attention-ядра GPU. Семантика повторяет host layer.cpp: RMS по головам,
// RoPE (NEOX-пары), KV с округлением к f16, softmax и гейт sigmoid.
#include <rt/attn_cuda.hpp>
#include <rt/stream.hpp>

#include <cuda_fp16.h>
#include <mma.h>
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
    const size_t off = (static_cast<size_t>(pos) * n_kv + h) * head + i;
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
    const uint32_t pos = d_pos ? d_pos[qi] : pos0 + qi;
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
        const uint16_t* kp = kc + (static_cast<size_t>(j) * n_kv + kh) * head;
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
    // Барьер до переиспользования red: иначе быстрый варп затрёт red[0] раньше,
    // чем медленный прочитает mx, и softmax станет недетерминированным.
    __syncthreads();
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
                   __half2float(__ushort_as_half(vc[(static_cast<size_t>(j) * n_kv + kh) * head + i]));
        }
        const float g = 1.0f / (1.0f + expf(-gate[tok + static_cast<size_t>(h) * head + i]));
        out[tok + static_cast<size_t>(h) * head + i] = acc * (1.0f / sum) * g;
    }
}


// Split-K decode: одна query делится на несколько CTA по страйпам ключей.
// Частичный CTA считает локальный max/sum и числитель по своей полосе; merge
// пересчитывает вклады от глобального max. Порядок суммирования отличается от
// одноблочного ядра; приёмка - greedy-токены не меняются.
__global__ void attention_split_kernel(const float* q, const uint16_t* kc, const uint16_t* vc,
                                       uint32_t n_head, uint32_t n_kv, uint32_t head,
                                       const uint32_t* d_pos, uint32_t cap, uint32_t ctx,
                                       float* scores, float* num_all, float* max_all,
                                       float* sum_all) {
    const uint32_t pos = d_pos ? d_pos[0] : 0;
    const uint32_t h = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t splits = gridDim.y;
    const uint32_t t = threadIdx.x;
    const uint32_t group = n_head / n_kv;
    const uint32_t kh = h / group;
    const float* qh = q + static_cast<uint64_t>(h) * head;
    // Полосы [start,end) дизъюнктны, поэтому все split-блоки головы пишут в один
    // scores[h][ctx]; отдельный буфер на split не нужен.
    float* sc = scores + static_cast<uint64_t>(h) * ctx;
    __shared__ float red[256];
    __shared__ float qr[256];
    for (uint32_t i = t; i < head; i += blockDim.x) qr[i] = d_round_f16(qh[i]);
    __syncthreads();
    const uint64_t n = static_cast<uint64_t>(pos) + 1;
    const uint32_t start = static_cast<uint32_t>(n * sp / splits);
    const uint32_t end = static_cast<uint32_t>(n * (sp + 1) / splits);
    const float scale = 1.0f / sqrtf(static_cast<float>(head));
    const uint32_t warp = t >> 5;
    const uint32_t lane = t & 31u;
    const uint32_t nwarp = blockDim.x / 32u;
    float lmax = -INFINITY;
    float mx = 0.0f;
    // Score: warp на ключ, lane читает 8 половин через uint4; ключи идут с шагом
    // nwarp, поэтому соседние lane читают соседние half, а не разные ключи.
    if (head % 8u == 0u) {
        for (uint32_t j = start + warp; j < end; j += nwarp) {
            const uint16_t* kp = kc + (static_cast<uint64_t>(j) * n_kv + kh) * head;
            float acc = 0.0f;
            for (uint32_t base = lane * 8u; base < head; base += 32u * 8u) {
                const uint4 v = *reinterpret_cast<const uint4*>(kp + base);
                const uint16_t* hp = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
                for (uint32_t m = 0; m < 8; ++m) acc += qr[base + m] * d_f16_to_f32(hp[m]);
            }
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                sc[j] = acc * scale;
                lmax = fmaxf(lmax, sc[j]);
            }
        }
    } else {
        for (uint32_t j = start + t; j < end; j += blockDim.x) {
            const uint16_t* kp = kc + (static_cast<uint64_t>(j) * n_kv + kh) * head;
            float acc = 0.0f;
            for (uint32_t i = 0; i < head; ++i) acc += qr[i] * d_f16_to_f32(kp[i]);
            sc[j] = acc * scale;
            lmax = fmaxf(lmax, sc[j]);
        }
    }
    if (head % 8u == 0u) {
        if (lane == 0) red[warp] = lmax;
        __syncthreads();
        if (t == 0) {
            float m = -INFINITY;
            for (uint32_t w = 0; w < nwarp; ++w) m = fmaxf(m, red[w]);
            red[0] = m;
        }
        __syncthreads();
        mx = red[0];
        __syncthreads();
        float lsum = 0.0f;
        for (uint32_t j = start + warp; j < end; j += nwarp) {
            if (lane == 0) {
                const float e = expf(sc[j] - mx);
                sc[j] = e;
                lsum += e;
            }
        }
        if (lane == 0) red[warp] = lsum;
        __syncthreads();
        if (t == 0) {
            float sm = 0.0f;
            for (uint32_t w = 0; w < nwarp; ++w) sm += red[w];
            red[0] = sm;
        }
        __syncthreads();
    } else {
    red[t] = lmax;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) red[t] = fmaxf(red[t], red[t + stride]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float lsum = 0.0f;
    for (uint32_t j = start + t; j < end; j += blockDim.x) {
        sc[j] = expf(sc[j] - mx);
        lsum += sc[j];
    }
    red[t] = lsum;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) red[t] += red[t + stride];
        __syncthreads();
    }
    }
    float* num = num_all + (static_cast<uint64_t>(sp) * n_head + h) * head;
    for (uint32_t i = t; i < head; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t j = start; j < end; ++j) {
            const uint64_t off = (static_cast<uint64_t>(j) * n_kv + kh) * head + i;
            acc += sc[j] * d_f16_to_f32(vc[off]);
        }
        num[i] = acc;
    }
    if (t == 0) {
        max_all[static_cast<uint64_t>(sp) * n_head + h] = mx;
        sum_all[static_cast<uint64_t>(sp) * n_head + h] = red[0];
    }
}

// Merge полос: out_i = sum_sp e^{mx_sp-gmax} num_sp,i / sum_sp e^{mx_sp-gmax} sum_sp,
// затем sigmoid gate. Редукции по splits в shared.
__global__ void attention_merge_kernel(const float* num_all, const float* max_all,
                                       const float* sum_all, uint32_t n_head, uint32_t head,
                                       uint32_t splits, const float* gate, float* out) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = threadIdx.x;
    __shared__ float red[256];
    float lm = -INFINITY;
    for (uint32_t sp = t; sp < splits; sp += blockDim.x) {
        lm = fmaxf(lm, max_all[static_cast<uint64_t>(sp) * n_head + h]);
    }
    red[t] = lm;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) red[t] = fmaxf(red[t], red[t + stride]);
        __syncthreads();
    }
    const float gmax = red[0];
    __syncthreads();
    float ls = 0.0f;
    for (uint32_t sp = t; sp < splits; sp += blockDim.x) {
        ls += expf(max_all[static_cast<uint64_t>(sp) * n_head + h] - gmax) *
              sum_all[static_cast<uint64_t>(sp) * n_head + h];
    }
    red[t] = ls;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) red[t] += red[t + stride];
        __syncthreads();
    }
    const float denom = red[0];
    for (uint32_t i = t; i < head; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t sp = 0; sp < splits; ++sp) {
            const float w = expf(max_all[static_cast<uint64_t>(sp) * n_head + h] - gmax);
            acc += w * num_all[(static_cast<uint64_t>(sp) * n_head + h) * head + i];
        }
        const float g = 1.0f / (1.0f + expf(-gate[static_cast<uint64_t>(h) * head + i]));
        out[static_cast<uint64_t>(h) * head + i] = acc * (1.0f / denom) * g;
    }
}

// Prefill-внимание: 16 запросов чанка делят плитки K/V, ключи разрезаны на
// 8 полос (блок на голову и полосу). Частичный блок считает online-softmax
// своей полосы и числитель; merge пересчитывает вклады от глобального max.
constexpr uint32_t kTileQ = 16;
constexpr uint32_t kTileK = 32;
// Q (16*head half) + K (32*head half) + ws + sc (16x32 float) + rmx/rsm/fac.
// Score считается тензорными ядрами, поэтому Q и K лежат в f16 без конверсии.
constexpr uint32_t kTileSharedMax = (kTileQ + kTileK) * 256u * 2 + kTileQ * kTileK * 2 +
                                    4u * kTileQ * kTileK * 4 + 3u * kTileQ * 4;

template <bool QuantKV>
__global__ void attention_tile_split_kernel(const float* q, const uint16_t* kc,
                                            const uint16_t* vc, const uint8_t* qc,
                                            uint32_t qstride, uint32_t n_head, uint32_t n_kv,
                                            uint32_t head, uint32_t pos0, const uint32_t* d_pos,
                                            uint32_t n_q, uint32_t cap, float* num_all,
                                            float* max_all, float* sum_all, float* sc_all,
                                            uint32_t stripe_cap) {
    extern __shared__ __align__(32) unsigned char smem[];
    half* qhs = reinterpret_cast<half*>(smem);
    half* khs = qhs + kTileQ * head;              // K, затем V на той же памяти
    half* wf16 = khs + kTileK * head;             // веса softmax для wmma
    float* psc = reinterpret_cast<float*>(wf16 + kTileQ * kTileK);
    float* rmx = psc + 4u * kTileQ * kTileK;
    float* rsm = rmx + kTileQ;
    const uint32_t h = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t splits = gridDim.y;
    const uint32_t t = threadIdx.x;
    const uint32_t group = n_head / n_kv;
    const uint32_t kh = h / group;
    const uint32_t qi = t >> 5;
    const uint32_t kj = t & 31u;
    const uint32_t warp = t >> 5;
    const uint32_t colspan = warp * 16u;
    for (uint32_t a = 0; a < n_q; ++a) {
        const float* qsrc = q + static_cast<uint64_t>(a) * n_head * head +
                            static_cast<uint64_t>(h) * head;
        half* qd = qhs + a * head;
        for (uint32_t i = t; i < head; i += blockDim.x) qd[i] = __float2half(qsrc[i]);
    }
    if (t < n_q) {
        rmx[t] = -INFINITY;
        rsm[t] = 0.0f;
    }
    __syncthreads();
    const uint32_t pos_last = d_pos ? d_pos[n_q - 1] : pos0 + n_q - 1;
    const uint32_t qpos = (qi < n_q && d_pos) ? d_pos[qi] : pos0 + qi;
    const uint64_t nkeys = static_cast<uint64_t>(pos_last) + 1;
    const uint64_t start = nkeys * sp / splits;
    const uint64_t end = nkeys * (sp + 1) / splits;
    const float scale = 1.0f / sqrtf(static_cast<float>(head));
    const uint32_t kstep = head / 4u;
    // Проход 1: только max/sum полосы. Score - wmma, k делится на 4 части.
    for (uint64_t t0 = start; t0 < end; t0 += kTileK) {
        for (uint32_t e = t; e < kTileK * head; e += blockDim.x) {
            const uint32_t kk = e / head;
            const uint32_t i = e % head;
            const uint32_t kp = static_cast<uint32_t>(t0 + kk);
            if (kp <= pos_last && kp < cap && static_cast<uint64_t>(kp) < end) {
                if (QuantKV) {
                    const uint8_t* ep = qc + (static_cast<uint64_t>(kp) * n_kv + kh) * qstride;
                    const float ks = *reinterpret_cast<const float*>(ep);
                    khs[kk * head + i] = __float2half(
                        static_cast<float>(reinterpret_cast<const int8_t*>(ep + 8)[i]) * ks);
                } else {
                    khs[kk * head + i] = __ushort_as_half(
                        kc[(static_cast<uint64_t>(kp) * n_kv + kh) * head + i]);
                }
            } else {
                khs[kk * head + i] = __ushort_as_half(0);
            }
        }
        __syncthreads();
        if (t < 256) {
            const uint32_t kp0 = (warp & 1u) * 16u;
            const uint32_t kpart = warp >> 1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                                   nvcuda::wmma::row_major>
                fa;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                                   nvcuda::wmma::col_major>
                fb;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc;
            nvcuda::wmma::fill_fragment(fc, 0.0f);
            for (uint32_t k0 = kpart * kstep; k0 < (kpart + 1) * kstep; k0 += 16) {
                nvcuda::wmma::load_matrix_sync(fa, qhs + k0, head);
                nvcuda::wmma::load_matrix_sync(fb, khs + kp0 * head + k0, head);
                nvcuda::wmma::mma_sync(fc, fa, fb, fc);
            }
            nvcuda::wmma::store_matrix_sync(psc + kpart * kTileQ * kTileK + kp0, fc, kTileK,
                                            nvcuda::wmma::mem_row_major);
        }
        __syncthreads();
        float sval = -INFINITY;
        if (qi < n_q) {
            const uint32_t kp = static_cast<uint32_t>(t0 + kj);
            if (kp <= qpos && kp < cap && static_cast<uint64_t>(kp) < end) {
                float d = psc[qi * kTileK + kj];
                d += psc[kTileQ * kTileK + qi * kTileK + kj];
                d += psc[2u * kTileQ * kTileK + qi * kTileK + kj];
                d += psc[3u * kTileQ * kTileK + qi * kTileK + kj];
                sval = d * scale;
            }
        }
        if (qi < n_q && sval != -INFINITY)
            sc_all[((static_cast<uint64_t>(sp) * kTileQ + qi) * n_head + h) * stripe_cap +
                   (t0 - start + kj)] = sval;
        float m = sval;
        for (uint32_t off = 16; off > 0; off >>= 1)
            m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        m = __shfl_sync(0xffffffffu, m, 0);
        if ((t & 31u) == 0 && qi < n_q) {
            const float old = rmx[qi];
            const float nm = fmaxf(old, m);
            const float f = (nm == old) ? 1.0f : ((old == -INFINITY) ? 0.0f : expf(old - nm));
            rmx[qi] = nm;
            rsm[qi] *= f;
        }
        __syncthreads();
        float wsum = 0.0f;
        if (qi < n_q && sval != -INFINITY) wsum = expf(sval - rmx[qi]);
        for (uint32_t off = 16; off > 0; off >>= 1)
            wsum += __shfl_down_sync(0xffffffffu, wsum, off);
        wsum = __shfl_sync(0xffffffffu, wsum, 0);
        if ((t & 31u) == 0 && qi < n_q) rsm[qi] += wsum;
        __syncthreads();
    }
    if (t == 0) {
        for (uint32_t a = 0; a < n_q; ++a) {
            max_all[(static_cast<uint64_t>(sp) * kTileQ + a) * n_head + h] = rmx[a];
            sum_all[(static_cast<uint64_t>(sp) * kTileQ + a) * n_head + h] = rsm[a];
        }
    }
    __syncthreads();
    // Проход 2: веса от финального max полосы и numerator на wmma; K и V идут
    // через одну буферную память, аккумулятор warp живёт между плитками.
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> facc;
    nvcuda::wmma::fill_fragment(facc, 0.0f);
    for (uint64_t t0 = start; t0 < end; t0 += kTileK) {
        float sval = -INFINITY;
        if (qi < n_q) {
            const uint32_t kp = static_cast<uint32_t>(t0 + kj);
            if (kp <= qpos && kp < cap && static_cast<uint64_t>(kp) < end)
                sval = sc_all[((static_cast<uint64_t>(sp) * kTileQ + qi) * n_head + h) * stripe_cap +
                              (t0 - start + kj)];
        }
        float w = 0.0f;
        if (qi < n_q && sval != -INFINITY) w = expf(sval - rmx[qi]);
        if (qi < n_q) wf16[qi * kTileK + kj] = __float2half(w);
        __syncthreads();
        for (uint32_t e = t; e < kTileK * head; e += blockDim.x) {
            const uint32_t kk = e / head;
            const uint32_t i = e % head;
            const uint32_t kp = static_cast<uint32_t>(t0 + kk);
            if (kp <= pos_last && kp < cap && static_cast<uint64_t>(kp) < end) {
                if (QuantKV) {
                    const uint8_t* ep = qc + (static_cast<uint64_t>(kp) * n_kv + kh) * qstride;
                    const float vs = *reinterpret_cast<const float*>(ep + 4);
                    const uint8_t b = ep[8 + head + (i >> 1)];
                    const int nib = (b >> (4 * (i & 1))) & 0xF;
                    khs[kk * head + i] = __float2half(static_cast<float>((nib ^ 8) - 8) * vs);
                } else {
                    khs[kk * head + i] = __ushort_as_half(
                        vc[(static_cast<uint64_t>(kp) * n_kv + kh) * head + i]);
                }
            } else {
                khs[kk * head + i] = __ushort_as_half(0);
            }
        }
        __syncthreads();
        if (colspan < head) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                                   nvcuda::wmma::row_major>
                fa;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                                   nvcuda::wmma::row_major>
                fb;
            for (uint32_t ks = 0; ks < kTileK; ks += 16) {
                nvcuda::wmma::load_matrix_sync(fa, wf16 + ks, kTileK);
                nvcuda::wmma::load_matrix_sync(fb, khs + ks * head + colspan, head);
                nvcuda::wmma::mma_sync(facc, fa, fb, facc);
            }
        }
        __syncthreads();
    }
    if (colspan < head) {
        nvcuda::wmma::store_matrix_sync(
            num_all + (static_cast<uint64_t>(sp) * kTileQ * n_head + h) * head + colspan, facc,
            n_head * head, nvcuda::wmma::mem_row_major);
    }
}

__global__ void attention_tile_merge_kernel(const float* num_all, const float* max_all,
                                            const float* sum_all, uint32_t n_head, uint32_t head,
                                            uint32_t n_q, uint32_t splits, const float* gate,
                                            float* out) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = threadIdx.x;
    __shared__ float red[256];
    for (uint32_t a = 0; a < n_q; ++a) {
        float lm = -INFINITY;
        for (uint32_t sp = t; sp < splits; sp += blockDim.x)
            lm = fmaxf(lm, max_all[(static_cast<uint64_t>(sp) * kTileQ + a) * n_head + h]);
        red[t] = lm;
        __syncthreads();
        for (uint32_t off = blockDim.x / 2; off > 0; off >>= 1) {
            if (t < off) red[t] = fmaxf(red[t], red[t + off]);
            __syncthreads();
        }
        const float gmax = red[0];
        __syncthreads();
        float ls = 0.0f;
        for (uint32_t sp = t; sp < splits; sp += blockDim.x)
            ls += expf(max_all[(static_cast<uint64_t>(sp) * kTileQ + a) * n_head + h] - gmax) *
                  sum_all[(static_cast<uint64_t>(sp) * kTileQ + a) * n_head + h];
        red[t] = ls;
        __syncthreads();
        for (uint32_t off = blockDim.x / 2; off > 0; off >>= 1) {
            if (t < off) red[t] += red[t + off];
            __syncthreads();
        }
        const float denom = red[0];
        if (t < head) {
            float acc = 0.0f;
            for (uint32_t sp = 0; sp < splits; ++sp) {
                const float w =
                    expf(max_all[(static_cast<uint64_t>(sp) * kTileQ + a) * n_head + h] - gmax);
                acc += w * num_all[((static_cast<uint64_t>(sp) * kTileQ + a) * n_head + h) * head + t];
            }
            const float g =
                1.0f / (1.0f + expf(-gate[(static_cast<uint64_t>(a) * n_head + h) * head + t]));
            out[(static_cast<uint64_t>(a) * n_head + h) * head + t] = acc * (1.0f / denom) * g;
        }
        __syncthreads();
    }
}

// K8/V4: int8-ключи и int4-значения с пер-головными scale. Раскладка записи:
// [0..3] kscale, [4..7] vscale, [8..8+head) k int8, [8+head..8+head+head/2) v nibbles.
__device__ __forceinline__ int q_round(float x, float scale, int lo, int hi) {
    const float r = x / scale;
    int v = static_cast<int>(__float2int_rn(r));
    return max(lo, min(hi, v));
}

__global__ void kv_store_q_kernel(const float* k, const float* v, uint32_t n_kv, uint32_t head,
                                  uint8_t* cache, uint32_t stride, const uint32_t* d_pos,
                                  uint32_t cap) {
    const uint32_t h = blockIdx.x;
    const uint32_t i = threadIdx.x;
    const uint32_t T = blockDim.x;
    const uint32_t pos = *d_pos;
    __shared__ float red[256];
    __shared__ int8_t vq[256];
    float kk = 0.0f, vv = 0.0f;
    if (i < head) {
        kk = d_round_f16(k[static_cast<size_t>(h) * head + i]);
        vv = d_round_f16(v[static_cast<size_t>(h) * head + i]);
    }
    red[i] = fabsf(kk);
    __syncthreads();
    for (uint32_t off = T / 2; off > 0; off >>= 1) {
        if (i < off) red[i] = fmaxf(red[i], red[i + off]);
        __syncthreads();
    }
    const float max_k = red[0];
    __syncthreads();
    red[i] = fabsf(vv);
    __syncthreads();
    for (uint32_t off = T / 2; off > 0; off >>= 1) {
        if (i < off) red[i] = fmaxf(red[i], red[i + off]);
        __syncthreads();
    }
    const float max_v = red[0];
    const float ks = max_k > 0.0f ? max_k / 127.0f : 1.0f;
    const float vs = max_v > 0.0f ? max_v / 7.0f : 1.0f;
    uint8_t* e = cache + (static_cast<size_t>(pos) * n_kv + h) * stride;
    if (i < head) {
        reinterpret_cast<int8_t*>(e + 8)[i] = static_cast<int8_t>(q_round(kk, ks, -127, 127));
        vq[i] = static_cast<int8_t>(q_round(vv, vs, -7, 7));
    }
    __syncthreads();
    if (i == 0) {
        *reinterpret_cast<float*>(e) = ks;
        *reinterpret_cast<float*>(e + 4) = vs;
    }
    if (i < (head + 1) / 2) {
        const int8_t a = vq[2 * i];
        const int8_t b = 2 * i + 1 < head ? vq[2 * i + 1] : 0;
        e[8 + head + i] = static_cast<uint8_t>((a & 0xF) | ((b & 0xF) << 4));
    }
}

__global__ void attention_q_kernel(const float* q, const uint8_t* cache, uint32_t n_head,
                                   uint32_t n_kv, uint32_t head, uint32_t stride,
                                   const uint32_t* d_pos, uint32_t pos0, uint32_t cap,
                                   uint32_t ctx, const float* gate, float* out, float* scores) {
    const uint32_t h = blockIdx.x;
    const uint32_t qi = blockIdx.y;
    const uint32_t pos = d_pos ? d_pos[qi] : pos0 + qi;
    const uint32_t t = threadIdx.x;
    const uint32_t group = n_head / n_kv;
    const uint32_t kh = h / group;
    const size_t tok = static_cast<size_t>(qi) * n_head * head;
    const float* qh = q + tok + static_cast<size_t>(h) * head;
    float* sc = scores + static_cast<size_t>(qi) * n_head * ctx + static_cast<size_t>(h) * ctx;
    __shared__ float red[256];
    __shared__ float qr[256];
    for (uint32_t i = t; i < head; i += blockDim.x) qr[i] = d_round_f16(qh[i]);
    __syncthreads();

    float lmax = -INFINITY;
    for (uint32_t j = t; j <= pos; j += blockDim.x) {
        const uint8_t* ep = cache + (static_cast<size_t>(j) * n_kv + kh) * stride;
        const int8_t* kp = reinterpret_cast<const int8_t*>(ep + 8);
        const float ks = *reinterpret_cast<const float*>(ep);
        float acc = 0.0f;
        for (uint32_t i = 0; i < head; ++i) acc += qr[i] * (static_cast<float>(kp[i]) * ks);
        sc[j] = acc * (1.0f / sqrtf(static_cast<float>(head)));
        lmax = fmaxf(lmax, sc[j]);
    }
    red[t] = lmax;
    __syncthreads();
    for (uint32_t off = blockDim.x / 2; off > 0; off >>= 1) {
        if (t < off) red[t] = fmaxf(red[t], red[t + off]);
        __syncthreads();
    }
    const float mx = red[0];
    // Барьер до переиспользования red: иначе быстрый варп затрёт red[0] раньше,
    // чем медленный прочитает mx, и softmax станет недетерминированным.
    __syncthreads();
    float lsum = 0.0f;
    for (uint32_t j = t; j <= pos; j += blockDim.x) {
        sc[j] = expf(sc[j] - mx);
        lsum += sc[j];
    }
    red[t] = lsum;
    __syncthreads();
    for (uint32_t off = blockDim.x / 2; off > 0; off >>= 1) {
        if (t < off) red[t] += red[t + off];
        __syncthreads();
    }
    const float sum = red[0];
    for (uint32_t i = t; i < head; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t j = 0; j <= pos; ++j) {
            const uint8_t* ep = cache + (static_cast<size_t>(j) * n_kv + kh) * stride;
            const float vs = *reinterpret_cast<const float*>(ep + 4);
            const uint8_t b = ep[8 + head + (i >> 1)];
            const int nib = (b >> (4 * (i & 1))) & 0xF;
            const int val = (nib ^ 8) - 8;
            acc += sc[j] * (static_cast<float>(val) * vs);
        }
        const float g = 1.0f / (1.0f + expf(-gate[tok + static_cast<size_t>(h) * head + i]));
        out[tok + static_cast<size_t>(h) * head + i] = acc * (1.0f / sum) * g;
    }
}

// --- Срез 5: батч независимых последовательностей. blockIdx.y = b. --------------
__global__ void rms_heads_batch_kernel(float* x, uint32_t heads, uint32_t s, const float* w,
                                       float eps, size_t stride) {
    const uint32_t h = blockIdx.x;
    if (h >= heads) return;
    float* p = x + static_cast<size_t>(blockIdx.y) * stride + static_cast<size_t>(h) * s;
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

__global__ void rope_batch_kernel(float* x, uint32_t heads, uint32_t head_dim, uint32_t n_rot,
                                  const uint32_t* d_pos, float base, size_t stride) {
    const uint32_t b = blockIdx.y;
    const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= heads) return;
    const uint32_t pos = d_pos[b];
    float* p = x + static_cast<size_t>(b) * stride + static_cast<size_t>(h) * head_dim;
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

__global__ void split_qg_batch_kernel(const float* qg, uint32_t n_head, uint32_t head, float* q,
                                      float* gate) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n_head * head;
    if (idx >= total) return;
    const uint32_t h = idx / head;
    const uint32_t i = idx % head;
    const size_t dst = static_cast<size_t>(blockIdx.y) * total + idx;
    const size_t src = static_cast<size_t>(blockIdx.y) * n_head * 2 * head +
                       static_cast<size_t>(h) * 2 * head;
    q[dst] = qg[src + i];
    gate[dst] = qg[src + head + i];
}

__global__ void kv_store_batch_kernel(const float* k, const float* v, uint32_t n_kv,
                                      uint32_t head, uint16_t* kc, uint16_t* vc,
                                      uint64_t kv_elems, const uint32_t* d_pos, uint32_t cap, uint32_t active_mask) {
    if (!(active_mask & (1u << blockIdx.y))) return;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_kv * head) return;
    const uint32_t b = blockIdx.y;
    const uint32_t pos = d_pos[b];
    const uint32_t h = idx / head;
    const uint32_t i = idx % head;
    const size_t src = static_cast<size_t>(b) * n_kv * head + idx;
    const size_t block = static_cast<size_t>(b) * kv_elems;
    const size_t off = block + (static_cast<size_t>(pos) * n_kv + h) * head + i;
    kc[off] = d_f32_to_f16(k[src]);
    vc[off] = d_f32_to_f16(v[src]);
}

__global__ void kv_store_q_batch_kernel(const float* k, const float* v, uint32_t n_kv,
                                        uint32_t head, uint8_t* cache, uint32_t stride,
                                        uint64_t kvq_bytes, const uint32_t* d_pos, uint32_t cap, uint32_t active_mask) {
    if (!(active_mask & (1u << blockIdx.y))) return;
    const uint32_t h = blockIdx.x;
    const uint32_t i = threadIdx.x;
    const uint32_t T = blockDim.x;
    const uint32_t b = blockIdx.y;
    const uint32_t pos = d_pos[b];
    const size_t src = static_cast<size_t>(b) * n_kv * head + static_cast<size_t>(h) * head;
    __shared__ float red[256];
    __shared__ int8_t vq[256];
    float kk = 0.0f, vv = 0.0f;
    if (i < head) {
        kk = d_round_f16(k[src + i]);
        vv = d_round_f16(v[src + i]);
    }
    red[i] = fabsf(kk);
    __syncthreads();
    for (uint32_t off = T / 2; off > 0; off >>= 1) {
        if (i < off) red[i] = fmaxf(red[i], red[i + off]);
        __syncthreads();
    }
    const float max_k = red[0];
    __syncthreads();
    red[i] = fabsf(vv);
    __syncthreads();
    for (uint32_t off = T / 2; off > 0; off >>= 1) {
        if (i < off) red[i] = fmaxf(red[i], red[i + off]);
        __syncthreads();
    }
    const float max_v = red[0];
    const float ks = max_k > 0.0f ? max_k / 127.0f : 1.0f;
    const float vs = max_v > 0.0f ? max_v / 7.0f : 1.0f;
    uint8_t* e = cache + static_cast<size_t>(b) * kvq_bytes +
                 (static_cast<size_t>(pos) * n_kv + h) * stride;
    if (i < head) {
        reinterpret_cast<int8_t*>(e + 8)[i] = static_cast<int8_t>(q_round(kk, ks, -127, 127));
        vq[i] = static_cast<int8_t>(q_round(vv, vs, -7, 7));
    }
    __syncthreads();
    if (i == 0) {
        *reinterpret_cast<float*>(e) = ks;
        *reinterpret_cast<float*>(e + 4) = vs;
    }
    if (i < (head + 1) / 2) {
        const int8_t a = vq[2 * i];
        const int8_t c = 2 * i + 1 < head ? vq[2 * i + 1] : 0;
        e[8 + head + i] = static_cast<uint8_t>((a & 0xF) | ((c & 0xF) << 4));
    }
}

__global__ void attention_seq_kernel(const float* q, const uint16_t* kc, const uint16_t* vc,
                                     uint32_t n_head, uint32_t n_kv, uint32_t head,
                                     uint64_t kv_elems, const uint32_t* d_pos, uint32_t cap,
                                     uint32_t ctx, const float* gate, float* out, float* scores) {
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t pos = d_pos[b];
    const uint32_t t = threadIdx.x;
    const uint32_t group = n_head / n_kv;
    const uint32_t kh = h / group;
    const size_t tok = static_cast<size_t>(b) * n_head * head;
    const float* qh = q + tok + static_cast<size_t>(h) * head;
    float* sc = scores + static_cast<size_t>(b) * n_head * ctx + static_cast<size_t>(h) * ctx;
    kc += static_cast<size_t>(b) * kv_elems;
    vc += static_cast<size_t>(b) * kv_elems;
    __shared__ float red[256];
    __shared__ float qr[256];
    for (uint32_t i = t; i < head; i += blockDim.x) qr[i] = d_round_f16(qh[i]);
    __syncthreads();

    float lmax = -INFINITY;
    for (uint32_t j = t; j <= pos; j += blockDim.x) {
        const uint16_t* kp = kc + (static_cast<size_t>(j) * n_kv + kh) * head;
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
    __syncthreads();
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
            acc += sc[j] * __half2float(
                              __ushort_as_half(vc[(static_cast<size_t>(j) * n_kv + kh) * head + i]));
        }
        const float g = 1.0f / (1.0f + expf(-gate[tok + static_cast<size_t>(h) * head + i]));
        out[tok + static_cast<size_t>(h) * head + i] = acc * (1.0f / sum) * g;
    }
}

__global__ void attention_q_seq_kernel(const float* q, const uint8_t* cache, uint32_t n_head,
                                       uint32_t n_kv, uint32_t head, uint32_t stride,
                                       uint64_t kvq_bytes, const uint32_t* d_pos, uint32_t cap,
                                       uint32_t ctx, const float* gate, float* out,
                                       float* scores) {
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t pos = d_pos[b];
    const uint32_t t = threadIdx.x;
    const uint32_t group = n_head / n_kv;
    const uint32_t kh = h / group;
    const size_t tok = static_cast<size_t>(b) * n_head * head;
    const float* qh = q + tok + static_cast<size_t>(h) * head;
    float* sc = scores + static_cast<size_t>(b) * n_head * ctx + static_cast<size_t>(h) * ctx;
    cache += static_cast<size_t>(b) * kvq_bytes;
    __shared__ float red[256];
    __shared__ float qr[256];
    for (uint32_t i = t; i < head; i += blockDim.x) qr[i] = d_round_f16(qh[i]);
    __syncthreads();

    float lmax = -INFINITY;
    for (uint32_t j = t; j <= pos; j += blockDim.x) {
        const uint8_t* ep = cache + (static_cast<size_t>(j) * n_kv + kh) * stride;
        const int8_t* kp = reinterpret_cast<const int8_t*>(ep + 8);
        const float ks = *reinterpret_cast<const float*>(ep);
        float acc = 0.0f;
        for (uint32_t i = 0; i < head; ++i) acc += qr[i] * (static_cast<float>(kp[i]) * ks);
        sc[j] = acc * (1.0f / sqrtf(static_cast<float>(head)));
        lmax = fmaxf(lmax, sc[j]);
    }
    red[t] = lmax;
    __syncthreads();
    for (uint32_t off = blockDim.x / 2; off > 0; off >>= 1) {
        if (t < off) red[t] = fmaxf(red[t], red[t + off]);
        __syncthreads();
    }
    const float mx = red[0];
    __syncthreads();
    float lsum = 0.0f;
    for (uint32_t j = t; j <= pos; j += blockDim.x) {
        sc[j] = expf(sc[j] - mx);
        lsum += sc[j];
    }
    red[t] = lsum;
    __syncthreads();
    for (uint32_t off = blockDim.x / 2; off > 0; off >>= 1) {
        if (t < off) red[t] += red[t + off];
        __syncthreads();
    }
    const float sum = red[0];
    for (uint32_t i = t; i < head; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t j = 0; j <= pos; ++j) {
            const uint8_t* ep = cache + (static_cast<size_t>(j) * n_kv + kh) * stride;
            const float vs = *reinterpret_cast<const float*>(ep + 4);
            const uint8_t e = ep[8 + head + (i >> 1)];
            const int nib = (e >> (4 * (i & 1))) & 0xF;
            const int val = (nib ^ 8) - 8;
            acc += sc[j] * (static_cast<float>(val) * vs);
        }
        const float g = 1.0f / (1.0f + expf(-gate[tok + static_cast<size_t>(h) * head + i]));
        out[tok + static_cast<size_t>(h) * head + i] = acc * (1.0f / sum) * g;
    }
}

// Срез 5: обратная RMS для fused norm+fold. Один блок на токен, порядок суммы
// как у rms_heads_kernel (grid=1): float, шаг blockDim, дерево 256.
__global__ void rms_inv_batch_kernel(const float* x, uint32_t width, float eps, float* inv,
                                     size_t stride) {
    const uint32_t b = blockIdx.x;
    const float* p = x + static_cast<size_t>(b) * stride;
    const uint32_t t = threadIdx.x;
    const uint32_t T = blockDim.x;
    float ss = 0.0f;
    for (uint32_t i = t; i < width; i += T) ss += p[i] * p[i];
    __shared__ float red[256];
    red[t] = ss;
    __syncthreads();
    for (uint32_t off = T / 2; off > 0; off >>= 1) {
        if (t < off) red[t] += red[t + off];
        __syncthreads();
    }
    if (t == 0) inv[b] = 1.0f / sqrtf(red[0] / static_cast<float>(width) + eps);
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
                          const uint32_t* d_pos, uint32_t n_q, uint32_t cap, uint32_t ctx,
                          const float* d_gate, float* d_out, float* d_scores) {
    if (!d_q || !d_kcache || !d_vcache || !d_gate || !d_out || !d_scores || n_head == 0 ||
        n_kv == 0 || head == 0 || n_q == 0 || n_head % n_kv != 0 || head > 256) {
        return false;
    }
    attention_kernel<<<dim3(n_head, n_q), 256, 0, rt_stream()>>>(
        d_q, d_kcache, d_vcache, n_head, n_kv, head, d_pos, pos0, cap, ctx, d_gate, d_out,
        d_scores);
    return cudaGetLastError() == cudaSuccess;
}

// K8/V4 decode со сплитами: K читается warp-на-ключ (8 int8 на lane, uint2),
// V - nibble по измерениям головы. Переиспользует attention_merge_kernel.
__global__ void attention_split_q_kernel(const float* q, const uint8_t* cache, uint32_t n_head,
                                         uint32_t n_kv, uint32_t head, uint32_t stride,
                                         const uint32_t* d_pos, uint32_t cap, uint32_t ctx,
                                         float* scores, float* num_all, float* max_all,
                                         float* sum_all) {
    const uint32_t pos = d_pos ? d_pos[0] : 0;
    const uint32_t h = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t splits = gridDim.y;
    const uint32_t t = threadIdx.x;
    const uint32_t group = n_head / n_kv;
    const uint32_t kh = h / group;
    const float* qh = q + static_cast<uint64_t>(h) * head;
    float* sc = scores + static_cast<uint64_t>(h) * ctx;
    __shared__ float red[256];
    __shared__ float qr[256];
    for (uint32_t i = t; i < head; i += blockDim.x) qr[i] = d_round_f16(qh[i]);
    __syncthreads();
    const uint64_t n = static_cast<uint64_t>(pos) + 1;
    const uint32_t start = static_cast<uint32_t>(n * sp / splits);
    const uint32_t end = static_cast<uint32_t>(n * (sp + 1) / splits);
    const float scale = 1.0f / sqrtf(static_cast<float>(head));
    const uint32_t warp = t >> 5;
    const uint32_t lane = t & 31u;
    const uint32_t nwarp = blockDim.x / 32u;
    float lmax = -INFINITY;
    float mx = 0.0f;
    if (head % 8u == 0u && stride % 8u == 0u) {
        for (uint32_t j = start + warp; j < end; j += nwarp) {
            const uint8_t* ep = cache + (static_cast<uint64_t>(j) * n_kv + kh) * stride;
            const int8_t* kp = reinterpret_cast<const int8_t*>(ep + 8);
            const float ks = *reinterpret_cast<const float*>(ep);
            float acc = 0.0f;
            for (uint32_t base = lane * 8u; base < head; base += 32u * 8u) {
                const uint2 v = *reinterpret_cast<const uint2*>(kp + base);
                const int8_t* hp = reinterpret_cast<const int8_t*>(&v);
#pragma unroll
                for (uint32_t m = 0; m < 8; ++m)
                    acc += qr[base + m] * static_cast<float>(hp[m]);
            }
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                sc[j] = acc * ks * scale;
                lmax = fmaxf(lmax, sc[j]);
            }
        }
    } else {
        for (uint32_t j = start + t; j < end; j += blockDim.x) {
            const uint8_t* ep = cache + (static_cast<uint64_t>(j) * n_kv + kh) * stride;
            const int8_t* kp = reinterpret_cast<const int8_t*>(ep + 8);
            const float ks = *reinterpret_cast<const float*>(ep);
            float acc = 0.0f;
            for (uint32_t i = 0; i < head; ++i) acc += qr[i] * static_cast<float>(kp[i]);
            sc[j] = acc * ks * scale;
            lmax = fmaxf(lmax, sc[j]);
        }
    }
    if (head % 8u == 0u && stride % 8u == 0u) {
        if (lane == 0) red[warp] = lmax;
        __syncthreads();
        if (t == 0) {
            float m = -INFINITY;
            for (uint32_t w = 0; w < nwarp; ++w) m = fmaxf(m, red[w]);
            red[0] = m;
        }
        __syncthreads();
        mx = red[0];
        __syncthreads();
        float lsum = 0.0f;
        for (uint32_t j = start + warp; j < end; j += nwarp) {
            if (lane == 0) {
                const float e = expf(sc[j] - mx);
                sc[j] = e;
                lsum += e;
            }
        }
        if (lane == 0) red[warp] = lsum;
        __syncthreads();
        if (t == 0) {
            float sm = 0.0f;
            for (uint32_t w = 0; w < nwarp; ++w) sm += red[w];
            red[0] = sm;
        }
        __syncthreads();
    } else {
        red[t] = lmax;
        __syncthreads();
        for (uint32_t stride2 = blockDim.x / 2; stride2 > 0; stride2 >>= 1) {
            if (t < stride2) red[t] = fmaxf(red[t], red[t + stride2]);
            __syncthreads();
        }
        mx = red[0];
        __syncthreads();
        float lsum = 0.0f;
        for (uint32_t j = start + t; j < end; j += blockDim.x) {
            sc[j] = expf(sc[j] - mx);
            lsum += sc[j];
        }
        red[t] = lsum;
        __syncthreads();
        for (uint32_t stride2 = blockDim.x / 2; stride2 > 0; stride2 >>= 1) {
            if (t < stride2) red[t] += red[t + stride2];
            __syncthreads();
        }
    }
    float* num = num_all + (static_cast<uint64_t>(sp) * n_head + h) * head;
    for (uint32_t i = t; i < head; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t j = start; j < end; ++j) {
            const uint8_t* ep = cache + (static_cast<uint64_t>(j) * n_kv + kh) * stride;
            const float vs = *reinterpret_cast<const float*>(ep + 4);
            const uint8_t b = ep[8 + head + (i >> 1)];
            const int nib = (b >> (4 * (i & 1))) & 0xF;
            const int val = (nib ^ 8) - 8;
            acc += sc[j] * (static_cast<float>(val) * vs);
        }
        num[i] = acc;
    }
    if (t == 0) {
        max_all[static_cast<uint64_t>(sp) * n_head + h] = mx;
        sum_all[static_cast<uint64_t>(sp) * n_head + h] = red[0];
    }
}

bool attention_split_q_cuda(const float* d_q, const uint8_t* d_cache, uint32_t n_head,
                            uint32_t n_kv, uint32_t head, uint32_t stride, const uint32_t* d_pos,
                            uint32_t cap, uint32_t ctx, uint32_t splits, float* d_scores,
                            float* d_num, float* d_max, float* d_sum, const float* d_gate,
                            float* d_out) {
    if (!d_q || !d_cache || !d_gate || !d_out || !d_scores || !d_num || !d_max || !d_sum ||
        !d_pos || splits == 0 || n_head == 0 || n_kv == 0 || head == 0 || n_head % n_kv != 0 ||
        head > 256 || ctx == 0 || stride < 8 + head + (head + 1) / 2) {
        return false;
    }
    attention_split_q_kernel<<<dim3(n_head, splits), 256, 0, rt_stream()>>>(
        d_q, d_cache, n_head, n_kv, head, stride, d_pos, cap, ctx, d_scores, d_num, d_max, d_sum);
    if (cudaGetLastError() != cudaSuccess) return false;
    attention_merge_kernel<<<n_head, 256, 0, rt_stream()>>>(d_num, d_max, d_sum, n_head, head,
                                                            splits, d_gate, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool attention_split_cuda(const float* d_q, const uint16_t* d_kcache, const uint16_t* d_vcache,
                          uint32_t n_head, uint32_t n_kv, uint32_t head, const uint32_t* d_pos,
                          uint32_t cap, uint32_t ctx, uint32_t splits, float* d_scores,
                          float* d_num, float* d_max, float* d_sum, const float* d_gate,
                          float* d_out) {
    if (!d_q || !d_kcache || !d_vcache || !d_gate || !d_out || !d_scores || !d_num || !d_max ||
        !d_sum || !d_pos || splits == 0 || n_head == 0 || n_kv == 0 || head == 0 ||
        n_head % n_kv != 0 || head > 256 || ctx == 0) {
        return false;
    }
    attention_split_kernel<<<dim3(n_head, splits), 256, 0, rt_stream()>>>(
        d_q, d_kcache, d_vcache, n_head, n_kv, head, d_pos, cap, ctx, d_scores, d_num, d_max,
        d_sum);
    if (cudaGetLastError() != cudaSuccess) return false;
    attention_merge_kernel<<<n_head, 256, 0, rt_stream()>>>(d_num, d_max, d_sum, n_head, head,
                                                            splits, d_gate, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool attention_tile_cuda(const float* d_q, const uint16_t* d_kcache, const uint16_t* d_vcache,
                         const uint8_t* d_qcache, uint32_t qstride, uint32_t n_head,
                         uint32_t n_kv, uint32_t head, uint32_t pos0, const uint32_t* d_pos,
                         uint32_t n_q, uint32_t cap, uint32_t splits, float* d_num, float* d_max,
                         float* d_sum, float* d_scores, const float* d_gate, float* d_out) {
    if (!d_q || (!d_qcache && (!d_kcache || !d_vcache)) || !d_gate || !d_out || !d_pos ||
        !d_num || !d_max ||
        !d_sum || !d_scores || n_q == 0 || n_q > kTileQ || n_head == 0 || n_kv == 0 || head == 0 ||
        head > 256 || head % 64 != 0 || splits == 0 || splits > 32 ||
        n_head % n_kv != 0 || (d_qcache && qstride < 8 + head + (head + 1) / 2)) {
        return false;
    }
    // Атрибут shared памяти задаётся на устройство, не на процесс: PP=2
    // выставляет его отдельно для каждой карты.
    static uint64_t attr_devices = 0;
    static uint64_t attr_devices_q = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    uint64_t& mask = d_qcache ? attr_devices_q : attr_devices;
    if ((mask & (1ull << dev)) == 0) {
        if (cudaFuncSetAttribute(d_qcache ? attention_tile_split_kernel<true>
                                          : attention_tile_split_kernel<false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kTileSharedMax) != cudaSuccess) {
            return false;
        }
        mask |= (1ull << dev);
    }
    const uint32_t shared_bytes = (kTileQ + kTileK) * head * 2 + kTileQ * kTileK * 2 +
                                  4u * kTileQ * kTileK * 4 + 3u * kTileQ * 4;
    const uint32_t stripe_cap = cap / splits + 2;
    if (d_qcache) {
        attention_tile_split_kernel<true><<<dim3(n_head, splits), 512, shared_bytes,
                                           rt_stream()>>>(
            d_q, d_kcache, d_vcache, d_qcache, qstride, n_head, n_kv, head, pos0, d_pos, n_q, cap,
            d_num, d_max, d_sum, d_scores, stripe_cap);
    } else {
        attention_tile_split_kernel<false><<<dim3(n_head, splits), 512, shared_bytes,
                                            rt_stream()>>>(
            d_q, d_kcache, d_vcache, nullptr, 0, n_head, n_kv, head, pos0, d_pos, n_q, cap,
            d_num, d_max, d_sum, d_scores, stripe_cap);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    attention_tile_merge_kernel<<<n_head, 256, 0, rt_stream()>>>(
        d_num, d_max, d_sum, n_head, head, n_q, splits, d_gate, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool kv_store_q_cuda(const float* d_k, const float* d_v, uint32_t n_kv, uint32_t head,
                     uint8_t* d_cache, uint32_t stride, const uint32_t* d_pos, uint32_t cap) {
    if (!d_k || !d_v || !d_cache || !d_pos || n_kv == 0 || head == 0 || head > 256 ||
        stride < 8 + head + (head + 1) / 2) {
        return false;
    }
    kv_store_q_kernel<<<n_kv, 256, 0, rt_stream()>>>(d_k, d_v, n_kv, head, d_cache, stride, d_pos,
                                                     cap);
    return cudaGetLastError() == cudaSuccess;
}

bool attention_q_cuda(const float* d_q, const uint8_t* d_cache, uint32_t n_head, uint32_t n_kv,
                      uint32_t head, uint32_t stride, const uint32_t* d_pos, uint32_t cap,
                      uint32_t ctx, const float* d_gate, float* d_out, float* d_scores) {
    if (!d_q || !d_cache || !d_gate || !d_out || !d_scores || !d_pos || n_head == 0 || n_kv == 0 ||
        head == 0 || head > 256 || n_head % n_kv != 0 ||
        stride < 8 + head + (head + 1) / 2) {
        return false;
    }
    attention_q_kernel<<<dim3(n_head, 1), 256, 0, rt_stream()>>>(
        d_q, d_cache, n_head, n_kv, head, stride, d_pos, 0, cap, ctx, d_gate, d_out, d_scores);
    return cudaGetLastError() == cudaSuccess;
}

bool attention_q_batch_cuda(const float* d_q, const uint8_t* d_cache, uint32_t n_head,
                            uint32_t n_kv, uint32_t head, uint32_t stride, uint32_t pos0,
                            const uint32_t* d_pos, uint32_t n_q, uint32_t cap, uint32_t ctx,
                            const float* d_gate, float* d_out, float* d_scores) {
    if (!d_q || !d_cache || !d_gate || !d_out || !d_scores || n_head == 0 || n_kv == 0 ||
        head == 0 || head > 256 || n_q == 0 || n_head % n_kv != 0 ||
        stride < 8 + head + (head + 1) / 2) {
        return false;
    }
    attention_q_kernel<<<dim3(n_head, n_q), 256, 0, rt_stream()>>>(
        d_q, d_cache, n_head, n_kv, head, stride, d_pos, pos0, cap, ctx, d_gate, d_out,
        d_scores);
    return cudaGetLastError() == cudaSuccess;
}

bool rms_inv_batch_cuda(const float* d_x, uint32_t width, float eps, float* d_inv,
                        uint32_t n_batch, size_t x_stride) {
    if (!d_x || !d_inv || width == 0 || n_batch == 0 || x_stride < width) return false;
    rms_inv_batch_kernel<<<n_batch, 256, 0, rt_stream()>>>(d_x, width, eps, d_inv, x_stride);
    return cudaGetLastError() == cudaSuccess;
}

bool rms_norm_heads_batch_cuda(float* d_x, uint32_t heads, uint32_t s, const float* d_weight,
                               float eps, uint32_t n_batch, size_t x_stride) {
    if (!d_x || !d_weight || heads == 0 || s == 0 || n_batch == 0 ||
        x_stride < static_cast<size_t>(heads) * s) {
        return false;
    }
    rms_heads_batch_kernel<<<dim3(heads, n_batch), 256, 0, rt_stream()>>>(d_x, heads, s, d_weight,
                                                                          eps, x_stride);
    return cudaGetLastError() == cudaSuccess;
}

bool rope_batch_cuda(float* d_x, uint32_t heads, uint32_t head_dim, uint32_t n_rot,
                     const uint32_t* d_pos, float base, uint32_t n_batch, size_t x_stride) {
    if (!d_x || !d_pos || heads == 0 || head_dim == 0 || n_rot == 0 || n_rot > head_dim ||
        n_batch == 0 || x_stride < static_cast<size_t>(heads) * head_dim) {
        return false;
    }
    rope_batch_kernel<<<dim3((heads + 63) / 64, n_batch), 64, 0, rt_stream()>>>(
        d_x, heads, head_dim, n_rot, d_pos, base, x_stride);
    return cudaGetLastError() == cudaSuccess;
}

bool split_qgate_batch_cuda(const float* d_qg, uint32_t n_head, uint32_t head, float* d_q,
                            float* d_gate, uint32_t n_batch) {
    if (!d_qg || !d_q || !d_gate || n_head == 0 || head == 0 || n_batch == 0) return false;
    const uint32_t total = n_head * head;
    split_qg_batch_kernel<<<dim3((total + 255) / 256, n_batch), 256, 0, rt_stream()>>>(
        d_qg, n_head, head, d_q, d_gate);
    return cudaGetLastError() == cudaSuccess;
}

// kv_batch_elems = 0: все токены чанка пишут в один KV одного префикса
// (позиции приходят из d_pos); иначе блок на последовательность.
bool kv_store_batch_cuda(const float* d_k, const float* d_v, uint32_t n_kv, uint32_t head,
                         uint16_t* d_kcache, uint16_t* d_vcache, uint64_t kv_batch_elems,
                         const uint32_t* d_pos, uint32_t cap, uint32_t n_batch, uint32_t active_mask) {
    if (!d_k || !d_v || !d_kcache || !d_vcache || !d_pos || n_kv == 0 || head == 0 ||
        n_batch == 0 ||
        (kv_batch_elems != 0 &&
         kv_batch_elems < static_cast<uint64_t>(n_kv) * cap * head)) {
        return false;
    }
    const uint32_t total = n_kv * head;
    kv_store_batch_kernel<<<dim3((total + 255) / 256, n_batch), 256, 0, rt_stream()>>>(
        d_k, d_v, n_kv, head, d_kcache, d_vcache, kv_batch_elems, d_pos, cap, active_mask);
    return cudaGetLastError() == cudaSuccess;
}

bool kv_store_q_batch_cuda(const float* d_k, const float* d_v, uint32_t n_kv, uint32_t head,
                           uint8_t* d_cache, uint32_t stride, uint64_t kvq_batch_bytes,
                           const uint32_t* d_pos, uint32_t cap, uint32_t n_batch, uint32_t active_mask) {
    if (!d_k || !d_v || !d_cache || !d_pos || n_kv == 0 || head == 0 || head > 256 ||
        n_batch == 0 || stride < 8 + head + (head + 1) / 2 ||
        (kvq_batch_bytes != 0 &&
         kvq_batch_bytes < static_cast<uint64_t>(n_kv) * cap * stride)) {
        return false;
    }
    kv_store_q_batch_kernel<<<dim3(n_kv, n_batch), 256, 0, rt_stream()>>>(
        d_k, d_v, n_kv, head, d_cache, stride, kvq_batch_bytes, d_pos, cap, active_mask);
    return cudaGetLastError() == cudaSuccess;
}

bool attention_seq_batch_cuda(const float* d_q, const uint16_t* d_kcache,
                              const uint16_t* d_vcache, uint32_t n_head, uint32_t n_kv,
                              uint32_t head, uint64_t kv_batch_elems, const uint32_t* d_pos,
                              uint32_t cap, uint32_t ctx, const float* d_gate, float* d_out,
                              float* d_scores, uint32_t n_batch) {
    if (!d_q || !d_kcache || !d_vcache || !d_gate || !d_out || !d_scores || !d_pos ||
        n_head == 0 || n_kv == 0 || head == 0 || head > 256 || n_batch == 0 ||
        n_head % n_kv != 0 ||
        kv_batch_elems < static_cast<uint64_t>(n_kv) * cap * head) {
        return false;
    }
    attention_seq_kernel<<<dim3(n_head, n_batch), 256, 0, rt_stream()>>>(
        d_q, d_kcache, d_vcache, n_head, n_kv, head, kv_batch_elems, d_pos, cap, ctx, d_gate,
        d_out, d_scores);
    return cudaGetLastError() == cudaSuccess;
}

bool attention_q_seq_batch_cuda(const float* d_q, const uint8_t* d_cache, uint32_t n_head,
                                uint32_t n_kv, uint32_t head, uint32_t stride,
                                uint64_t kvq_batch_bytes, const uint32_t* d_pos, uint32_t cap,
                                uint32_t ctx, const float* d_gate, float* d_out, float* d_scores,
                                uint32_t n_batch) {
    if (!d_q || !d_cache || !d_gate || !d_out || !d_scores || !d_pos || n_head == 0 ||
        n_kv == 0 || head == 0 || head > 256 || n_batch == 0 || n_head % n_kv != 0 ||
        stride < 8 + head + (head + 1) / 2 ||
        kvq_batch_bytes < static_cast<uint64_t>(n_kv) * cap * stride) {
        return false;
    }
    attention_q_seq_kernel<<<dim3(n_head, n_batch), 256, 0, rt_stream()>>>(
        d_q, d_cache, n_head, n_kv, head, stride, kvq_batch_bytes, d_pos, cap, ctx, d_gate, d_out,
        d_scores);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace vela::rt

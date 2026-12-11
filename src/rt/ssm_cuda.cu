// M4c: SSM-ядра GPU. Семантика повторяет host layer.cpp и gdn.hpp.
#include <rt/ssm_cuda.hpp>
#include <rt/stream.hpp>

#include <cuda_runtime.h>

namespace vela::rt {
namespace {

// Кольцевая история свёртки: строка токена pos-3 лежит в слоте pos%3.
// Старшая строка читается из того же слота, куда пишется qkv текущего токена,
// поэтому чтение и запись делает одна нить и отдельный сдвиг не нужен.
__global__ void conv_silu_ring_kernel(const float* qkv, const float* cw, float* hist,
                                      const uint32_t* d_pos, float* sil, uint32_t ch) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t k = *d_pos % 3u;
    if (c >= ch) return;
    const uint32_t i1 = (k + 1u) % 3u;
    const uint32_t i2 = (k + 2u) % 3u;
    const float v = cw[4u * c] * hist[static_cast<size_t>(k) * ch + c] +
                    cw[4u * c + 1] * hist[static_cast<size_t>(i1) * ch + c] +
                    cw[4u * c + 2] * hist[static_cast<size_t>(i2) * ch + c] +
                    cw[4u * c + 3] * qkv[c];
    sil[c] = v / (1.0f + expf(-v));
    hist[static_cast<size_t>(k) * ch + c] = qkv[c];
}

__global__ void l2_kernel(float* x, uint32_t groups, uint32_t s) {
    const uint32_t warps = blockDim.x >> 5;
    const uint32_t g = blockIdx.x * warps + (threadIdx.x >> 5);
    if (g >= groups) return;
    const uint32_t lane = threadIdx.x & 31;
    float* p = x + static_cast<size_t>(g) * s;
    // Сумма в double: одна нить на группу давала 19-22 мкс и не грузила SM.
    double ss = 0.0;
    for (uint32_t i = lane; i < s; i += 32) {
        const double v = p[i];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    const float k = 1.0f / sqrtf(static_cast<float>(ss) + 1e-6f);
    for (uint32_t i = lane; i < s; i += 32) p[i] *= k;
}

// Строгий порядок, как у host: одна нить на строку. Держим для паритет-теста.
__global__ void matvec_f32_kernel(const float* w, uint32_t cols, uint32_t rows, const float* a,
                                  float* out) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row = w + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (uint32_t i = 0; i < cols; ++i) acc += row[i] * a[i];
    out[r] = acc;
}

// Варп на строку: 48 строк по 5120 колонок с одной нитью на строку давали 175 мкс.
__global__ void matvec_f32_warp_kernel(const float* w, uint32_t cols, uint32_t rows,
                                       const float* a, float* out) {
    const uint32_t r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float* row = w + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (uint32_t i = lane; i < cols; i += 32) acc += row[i] * a[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) out[r] = acc;
}

__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// alpha и beta читают одну активацию: один запуск вместо трёх (два matvec + decay).
// Суммирование варп-на-строку в том же порядке, что matvec_f32_warp_kernel.
__global__ void matvec_dual_decay_kernel(const float* w1, const float* w2, uint32_t cols,
                                         uint32_t rows, const float* a, const float* dt,
                                         const float* av, float* decay, float* beta) {
    const uint32_t r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float* r1 = w1 + static_cast<size_t>(r) * cols;
    const float* r2 = w2 + static_cast<size_t>(r) * cols;
    float a1 = 0.0f, a2 = 0.0f;
    for (uint32_t i = lane; i < cols; i += 32) {
        a1 += r1[i] * a[i];
        a2 += r2[i] * a[i];
    }
    for (int off = 16; off > 0; off >>= 1) {
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
    }
    if (lane == 0) {
        decay[r] = expf(softplus(a1 + dt[r]) * av[r]);
        beta[r] = 1.0f / (1.0f + expf(-a2));
    }
}

__global__ void decay_beta_kernel(const float* alpha, const float* beta_in, const float* dt,
                                  const float* a, float* decay, float* beta, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    decay[i] = expf(softplus(alpha[i] + dt[i]) * a[i]);
    beta[i] = 1.0f / (1.0f + expf(-beta_in[i]));
}

__global__ void gdn_gate_kernel(const float* y, const float* z, const float* w, float* out,
                                uint32_t hv, uint32_t hk, uint32_t s, float eps) {
    const uint32_t warps = blockDim.x >> 5;
    const uint32_t h = blockIdx.x * warps + (threadIdx.x >> 5);
    if (h >= hv) return;
    const uint32_t lane = threadIdx.x & 31;
    const float* yh = y + static_cast<size_t>(h) * s;
    // Варп на голову вместо одной нити: 48 голов по 5120 элементов держали SM пустыми.
    float ss = 0.0f;
    for (uint32_t j = lane; j < s; j += 32) {
        const float v = yh[j];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    const float r = 1.0f / sqrtf(ss / static_cast<float>(s) + eps);
    const uint32_t oh = 3u * (h % hk) + h / hk;
    float* o = out + static_cast<size_t>(oh) * s;
    const float* zh = z + static_cast<size_t>(h) * s;
    for (uint32_t j = lane; j < s; j += 32) {
        const float no = yh[j] * r;
        const float gb = no * w[j];
        const float zc = zh[j];
        o[j] = gb * (zc / (1.0f + expf(-zc)));
    }
}

// Один блок на голову значения; потоки покрывают s. Обновление и выход – один проход:
// каждая нить владеет столбцом j, соседние нити читают соседние j (coalesced 128 B на i).
__global__ void gdn_kernel(float* state, uint32_t s, uint32_t hk, uint32_t hv, const float* q,
                           const float* k, const float* v, const float* decay, const float* beta,
                           float* out) {
    const uint32_t h = blockIdx.x;
    if (h >= hv) return;
    const uint32_t t = threadIdx.x;
    const uint32_t kh = h % hk;
    const float* qh = q + static_cast<size_t>(kh) * s;
    const float* kk = k + static_cast<size_t>(kh) * s;
    const float* vh = v + static_cast<size_t>(h) * s;
    float* S = state + static_cast<size_t>(h) * s * s;
    const float g = decay[h];
    const float b = beta[h];
    const float inv = 1.0f / sqrtf(static_cast<float>(s));
    for (uint32_t j = t; j < s; j += blockDim.x) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint32_t i = 0;
        for (; i + 3 < s; i += 4) {
            const float* r = S + static_cast<size_t>(i) * s + j;
            a0 += r[0] * kk[i];
            a1 += r[s] * kk[i + 1];
            a2 += r[2 * s] * kk[i + 2];
            a3 += r[3 * s] * kk[i + 3];
        }
        for (; i < s; ++i) a0 += S[static_cast<size_t>(i) * s + j] * kk[i];
        const float delta = (vh[j] - g * ((a0 + a1) + (a2 + a3))) * b;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        i = 0;
        for (; i + 3 < s; i += 4) {
            float* r = S + static_cast<size_t>(i) * s + j;
            const float x0 = fmaf(kk[i], delta, g * r[0]);
            const float x1 = fmaf(kk[i + 1], delta, g * r[s]);
            const float x2 = fmaf(kk[i + 2], delta, g * r[2 * s]);
            const float x3 = fmaf(kk[i + 3], delta, g * r[3 * s]);
            r[0] = x0;
            r[s] = x1;
            r[2 * s] = x2;
            r[3 * s] = x3;
            b0 += x0 * qh[i];
            b1 += x1 * qh[i + 1];
            b2 += x2 * qh[i + 2];
            b3 += x3 * qh[i + 3];
        }
        for (; i < s; ++i) {
            float* r = S + static_cast<size_t>(i) * s + j;
            const float x = fmaf(kk[i], delta, g * *r);
            *r = x;
            b0 += x * qh[i];
        }
        out[static_cast<size_t>(h) * s + j] = ((b0 + b1) + (b2 + b3)) * inv;
    }
}

// --- Срез 5: батч независимых последовательностей. blockIdx.y = b. --------------
__global__ void conv_silu_ring_batch_kernel(const float* qkv, const float* cw, float* hist,
                                            const uint32_t* d_pos, float* sil, uint32_t ch,
                                            uint64_t hist_stride, uint32_t active_mask) {
    if (!(active_mask & (1u << blockIdx.y))) return;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const uint32_t b = blockIdx.y;
    const uint32_t k = d_pos[b] % 3u;
    hist += static_cast<size_t>(b) * hist_stride;
    qkv += static_cast<size_t>(b) * ch;
    sil += static_cast<size_t>(b) * ch;
    const uint32_t i1 = (k + 1u) % 3u;
    const uint32_t i2 = (k + 2u) % 3u;
    const float v = cw[4u * c] * hist[static_cast<size_t>(k) * ch + c] +
                    cw[4u * c + 1] * hist[static_cast<size_t>(i1) * ch + c] +
                    cw[4u * c + 2] * hist[static_cast<size_t>(i2) * ch + c] +
                    cw[4u * c + 3] * qkv[c];
    sil[c] = v / (1.0f + expf(-v));
    hist[static_cast<size_t>(k) * ch + c] = qkv[c];
}

__global__ void l2_batch_kernel(float* x, uint32_t groups, uint32_t s, size_t stride) {
    const uint32_t warps = blockDim.x >> 5;
    const uint32_t g = blockIdx.x * warps + (threadIdx.x >> 5);
    if (g >= groups) return;
    const uint32_t lane = threadIdx.x & 31;
    float* p = x + static_cast<size_t>(blockIdx.y) * stride + static_cast<size_t>(g) * s;
    double ss = 0.0;
    for (uint32_t i = lane; i < s; i += 32) {
        const double v = p[i];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    const float k = 1.0f / sqrtf(static_cast<float>(ss) + 1e-6f);
    for (uint32_t i = lane; i < s; i += 32) p[i] *= k;
}

__global__ void matvec_dual_decay_batch_kernel(const float* w1, const float* w2, uint32_t cols,
                                               uint32_t rows, const float* a, const float* dt,
                                               const float* av, float* decay, float* beta) {
    const uint32_t b = blockIdx.y;
    const uint32_t r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float* r1 = w1 + static_cast<size_t>(r) * cols;
    const float* r2 = w2 + static_cast<size_t>(r) * cols;
    const float* ab = a + static_cast<size_t>(b) * cols;
    float a1 = 0.0f, a2 = 0.0f;
    for (uint32_t i = lane; i < cols; i += 32) {
        a1 += r1[i] * ab[i];
        a2 += r2[i] * ab[i];
    }
    for (int off = 16; off > 0; off >>= 1) {
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
    }
    if (lane == 0) {
        decay[static_cast<size_t>(b) * rows + r] = expf(softplus(a1 + dt[r]) * av[r]);
        beta[static_cast<size_t>(b) * rows + r] = 1.0f / (1.0f + expf(-a2));
    }
}

__global__ void gdn_gate_batch_kernel(const float* y, const float* z, const float* w, float* out,
                                      uint32_t hv, uint32_t hk, uint32_t s, float eps) {
    const uint32_t warps = blockDim.x >> 5;
    const uint32_t h = blockIdx.x * warps + (threadIdx.x >> 5);
    if (h >= hv) return;
    const uint32_t b = blockIdx.y;
    const size_t off = static_cast<size_t>(b) * hv * s;
    const uint32_t lane = threadIdx.x & 31;
    const float* yh = y + off + static_cast<size_t>(h) * s;
    float ss = 0.0f;
    for (uint32_t j = lane; j < s; j += 32) {
        const float v = yh[j];
        ss += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    const float r = 1.0f / sqrtf(ss / static_cast<float>(s) + eps);
    const uint32_t oh = 3u * (h % hk) + h / hk;
    float* o = out + static_cast<size_t>(b) * 3ull * hk * s + static_cast<size_t>(oh) * s;
    const float* zh = z + off + static_cast<size_t>(h) * s;
    for (uint32_t j = lane; j < s; j += 32) {
        const float no = yh[j] * r;
        const float gb = no * w[j];
        const float zc = zh[j];
        o[j] = gb * (zc / (1.0f + expf(-zc)));
    }
}

__global__ void gdn_batch_kernel(float* state, uint32_t s, uint32_t hk, uint32_t hv,
                                 const float* qkv, const float* decay, const float* beta,
                                 float* out, uint64_t state_stride, uint64_t qkv_stride, uint32_t active_mask) {
    if (!(active_mask & (1u << blockIdx.y))) return;
    const uint32_t h = blockIdx.x;
    if (h >= hv) return;
    const uint32_t b = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const uint32_t kh = h % hk;
    const float* qb = qkv + static_cast<size_t>(b) * qkv_stride;
    const float* kb = qb + static_cast<size_t>(hk) * s;
    const float* vb = qb + 2ull * hk * s;
    const float* db = decay + static_cast<size_t>(b) * hv;
    const float* bb = beta + static_cast<size_t>(b) * hv;
    float* ob = out + static_cast<size_t>(b) * hv * s;
    const float* qh = qb + static_cast<size_t>(kh) * s;
    const float* kk = kb + static_cast<size_t>(kh) * s;
    const float* vh = vb + static_cast<size_t>(h) * s;
    float* S = state + static_cast<size_t>(b) * state_stride + static_cast<size_t>(h) * s * s;
    const float g = db[h];
    const float bt = bb[h];
    const float inv = 1.0f / sqrtf(static_cast<float>(s));
    for (uint32_t j = t; j < s; j += blockDim.x) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint32_t i = 0;
        for (; i + 3 < s; i += 4) {
            const float* r = S + static_cast<size_t>(i) * s + j;
            a0 += r[0] * kk[i];
            a1 += r[s] * kk[i + 1];
            a2 += r[2 * s] * kk[i + 2];
            a3 += r[3 * s] * kk[i + 3];
        }
        for (; i < s; ++i) a0 += S[static_cast<size_t>(i) * s + j] * kk[i];
        const float delta = (vh[j] - g * ((a0 + a1) + (a2 + a3))) * bt;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        i = 0;
        for (; i + 3 < s; i += 4) {
            float* r = S + static_cast<size_t>(i) * s + j;
            const float x0 = fmaf(kk[i], delta, g * r[0]);
            const float x1 = fmaf(kk[i + 1], delta, g * r[s]);
            const float x2 = fmaf(kk[i + 2], delta, g * r[2 * s]);
            const float x3 = fmaf(kk[i + 3], delta, g * r[3 * s]);
            r[0] = x0;
            r[s] = x1;
            r[2 * s] = x2;
            r[3 * s] = x3;
            b0 += x0 * qh[i];
            b1 += x1 * qh[i + 1];
            b2 += x2 * qh[i + 2];
            b3 += x3 * qh[i + 3];
        }
        for (; i < s; ++i) {
            float* r = S + static_cast<size_t>(i) * s + j;
            const float x = fmaf(kk[i], delta, g * *r);
            *r = x;
            b0 += x * qh[i];
        }
        ob[static_cast<size_t>(h) * s + j] = ((b0 + b1) + (b2 + b3)) * inv;
    }
}

// Чанк: кольцо истории живёт в регистрах на весь чанк, позиции идут подряд.
__global__ void conv_silu_chunk_kernel(const float* qkv, const float* cw, float* hist,
                                       const uint32_t* d_pos, float* sil, uint32_t ch,
                                       uint32_t n) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h0 = hist[static_cast<size_t>(0) * ch + c];
    float h1 = hist[static_cast<size_t>(1) * ch + c];
    float h2 = hist[static_cast<size_t>(2) * ch + c];
    const float w0 = cw[4u * c], w1 = cw[4u * c + 1], w2 = cw[4u * c + 2],
                w3 = cw[4u * c + 3];
    for (uint32_t t = 0; t < n; ++t) {
        const uint32_t k = d_pos[t] % 3u;
        const float hv0 = k == 0u ? h0 : (k == 1u ? h1 : h2);
        const float hv1 = k == 0u ? h1 : (k == 1u ? h2 : h0);
        const float hv2 = k == 0u ? h2 : (k == 1u ? h0 : h1);
        const float x = qkv[static_cast<size_t>(t) * ch + c];
        const float v = w0 * hv0 + w1 * hv1 + w2 * hv2 + w3 * x;
        sil[static_cast<size_t>(t) * ch + c] = v / (1.0f + expf(-v));
        if (k == 0u) h0 = x;
        else if (k == 1u) h1 = x;
        else h2 = x;
    }
    hist[static_cast<size_t>(0) * ch + c] = h0;
    hist[static_cast<size_t>(1) * ch + c] = h1;
    hist[static_cast<size_t>(2) * ch + c] = h2;
}

// GDN-чанк с состоянием в регистрах: поток владеет столбцом j (128 float),
// читает state один раз на чанк и пишет один раз. s=128, блок 64, grid.y=2.
__global__ void gdn_chunk_reg_kernel(float* state, uint32_t hk, uint32_t hv,
                                     const float* qkv, const float* decay, const float* beta,
                                     float* out, uint32_t n, uint64_t qkv_stride) {
    constexpr uint32_t S = 128;
    const uint32_t h = blockIdx.x;
    const uint32_t j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= S) return;
    const uint32_t kh = h % hk;
    __shared__ float sq[S];
    __shared__ float skk[S];
    float st[S];
    float* base = state + static_cast<size_t>(h) * S * S;
#pragma unroll
    for (uint32_t i = 0; i < S; ++i) st[i] = base[static_cast<size_t>(i) * S + j];
    const float inv = 1.0f / sqrtf(static_cast<float>(S));
    for (uint32_t t = 0; t < n; ++t) {
        const float* qb = qkv + static_cast<size_t>(t) * qkv_stride;
        const float* qh = qb + static_cast<size_t>(kh) * S;
        const float* kk = qb + static_cast<size_t>(hk) * S + static_cast<size_t>(kh) * S;
        const float* vh = qb + 2ull * hk * S + static_cast<size_t>(h) * S;
        for (uint32_t i = threadIdx.x; i < S; i += blockDim.x) {
            sq[i] = qh[i];
            skk[i] = kk[i];
        }
        __syncthreads();
        const float g = decay[static_cast<size_t>(t) * hv + h];
        const float bt = beta[static_cast<size_t>(t) * hv + h];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < S; i += 4) {
            a0 += st[i] * skk[i];
            a1 += st[i + 1] * skk[i + 1];
            a2 += st[i + 2] * skk[i + 2];
            a3 += st[i + 3] * skk[i + 3];
        }
        const float delta = (vh[j] - g * ((a0 + a1) + (a2 + a3))) * bt;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < S; i += 4) {
            const float x0 = fmaf(skk[i], delta, g * st[i]);
            const float x1 = fmaf(skk[i + 1], delta, g * st[i + 1]);
            const float x2 = fmaf(skk[i + 2], delta, g * st[i + 2]);
            const float x3 = fmaf(skk[i + 3], delta, g * st[i + 3]);
            st[i] = x0;
            st[i + 1] = x1;
            st[i + 2] = x2;
            st[i + 3] = x3;
            b0 += x0 * sq[i];
            b1 += x1 * sq[i + 1];
            b2 += x2 * sq[i + 2];
            b3 += x3 * sq[i + 3];
        }
        out[static_cast<size_t>(t) * hv * S + static_cast<size_t>(h) * S + j] =
            ((b0 + b1) + (b2 + b3)) * inv;
        __syncthreads();
    }
#pragma unroll
    for (uint32_t i = 0; i < S; ++i) base[static_cast<size_t>(i) * S + j] = st[i];
}

// Чанк GDN: токены последовательны внутри блока, состояние в global как у шага.
__global__ void gdn_chunk_kernel(float* state, uint32_t s, uint32_t hk, uint32_t hv,
                                 const float* qkv, const float* decay, const float* beta,
                                 float* out, uint32_t n, uint64_t qkv_stride) {
    const uint32_t h = blockIdx.x;
    if (h >= hv) return;
    const uint32_t t = threadIdx.x;
    const uint32_t kh = h % hk;
    float* S = state + static_cast<size_t>(h) * s * s;
    const float inv = 1.0f / sqrtf(static_cast<float>(s));
    for (uint32_t step = 0; step < n; ++step) {
        const float* qb = qkv + static_cast<size_t>(step) * qkv_stride;
        const float* kb = qb + static_cast<size_t>(hk) * s;
        const float* vb = qb + 2ull * hk * s;
        const float g = decay[static_cast<size_t>(step) * hv + h];
        const float bt = beta[static_cast<size_t>(step) * hv + h];
        const float* qh = qb + static_cast<size_t>(kh) * s;
        const float* kk = kb + static_cast<size_t>(kh) * s;
        const float* vh = vb + static_cast<size_t>(h) * s;
        float* ob = out + static_cast<size_t>(step) * hv * s;
        for (uint32_t j = t; j < s; j += blockDim.x) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            uint32_t i = 0;
            for (; i + 3 < s; i += 4) {
                const float* r = S + static_cast<size_t>(i) * s + j;
                a0 += r[0] * kk[i];
                a1 += r[s] * kk[i + 1];
                a2 += r[2 * s] * kk[i + 2];
                a3 += r[3 * s] * kk[i + 3];
            }
            for (; i < s; ++i) a0 += S[static_cast<size_t>(i) * s + j] * kk[i];
            const float delta = (vh[j] - g * ((a0 + a1) + (a2 + a3))) * bt;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            i = 0;
            for (; i + 3 < s; i += 4) {
                float* r = S + static_cast<size_t>(i) * s + j;
                const float x0 = fmaf(kk[i], delta, g * r[0]);
                const float x1 = fmaf(kk[i + 1], delta, g * r[s]);
                const float x2 = fmaf(kk[i + 2], delta, g * r[2 * s]);
                const float x3 = fmaf(kk[i + 3], delta, g * r[3 * s]);
                r[0] = x0;
                r[s] = x1;
                r[2 * s] = x2;
                r[3 * s] = x3;
                b0 += x0 * qh[i];
                b1 += x1 * qh[i + 1];
                b2 += x2 * qh[i + 2];
                b3 += x3 * qh[i + 3];
            }
            for (; i < s; ++i) {
                float* r = S + static_cast<size_t>(i) * s + j;
                const float x = fmaf(kk[i], delta, g * *r);
                *r = x;
                b0 += x * qh[i];
            }
            ob[static_cast<size_t>(h) * s + j] = ((b0 + b1) + (b2 + b3)) * inv;
        }
    }
}

}  // namespace

bool gdn_gate_cuda(const float* d_y, const float* d_z, const float* d_weight, float* d_out,
                   uint32_t hv, uint32_t hk, uint32_t s, float eps) {
    if (!d_y || !d_z || !d_weight || !d_out || hv == 0 || hk == 0 || s == 0) return false;
    gdn_gate_kernel<<<(hv + 7) / 8, 256, 0, rt_stream()>>>(d_y, d_z, d_weight, d_out, hv, hk, s, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool conv_silu_cuda(const float* d_qkv, const float* d_cw, float* d_hist, const uint32_t* d_pos,
                    float* d_sil, uint32_t channels) {
    if (!d_qkv || !d_cw || !d_hist || !d_pos || !d_sil || channels == 0) return false;
    conv_silu_ring_kernel<<<(channels + 255) / 256, 256, 0, rt_stream()>>>(
        d_qkv, d_cw, d_hist, d_pos, d_sil, channels);
    return cudaGetLastError() == cudaSuccess;
}

bool l2_norm_cuda(float* d_x, uint32_t groups, uint32_t s) {
    if (!d_x || groups == 0 || s == 0) return false;
    l2_kernel<<<(groups + 7) / 8, 256, 0, rt_stream()>>>(d_x, groups, s);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_f32_cuda(const float* d_w, uint32_t cols, uint32_t rows, const float* d_a,
                     float* d_out) {
    if (!d_w || !d_a || !d_out || rows == 0 || cols == 0) return false;
    matvec_f32_kernel<<<(rows + 127) / 128, 128, 0, rt_stream()>>>(d_w, cols, rows, d_a, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_f32_warp_cuda(const float* d_w, uint32_t cols, uint32_t rows, const float* d_a,
                         float* d_out) {
    if (!d_w || !d_a || !d_out || rows == 0 || cols == 0) return false;
    matvec_f32_warp_kernel<<<(rows * 32 + 127) / 128, 128, 0, rt_stream()>>>(d_w, cols, rows, d_a, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_alpha_beta_decay_cuda(const float* d_wa, const float* d_wb, uint32_t cols,
                                  uint32_t rows, const float* d_a, const float* d_dt,
                                  const float* d_sa, float* d_decay, float* d_beta) {
    if (!d_wa || !d_wb || !d_a || !d_dt || !d_sa || !d_decay || !d_beta || rows == 0 || cols == 0) {
        return false;
    }
    matvec_dual_decay_kernel<<<(rows * 32 + 127) / 128, 128, 0, rt_stream()>>>(
        d_wa, d_wb, cols, rows, d_a, d_dt, d_sa, d_decay, d_beta);
    return cudaGetLastError() == cudaSuccess;
}

bool decay_beta_cuda(const float* d_alpha, const float* d_beta_in, const float* d_dt,
                     const float* d_a, float* d_decay, float* d_beta, uint32_t n) {
    if (!d_alpha || !d_beta_in || !d_dt || !d_a || !d_decay || !d_beta || n == 0) return false;
    decay_beta_kernel<<<(n + 127) / 128, 128, 0, rt_stream()>>>(d_alpha, d_beta_in, d_dt, d_a, d_decay, d_beta, n);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_step_cuda(float* d_state, uint32_t s, uint32_t hk, uint32_t hv, const float* d_q,
                   const float* d_k, const float* d_v, const float* d_decay, const float* d_beta,
                   float* d_out) {
    if (!d_state || !d_q || !d_k || !d_v || !d_decay || !d_beta || !d_out || s == 0 || hv == 0 ||
        hk == 0) {
        return false;
    }
    gdn_kernel<<<hv, 128, 0, rt_stream()>>>(d_state, s, hk, hv, d_q, d_k, d_v, d_decay, d_beta, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool conv_silu_batch_cuda(const float* d_qkv, const float* d_cw, float* d_hist,
                          const uint32_t* d_pos, float* d_sil, uint32_t channels,
                          uint32_t n_batch, uint64_t hist_stride, uint32_t active_mask) {
    if (!d_qkv || !d_cw || !d_hist || !d_pos || !d_sil || channels == 0 || n_batch == 0 ||
        hist_stride < 3ull * channels) {
        return false;
    }
    conv_silu_ring_batch_kernel<<<dim3((channels + 255) / 256, n_batch), 256, 0, rt_stream()>>>(
        d_qkv, d_cw, d_hist, d_pos, d_sil, channels, hist_stride, active_mask);
    return cudaGetLastError() == cudaSuccess;
}

bool l2_norm_batch_cuda(float* d_x, uint32_t groups, uint32_t s, uint32_t n_batch,
                        size_t x_stride) {
    if (!d_x || groups == 0 || s == 0 || n_batch == 0 ||
        x_stride < static_cast<size_t>(groups) * s) {
        return false;
    }
    l2_batch_kernel<<<dim3((groups + 7) / 8, n_batch), 256, 0, rt_stream()>>>(d_x, groups, s,
                                                                              x_stride);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_alpha_beta_decay_batch_cuda(const float* d_wa, const float* d_wb, uint32_t cols,
                                        uint32_t rows, const float* d_a, const float* d_dt,
                                        const float* d_sa, float* d_decay, float* d_beta,
                                        uint32_t n_batch) {
    if (!d_wa || !d_wb || !d_a || !d_dt || !d_sa || !d_decay || !d_beta || rows == 0 ||
        cols == 0 || n_batch == 0) {
        return false;
    }
    matvec_dual_decay_batch_kernel<<<dim3((rows * 32 + 127) / 128, n_batch), 128, 0,
                                     rt_stream()>>>(d_wa, d_wb, cols, rows, d_a, d_dt, d_sa,
                                                    d_decay, d_beta);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_gate_batch_cuda(const float* d_y, const float* d_z, const float* d_weight, float* d_out,
                         uint32_t hv, uint32_t hk, uint32_t s, float eps, uint32_t n_batch) {
    if (!d_y || !d_z || !d_weight || !d_out || hv == 0 || hk == 0 || s == 0 || n_batch == 0) {
        return false;
    }
    gdn_gate_batch_kernel<<<dim3((hv + 7) / 8, n_batch), 256, 0, rt_stream()>>>(
        d_y, d_z, d_weight, d_out, hv, hk, s, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_step_batch_cuda(float* d_state, uint32_t s, uint32_t hk, uint32_t hv,
                         const float* d_qkv, const float* d_decay, const float* d_beta,
                         float* d_out, uint32_t n_batch, uint64_t state_stride,
                         uint64_t qkv_stride, uint32_t active_mask) {
    if (!d_state || !d_qkv || !d_decay || !d_beta || !d_out || s == 0 || hv == 0 ||
        hk == 0 || n_batch == 0 ||
        state_stride < static_cast<uint64_t>(hv) * s * s ||
        qkv_stride < 3ull * hk * s) {
        return false;
    }
    gdn_batch_kernel<<<dim3(hv, n_batch), 128, 0, rt_stream()>>>(
        d_state, s, hk, hv, d_qkv, d_decay, d_beta, d_out, state_stride, qkv_stride, active_mask);
    return cudaGetLastError() == cudaSuccess;
}


bool conv_silu_chunk_cuda(const float* d_qkv, const float* d_cw, float* d_hist,
                          const uint32_t* d_pos, float* d_sil, uint32_t channels, uint32_t n) {
    if (!d_qkv || !d_cw || !d_hist || !d_pos || !d_sil || channels == 0 || n == 0) return false;
    conv_silu_chunk_kernel<<<(channels + 255) / 256, 256, 0, rt_stream()>>>(
        d_qkv, d_cw, d_hist, d_pos, d_sil, channels, n);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_chunk_cuda(float* d_state, uint32_t s, uint32_t hk, uint32_t hv, const float* d_qkv,
                    const float* d_decay, const float* d_beta, float* d_out, uint32_t n,
                    uint64_t qkv_stride) {
    if (!d_state || !d_qkv || !d_decay || !d_beta || !d_out || s == 0 || hv == 0 || hk == 0 ||
        n == 0 || qkv_stride < 3ull * hk * s) {
        return false;
    }
    gdn_chunk_kernel<<<hv, 128, 0, rt_stream()>>>(d_state, s, hk, hv, d_qkv, d_decay, d_beta,
                                                  d_out, n, qkv_stride);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_chunk_reg_cuda(float* d_state, uint32_t s, uint32_t hk, uint32_t hv, const float* d_qkv,
                        const float* d_decay, const float* d_beta, float* d_out, uint32_t n,
                        uint64_t qkv_stride) {
    if (!d_state || !d_qkv || !d_decay || !d_beta || !d_out || s != 128 || hv == 0 || hk == 0 ||
        n == 0 || qkv_stride < 3ull * hk * s) {
        return false;
    }
    gdn_chunk_reg_kernel<<<dim3(hv, s / 64), 64, 0, rt_stream()>>>(d_state, hk, hv, d_qkv,
                                                                  d_decay, d_beta, d_out, n,
                                                                  qkv_stride);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace vela::rt

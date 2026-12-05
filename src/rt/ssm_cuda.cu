// M4c: SSM-ядра GPU. Семантика повторяет host layer.cpp и gdn.hpp.
#include <rt/ssm_cuda.hpp>

#include <cuda_runtime.h>

namespace vela::rt {
namespace {

__global__ void conv_silu_kernel(const float* qkv, const float* cw, const float* hist, float* sil,
                                 uint32_t ch) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const float v = cw[4u * c] * hist[c] + cw[4u * c + 1] * hist[ch + c] +
                    cw[4u * c + 2] * hist[2u * ch + c] + cw[4u * c + 3] * qkv[c];
    sil[c] = v / (1.0f + expf(-v));
}

__global__ void l2_kernel(float* x, uint32_t groups, uint32_t s) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    float* p = x + static_cast<size_t>(g) * s;
    double ss = 0.0;
    for (uint32_t i = 0; i < s; ++i) ss += static_cast<double>(p[i]) * p[i];
    const float k = 1.0f / sqrtf(static_cast<float>(ss) + 1e-6f);
    for (uint32_t i = 0; i < s; ++i) p[i] *= k;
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

__global__ void decay_beta_kernel(const float* alpha, const float* beta_in, const float* dt,
                                  const float* a, float* decay, float* beta, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    decay[i] = expf(softplus(alpha[i] + dt[i]) * a[i]);
    beta[i] = 1.0f / (1.0f + expf(-beta_in[i]));
}

__global__ void gdn_gate_kernel(const float* y, const float* z, const float* w, float* out,
                                uint32_t hv, uint32_t hk, uint32_t s, float eps) {
    const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= hv) return;
    const float* yh = y + static_cast<size_t>(h) * s;
    double ss = 0.0;
    for (uint32_t j = 0; j < s; ++j) ss += static_cast<double>(yh[j]) * yh[j];
    const float r = 1.0f / sqrtf(static_cast<float>(ss / s) + eps);
    const uint32_t oh = 3u * (h % hk) + h / hk;
    float* o = out + static_cast<size_t>(oh) * s;
    const float* zh = z + static_cast<size_t>(h) * s;
    for (uint32_t j = 0; j < s; ++j) {
        const float no = yh[j] * r;
        const float gb = no * w[j];
        const float zc = zh[j];
        o[j] = gb * (zc / (1.0f + expf(-zc)));
    }
}

// Один блок на голову значения; потоки покрывают s. Порядок сложения как у host.
__global__ void gdn_kernel(float* state, uint32_t s, uint32_t hk, uint32_t hv, const float* q,
                           const float* k, const float* v, const float* decay, const float* beta,
                           float* out) {
    const uint32_t h = blockIdx.x;
    if (h >= hv) return;
    extern __shared__ float sh[];
    float* kv = sh;
    float* delta = sh + s;
    const uint32_t t = threadIdx.x;
    const uint32_t kh = h % hk;
    const float* qh = q + static_cast<size_t>(kh) * s;
    const float* kk = k + static_cast<size_t>(kh) * s;
    const float* vh = v + static_cast<size_t>(h) * s;
    float* S = state + static_cast<size_t>(h) * s * s;
    const float g = decay[h];
    const float b = beta[h];
    for (uint32_t j = t; j < s; j += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t i = 0; i < s; ++i) acc += S[static_cast<size_t>(i) * s + j] * kk[i];
        kv[j] = acc;
        delta[j] = (vh[j] - g * acc) * b;
    }
    __syncthreads();
    for (uint32_t i = t; i < s; i += blockDim.x) {
        const float ki = kk[i];
        float* row = S + static_cast<size_t>(i) * s;
        for (uint32_t j = 0; j < s; ++j) row[j] = g * row[j] + ki * delta[j];
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(static_cast<float>(s));
    for (uint32_t j = t; j < s; j += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t i = 0; i < s; ++i) acc += S[static_cast<size_t>(i) * s + j] * qh[i];
        out[static_cast<size_t>(h) * s + j] = acc * inv;
    }
}

}  // namespace

bool conv_push_cuda(float* d_hist, const float* d_qkv, float* d_tmp, uint32_t channels) {
    if (!d_hist || !d_qkv || !d_tmp || channels == 0) return false;
    const size_t two = 2ull * channels * sizeof(float);
    if (cudaMemcpy(d_tmp, d_hist + channels, two, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        return false;
    }
    if (cudaMemcpy(d_hist, d_tmp, two, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(d_hist + 2ull * channels, d_qkv, channels * sizeof(float),
                   cudaMemcpyDeviceToDevice) != cudaSuccess) {
        return false;
    }
    return true;
}

bool gdn_gate_cuda(const float* d_y, const float* d_z, const float* d_weight, float* d_out,
                   uint32_t hv, uint32_t hk, uint32_t s, float eps) {
    if (!d_y || !d_z || !d_weight || !d_out || hv == 0 || hk == 0 || s == 0) return false;
    gdn_gate_kernel<<<(hv + 63) / 64, 64>>>(d_y, d_z, d_weight, d_out, hv, hk, s, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool conv_silu_cuda(const float* d_qkv, const float* d_cw, const float* d_hist, float* d_sil,
                    uint32_t channels) {
    if (!d_qkv || !d_cw || !d_hist || !d_sil || channels == 0) return false;
    conv_silu_kernel<<<(channels + 255) / 256, 256>>>(d_qkv, d_cw, d_hist, d_sil, channels);
    return cudaGetLastError() == cudaSuccess;
}

bool l2_norm_cuda(float* d_x, uint32_t groups, uint32_t s) {
    if (!d_x || groups == 0 || s == 0) return false;
    l2_kernel<<<(groups + 127) / 128, 128>>>(d_x, groups, s);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_f32_cuda(const float* d_w, uint32_t cols, uint32_t rows, const float* d_a,
                     float* d_out) {
    if (!d_w || !d_a || !d_out || rows == 0 || cols == 0) return false;
    matvec_f32_kernel<<<(rows + 127) / 128, 128>>>(d_w, cols, rows, d_a, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_f32_warp_cuda(const float* d_w, uint32_t cols, uint32_t rows, const float* d_a,
                         float* d_out) {
    if (!d_w || !d_a || !d_out || rows == 0 || cols == 0) return false;
    matvec_f32_warp_kernel<<<(rows * 32 + 127) / 128, 128>>>(d_w, cols, rows, d_a, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool decay_beta_cuda(const float* d_alpha, const float* d_beta_in, const float* d_dt,
                     const float* d_a, float* d_decay, float* d_beta, uint32_t n) {
    if (!d_alpha || !d_beta_in || !d_dt || !d_a || !d_decay || !d_beta || n == 0) return false;
    decay_beta_kernel<<<(n + 127) / 128, 128>>>(d_alpha, d_beta_in, d_dt, d_a, d_decay, d_beta, n);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_step_cuda(float* d_state, uint32_t s, uint32_t hk, uint32_t hv, const float* d_q,
                   const float* d_k, const float* d_v, const float* d_decay, const float* d_beta,
                   float* d_out) {
    if (!d_state || !d_q || !d_k || !d_v || !d_decay || !d_beta || !d_out || s == 0 || hv == 0 ||
        hk == 0) {
        return false;
    }
    const size_t shared = 2ull * s * sizeof(float);
    gdn_kernel<<<hv, 128, shared>>>(d_state, s, hk, hv, d_q, d_k, d_v, d_decay, d_beta, d_out);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace vela::rt

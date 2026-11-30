// Gated DeltaNet (qwen35, 48 SSM-слоёв из 64): один шаг рекуррентности, FP32.
//
// Состояние: S[h][i][j], h — голова значения (0..hv-1), i — ключевая ось (0..s-1),
// j — ось значения (0..s-1). Раскладка голов — как в движке до перестановки:
// h = khead + hk * vperk. После шага клиент обязан переставить h -> 3*khead + vperk
// перед проекцией ssm_out (см. layer.cpp).
//
// Математика (сверено с дампом Prism и docs/GDN_CONTRACT.md проекта Strata):
//   kv    = S^T k
//   delta = (v - g * kv) * beta
//   S     = g * S + k delta^T
//   o     = S^T q / sqrt(s)      (по обновлённому S)
// g и beta приходят уже посчитанными на голову.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace vela::rt {

struct GdnDims {
    uint32_t s = 128;  // размер головы и состояния
    uint32_t hk = 16;  // ключевых голов
    uint32_t hv = 48;  // голов значения
};

// q, k: [hk][s]; v, out: [hv][s]; decay, beta: [hv].
// kv_scratch, delta_scratch: [s].
inline void gdn_step(float* state, const GdnDims& d, const float* q, const float* k,
                     const float* v, const float* decay, const float* beta, float* out,
                     float* kv_scratch, float* delta_scratch) {
    const float inv = 1.0f / std::sqrt(static_cast<float>(d.s));
    const uint32_t s = d.s;
    for (uint32_t h = 0; h < d.hv; ++h) {
        const uint32_t kh = h % d.hk;
        const float* qh = q + static_cast<size_t>(kh) * s;
        const float* kk = k + static_cast<size_t>(kh) * s;
        const float* vh = v + static_cast<size_t>(h) * s;
        float* sh = state + static_cast<size_t>(h) * s * s;
        const float g = decay[h];
        const float b = beta[h];

        for (uint32_t j = 0; j < s; ++j) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < s; ++i) acc += sh[static_cast<size_t>(i) * s + j] * kk[i];
            kv_scratch[j] = acc;
            delta_scratch[j] = (vh[j] - g * acc) * b;
        }
        for (uint32_t i = 0; i < s; ++i) {
            const float ki = kk[i];
            float* row = sh + static_cast<size_t>(i) * s;
            for (uint32_t j = 0; j < s; ++j) row[j] = g * row[j] + ki * delta_scratch[j];
        }
        float* oh = out + static_cast<size_t>(h) * s;
        for (uint32_t j = 0; j < s; ++j) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < s; ++i) acc += sh[static_cast<size_t>(i) * s + j] * qh[i];
            oh[j] = acc * inv;
        }
    }
}

}  // namespace vela::rt

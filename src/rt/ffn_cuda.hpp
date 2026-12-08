// M4c: FFN-ядра GPU — Hadamard fold со знаками, SwiGLU, residual add.
#pragma once

#include <cstdint>

namespace vela::rt {

bool hadamard_fold_cuda(float* d_x, uint32_t width, const float* d_signs, uint32_t block_size);
// Знаки + FWHT + Q8_0 одним ядром: x остаётся свёрнутым, q/d – квантованная копия.
bool hadamard_fold_q8_cuda(float* d_x, uint32_t width, const float* d_signs, uint32_t block_size,
                           int8_t* d_q, float* d_scale);
bool swiglu_cuda(const float* d_gate, const float* d_up, float* d_sw, uint32_t n);
bool add_cuda(const float* d_a, const float* d_b, float* d_out, uint32_t n);

// Срез 5: token-major батч (n_batch строк по n элементов).
bool hadamard_fold_q8_batch_cuda(float* d_x, uint32_t width, const float* d_signs,
                                 uint32_t block_size, int8_t* d_q, float* d_scale,
                                 uint32_t n_batch);
// Срез 5: fused norm+fold+Q8: масштаб inv[b]*w[i] применяется при загрузке в FWHT.
bool hadamard_fold_q8_scaled_batch_cuda(float* d_x, uint32_t width, const float* d_signs,
                                        const float* d_w, const float* d_inv,
                                        uint32_t block_size, int8_t* d_q, float* d_scale,
                                        uint32_t n_batch);
bool swiglu_batch_cuda(const float* d_gate, const float* d_up, float* d_sw, uint32_t n,
                       uint32_t n_batch);
bool add_batch_cuda(const float* d_a, const float* d_b, float* d_out, uint32_t n,
                    uint32_t n_batch);
// Индекс максимума по каждой строке logits (n_batch строк по vocab).
bool argmax_batch_cuda(const float* d_logits, uint32_t vocab, uint32_t n_batch, uint32_t* d_out);

}  // namespace vela::rt

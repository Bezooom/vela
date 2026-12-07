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

}  // namespace vela::rt

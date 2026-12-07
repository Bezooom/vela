// CUDA-версия FWHT по блокам: те же бабочки, что у хоста.
#pragma once

#include <cstdint>

namespace vela::rt {

bool fwht_blocks_cuda(float* x, uint32_t width, uint32_t block_size);
// FWHT со знаками: x[i] *= signs[i] делается при загрузке в shared.
bool fwht_blocks_signed_cuda(float* x, uint32_t width, const float* signs, uint32_t block_size);
// Знаки + FWHT + Q8_0 по группам 32 одним ядром; block_size кратен 32.
bool fwht_fold_q8_cuda(float* x, uint32_t width, const float* signs, uint32_t block_size,
                       int8_t* q, float* d);

}  // namespace vela::rt

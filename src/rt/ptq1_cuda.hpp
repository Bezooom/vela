// CUDA-деквант PTQ1_0: те же байты, что у хоста, дают те же float.
#pragma once

#include <cstdint>

namespace vela::rt {

bool ptq1_dequant_cuda(const uint8_t* blocks, uint32_t nblocks, float* out);

// Деквант в уже выделенную видеопамять: blocks и out — device-указатели,
// без промежуточных аллокаций. out может указывать на смещение внутри страницы.
bool ptq1_dequant_cuda_into(const uint8_t* d_blocks, uint32_t nblocks, float* d_out);

}  // namespace vela::rt

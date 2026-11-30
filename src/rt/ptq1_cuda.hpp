// CUDA-деквант PTQ1_0: те же байты, что у хоста, дают те же float.
#pragma once

#include <cstdint>

namespace vela::rt {

bool ptq1_dequant_cuda(const uint8_t* blocks, uint32_t nblocks, float* out);

}  // namespace vela::rt

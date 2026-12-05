// M4c: PTQ1_0 matvec на GPU (device-указатели, без трансферов внутри).
#pragma once

#include <cstdint>

namespace vela::rt {

bool matvec_ptq1_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                      const int8_t* d_aq, const float* d_ad, float* d_out);

}  // namespace vela::rt

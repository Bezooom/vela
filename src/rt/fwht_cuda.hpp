// CUDA-версия FWHT по блокам: те же бабочки, что у хоста.
#pragma once

#include <cstdint>

namespace vela::rt {

bool fwht_blocks_cuda(float* x, uint32_t width, uint32_t block_size);

}  // namespace vela::rt

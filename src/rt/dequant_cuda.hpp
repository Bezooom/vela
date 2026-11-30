// CUDA-деквант NVFP4/MXFP8. Контракт один с хостом: те же байты дают те же float.
#pragma once

#include <cstdint>

namespace vela::rt {

// out — rows*cols float, пишет ядро. Возвращает false на ошибке CUDA/аргументов.
bool dequant_nvfp4_cuda(const uint8_t* codes, const uint8_t* scales, uint32_t rows, uint32_t cols,
                        float outer, float* out);
bool dequant_mxfp8_cuda(const uint8_t* values, const uint8_t* scales, uint32_t rows, uint32_t cols,
                        float* out);

}  // namespace vela::rt

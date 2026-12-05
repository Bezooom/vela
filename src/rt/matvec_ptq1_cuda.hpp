// M4c: PTQ1_0 matvec на GPU (device-указатели, без трансферов внутри).
#pragma once

#include <cstdint>

namespace vela::rt {

bool matvec_ptq1_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                      const int8_t* d_aq, const float* d_ad, float* d_out);

// Вариант с делением строки на 4 нити: выше занятость на формах с малым числом строк.
bool matvec_ptq1_split4_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                             const int8_t* d_aq, const float* d_ad, float* d_out);

// Q8_0-квантование активации на GPU: d_q – cols байт, d_scale – cols/32 float.
bool quantize_q8_cuda(const float* d_x, int8_t* d_q, float* d_scale, uint32_t cols);

}  // namespace vela::rt

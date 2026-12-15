// M4c: PTQ1_0 matvec на GPU (device-указатели, без трансферов внутри).
#pragma once

#include <cstdint>

namespace vela::rt {

bool matvec_ptq1_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                      const int8_t* d_aq, const float* d_ad, float* d_out);

// Строка делится на 4 нити, декод тритов через LUT и `__dp4a`: рабочая версия сессии.
bool matvec_ptq1_split4_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                             const int8_t* d_aq, const float* d_ad, float* d_out);

// Предикат предыдущей версии: трит считается арифметикой без LUT, float-MAC на элемент.
// Оставлен для сверки с dp4a-путём на тех же байтах.
bool matvec_ptq1_split4_ref_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                 const int8_t* d_aq, const float* d_ad, float* d_out);

// Чанк 8 токенов: вес читается и декодируется один раз на восемь активаций.
// Раскладка token-major: aq + t*cols, ad + t*cols/32, out + t*rows.
bool matvec_ptq1_gemm8_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                           const int8_t* d_aq, const float* d_ad, float* d_out);

// Бакет по числу токенов: N = 1, 2, 4 или 8 (наименьший, покрывающий n). Тот же порядок
// сложения, что у split4; хвостовые слоты читаются, но не используются.
bool matvec_ptq1_gemm_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                           const int8_t* d_aq, const float* d_ad, float* d_out, uint32_t n);
// Срез 5: 8 токенов, 2 строки x 4 токена на поток, декод шарится между sub-потоками.
bool matvec_ptq1_gemm8_row2_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                 const int8_t* d_aq, const float* d_ad, float* d_out, uint32_t rb);

// Split-K по столбцам для n=8: одна сетка (rows/64, splits), частичные суммы
// в d_partial [splits][8][rows], затем редукция. cols % 512 == 0,
// (cols/512) % splits == 0, rows % 64 == 0.
bool matvec_ptq1_gemm8_splitk_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                   const int8_t* d_aq, const float* d_ad, float* d_out,
                                   float* d_partial, uint32_t splits);

// 16 токенов за одно чтение весов (две группы по 8 в одном проходе, sub=0..3).
bool matvec_ptq1_gemm16_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                             const int8_t* d_aq, const float* d_ad, float* d_out);
// Split-K по столбцам для n=16: частичные [splits][16][rows] + редукция.
bool matvec_ptq1_gemm16_splitk_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                    const int8_t* d_aq, const float* d_ad, float* d_out,
                                    float* d_partial, uint32_t splits);
// 32 токена x 64 строки через WMMA s8 -> int32; split-K partial [splits][32][rows].
bool matvec_ptq1_gemm32_wmma_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                  const int8_t* d_aq, const float* d_ad, float* d_out);
bool matvec_ptq1_gemm32_wmma_splitk_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                         const int8_t* d_aq, const float* d_ad, float* d_out,
                                         float* d_partial, uint32_t splits);
// 64 токена x 64 строки через WMMA s8->s32; partial [splits][64][rows].
bool matvec_ptq1_gemm64_wmma_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                  const int8_t* d_aq, const float* d_ad, float* d_out);
bool matvec_ptq1_gemm64_wmma_splitk_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                         const int8_t* d_aq, const float* d_ad, float* d_out,
                                         float* d_partial, uint32_t splits);
// Раздельные запуск и редукция split-K gemm8 (для суб-профиля PROF_GEMM).
bool matvec_ptq1_gemm8_splitk_part_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                        const int8_t* d_aq, const float* d_ad, float* d_partial,
                                        uint32_t splits);
bool matvec_ptq1_gemm8_reduce_cuda(const float* d_partial, float* d_out, uint32_t rows,
                                   uint32_t splits);
// Q8_0-квантование активации на GPU: d_q – cols байт, d_scale – cols/32 float.
bool quantize_q8_cuda(const float* d_x, int8_t* d_q, float* d_scale, uint32_t cols);

}  // namespace vela::rt

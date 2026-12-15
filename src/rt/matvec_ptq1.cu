// M4c: PTQ1_0 matvec на GPU. Та же семантика, что host matvec_q8: активация
// квантуется в Q8_0 блоками 32, веса деквантятся PTQ1-блоком 128 на лету.
#include <rt/matvec_ptq1_cuda.hpp>
#include <rt/ptq1.hpp>
#include <rt/stream.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

namespace vela::rt {
namespace {

__device__ __forceinline__ float d_f16(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            uint32_t m = man;
            while ((m & 0x400) == 0) {
                m <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((m & 0x3FF) << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    return __uint_as_float(bits);
}

// 28 байт -> 4 частичных суммы по 32, порядок как у host matvec_q8.
__device__ __forceinline__ void ptq1_block_dot(const uint8_t* blk, const int8_t* aq, float p[4]) {
    const float d = d_f16(static_cast<uint16_t>(blk[26] | (blk[27] << 8)));
    const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    uint32_t o = 0;
    for (uint32_t s = 0; s < 2; ++s) {
        const uint32_t c = s == 0 ? 16u : 8u;
        const uint32_t j = s == 0 ? 0u : 16u;
        for (uint32_t n = 0; n < 5; ++n) {
            for (uint32_t m = 0; m < c; ++m) {
                const uint8_t q = static_cast<uint8_t>(blk[j + m] * pow3[n]);
                const int xi = (static_cast<uint16_t>(q) * 3u) >> 8;
                p[o >> 5] += static_cast<float>(xi - 1) * d * static_cast<float>(aq[o]);
                ++o;
            }
        }
    }
    for (uint32_t n = 0; n < 4; ++n) {
        for (uint32_t h = 0; h < 2; ++h) {
            const uint8_t q = static_cast<uint8_t>(blk[24 + h] * pow3[n]);
            const int xi = (static_cast<uint16_t>(q) * 3u) >> 8;
            p[o >> 5] += static_cast<float>(xi - 1) * d * static_cast<float>(aq[o]);
            ++o;
        }
    }
}

// Одна нить на строку: порядок сложения совпадает с host, поэтому результат бит-в-бит.
__global__ void matvec_ptq1_kernel(const uint8_t* blocks, uint32_t cols, uint32_t rows,
                                   const int8_t* aq, const float* ad, float* out) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const uint64_t w_row = static_cast<uint64_t>(cols / kPtq1Group) * kPtq1BlockBytes;
    const uint8_t* row = blocks + static_cast<uint64_t>(r) * w_row;
    float acc = 0.0f;
    for (uint32_t pb = 0; pb < cols / kPtq1Group; ++pb) {
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ptq1_block_dot(row + static_cast<uint64_t>(pb) * kPtq1BlockBytes, aq + pb * kPtq1Group, p);
        acc += p[0] * ad[pb * 4 + 0];
        acc += p[1] * ad[pb * 4 + 1];
        acc += p[2] * ad[pb * 4 + 2];
        acc += p[3] * ad[pb * 4 + 3];
    }
    out[r] = acc;
}

// Строка делится на 4 части между нитями; 32 строки на блок 128 нитей. Больше блоков,
// чем в «нить на строку», поэтому занятость SM выше на формах с малым числом строк.
__global__ void matvec_ptq1_split4_kernel(const uint8_t* blocks, uint32_t cols, uint32_t rows,
                                          const int8_t* aq, const float* ad, float* out) {
    const uint32_t lane = threadIdx.x & 3u;
    const uint32_t r = blockIdx.x * 32u + (threadIdx.x >> 2);
    if (r >= rows) return;
    const uint32_t nblk = cols / kPtq1Group;
    const uint8_t* row = blocks + static_cast<uint64_t>(r) * nblk * kPtq1BlockBytes;
    float acc = 0.0f;
    for (uint32_t pb = lane; pb < nblk; pb += 4) {
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ptq1_block_dot(row + static_cast<uint64_t>(pb) * kPtq1BlockBytes, aq + pb * kPtq1Group, p);
        acc += p[0] * ad[pb * 4 + 0];
        acc += p[1] * ad[pb * 4 + 1];
        acc += p[2] * ad[pb * 4 + 2];
        acc += p[3] * ad[pb * 4 + 3];
    }
    __shared__ float sm[32][4];
    sm[threadIdx.x >> 2][lane] = acc;
    __syncthreads();
    if (lane == 0) {
        out[r] = sm[threadIdx.x >> 2][0] + sm[threadIdx.x >> 2][1] +
                 sm[threadIdx.x >> 2][2] + sm[threadIdx.x >> 2][3];
    }
}

// dp4a-путь: блок читается семью u32, трит считается арифметикой без LUT.
// Сумма по группе 32 накапливается в int32 (точно), затем умножается на d*ad один раз.
// Меряно: LUT в shared и побайтовые загрузки давали 185 ГБ/с, этот вариант - 566 ГБ/с
// на голове 5120x248320 (полоса HBM 936 ГБ/с).
__device__ __forceinline__ uint32_t pack4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ int8_t trit(uint32_t b, uint32_t n) {
    constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
    const uint8_t q = static_cast<uint8_t>(b * kPow3[n]);
    return static_cast<int8_t>(static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1);
}

__global__ void matvec_ptq1_dp4a_kernel(const uint8_t* blocks, uint32_t cols, uint32_t rows,
                                        const int8_t* aq, const float* ad, float* out) {
    const uint32_t lane = threadIdx.x & 3u;
    const uint32_t r = blockIdx.x * 32u + (threadIdx.x >> 2);
    if (r >= rows) return;
    const uint32_t nblk = cols / kPtq1Group;
    const uint8_t* row = blocks + static_cast<uint64_t>(r) * nblk * kPtq1BlockBytes;
    float acc = 0.0f;
    for (uint32_t pb = lane; pb < nblk; pb += 4) {
        const uint32_t* w =
            reinterpret_cast<const uint32_t*>(row + static_cast<uint64_t>(pb) * kPtq1BlockBytes);
        const int8_t* qa = aq + static_cast<uint64_t>(pb) * kPtq1Group;
        int32_t p[4] = {0, 0, 0, 0};
        uint32_t bw[4][4];
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t x = __ldg(&w[i]);
            bw[i][0] = x & 0xFF;
            bw[i][1] = (x >> 8) & 0xFF;
            bw[i][2] = (x >> 16) & 0xFF;
            bw[i][3] = x >> 24;
        }
        // Стадия 16 байт: элементы 16*n + 4*i .. +3.
        for (uint32_t n = 0; n < 5; ++n) {
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t x = pack4(trit(bw[i][0], n), trit(bw[i][1], n), trit(bw[i][2], n),
                                         trit(bw[i][3], n));
                const int32_t a = *reinterpret_cast<const int32_t*>(qa + 16 * n + 4 * i);
                p[n >> 1] = __dp4a(static_cast<int32_t>(x), a, p[n >> 1]);
            }
        }
        // Стадия 8 байт: элементы 80 + 8*n + 4*i.
        for (uint32_t n = 0; n < 5; ++n) {
            for (uint32_t i = 0; i < 2; ++i) {
                const uint32_t xw = w[4 + i];
                const uint32_t x = pack4(trit(xw & 0xFF, n), trit((xw >> 8) & 0xFF, n),
                                         trit((xw >> 16) & 0xFF, n), trit(xw >> 24, n));
                const uint32_t o = 80 + 8 * n + 4 * i;
                const int32_t a = *reinterpret_cast<const int32_t*>(qa + o);
                p[o >> 5] = __dp4a(static_cast<int32_t>(x), a, p[o >> 5]);
            }
        }
        // qh: элементы 120 + 2*n + h, по два байта на четыре элемента.
        {
            const uint32_t w6 = w[6];
            const uint32_t qh0 = w6 & 0xFF, qh1 = (w6 >> 8) & 0xFF;
            const uint32_t x0 =
                pack4(trit(qh0, 0), trit(qh1, 0), trit(qh0, 1), trit(qh1, 1));
            const uint32_t x1 =
                pack4(trit(qh0, 2), trit(qh1, 2), trit(qh0, 3), trit(qh1, 3));
            p[3] = __dp4a(static_cast<int32_t>(x0),
                          *reinterpret_cast<const int32_t*>(qa + 120), p[3]);
            p[3] = __dp4a(static_cast<int32_t>(x1),
                          *reinterpret_cast<const int32_t*>(qa + 124), p[3]);
        }
        const uint16_t hbits = static_cast<uint16_t>(w[6] >> 16);
        const float d = __half2float(*reinterpret_cast<const __half*>(&hbits));
        const float* db = ad + static_cast<uint64_t>(pb) * 4;
        float t = static_cast<float>(p[0]) * db[0];
        t += static_cast<float>(p[1]) * db[1];
        t += static_cast<float>(p[2]) * db[2];
        t += static_cast<float>(p[3]) * db[3];
        acc += t * d;
    }
    __shared__ float sm[32][4];
    sm[threadIdx.x >> 2][lane] = acc;
    __syncthreads();
    if (lane == 0) {
        out[r] = sm[threadIdx.x >> 2][0] + sm[threadIdx.x >> 2][1] +
                 sm[threadIdx.x >> 2][2] + sm[threadIdx.x >> 2][3];
    }
}

// Чанк из N токенов (N = 1, 2, 4, 8): блок PTQ1 декодируется один раз и переиспользуется
// во всех N dp4a; порядок сложения тот же, что у split4, поэтому результат с ним совпадает.
// Раскладка: aq/ad token-major (aq + t*cols, ad + t*cols/32), out + t*rows.
template <uint32_t N, uint32_t RB = 32>
__global__ void matvec_ptq1_gemm_kernel(const uint8_t* __restrict__ blocks, uint32_t cols,
                                        uint32_t rows, const int8_t* __restrict__ aq,
                                        const float* __restrict__ ad, float* __restrict__ out) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 3u;
    const uint32_t r = blockIdx.x * RB + (tid >> 2);
    const uint32_t nblk = cols / kPtq1Group;
    const uint32_t ng = cols / 32u;
    const bool active = r < rows;
    const uint8_t* row =
        active ? blocks + static_cast<uint64_t>(r) * nblk * kPtq1BlockBytes : nullptr;
    // Четыре блока x N токенов активаций грузятся в shared один раз на 32 строки блока.
    // +4/+5 байт паддинга сдвигают банки: четыре lane читают разные блоки без конфликта.
    __shared__ __align__(16) int8_t saq[4][N][kPtq1Group + 4];
    __shared__ float sad[4][N][5];
    float acc[N] = {};
    const uint32_t groups = (nblk + 3u) / 4u;
    for (uint32_t k = 0; k < groups; ++k) {
        const uint32_t pbase = k * 4u;
        for (uint32_t u = tid; u < 4u * N * (kPtq1Group / 4u); u += blockDim.x) {
            const uint32_t b = u / (N * (kPtq1Group / 4u));
            const uint32_t rem = u % (N * (kPtq1Group / 4u));
            const uint32_t t = rem / (kPtq1Group / 4u);
            const uint32_t j = rem % (kPtq1Group / 4u);
            const uint32_t pb = pbase + b;
            int32_t v = 0;
            if (pb < nblk) {
                const int8_t* ap =
                    aq + static_cast<uint64_t>(t) * cols + static_cast<uint64_t>(pb) * kPtq1Group;
                v = *reinterpret_cast<const int32_t*>(ap + 4u * j);
            }
            *reinterpret_cast<int32_t*>(&saq[b][t][4u * j]) = v;
        }
        for (uint32_t u = tid; u < 4u * N * 4u; u += blockDim.x) {
            const uint32_t b = (u >> 2) / N;
            const uint32_t t = (u >> 2) % N;
            const uint32_t g = u & 3u;
            const uint32_t pb = pbase + b;
            sad[b][t][g] = pb < nblk
                               ? ad[static_cast<uint64_t>(t) * ng +
                                    static_cast<uint64_t>(pb) * 4u + g]
                               : 0.0f;
        }
        __syncthreads();
        const uint32_t b = lane;
        const uint32_t pb = pbase + b;
        if (active && pb < nblk) {
            const uint32_t* w =
            reinterpret_cast<const uint32_t*>(row + static_cast<uint64_t>(pb) * kPtq1BlockBytes);
        int32_t p[N][4] = {};
        uint32_t bw[4][4];
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t x = __ldg(&w[i]);
            bw[i][0] = x & 0xFF;
            bw[i][1] = (x >> 8) & 0xFF;
            bw[i][2] = (x >> 16) & 0xFF;
            bw[i][3] = x >> 24;
        }
        // Стадия 16 байт: элементы 16*n + 4*i .. +3.
        for (uint32_t n = 0; n < 5; ++n) {
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t x = pack4(trit(bw[i][0], n), trit(bw[i][1], n), trit(bw[i][2], n),
                                         trit(bw[i][3], n));
                const uint32_t o = 16 * n + 4 * i;
                const uint32_t g = o >> 5;  // номер 32-группы внутри блока, p[..][0..3]
                for (uint32_t t = 0; t < N; ++t) {
                    p[t][g] = __dp4a(
                        static_cast<int32_t>(x),
                        *reinterpret_cast<const int32_t*>(&saq[b][t][o]), p[t][g]);
                }
            }
        }
        // Стадия 8 байт: элементы 80 + 8*n + 4*i.
        for (uint32_t n = 0; n < 5; ++n) {
            for (uint32_t i = 0; i < 2; ++i) {
                const uint32_t xw = w[4 + i];
                const uint32_t x = pack4(trit(xw & 0xFF, n), trit((xw >> 8) & 0xFF, n),
                                         trit((xw >> 16) & 0xFF, n), trit(xw >> 24, n));
                const uint32_t o = 80 + 8 * n + 4 * i;
                const uint32_t g = o >> 5;
                for (uint32_t t = 0; t < N; ++t) {
                    p[t][g] = __dp4a(
                        static_cast<int32_t>(x),
                        *reinterpret_cast<const int32_t*>(&saq[b][t][o]), p[t][g]);
                }
            }
        }
        // qh: элементы 120 + 2*n + h.
        {
            const uint32_t w6 = w[6];
            const uint32_t qh0 = w6 & 0xFF, qh1 = (w6 >> 8) & 0xFF;
            const uint32_t x0 =
                pack4(trit(qh0, 0), trit(qh1, 0), trit(qh0, 1), trit(qh1, 1));
            const uint32_t x1 =
                pack4(trit(qh0, 2), trit(qh1, 2), trit(qh0, 3), trit(qh1, 3));
            const uint32_t g = 120u >> 5;
            for (uint32_t t = 0; t < N; ++t) {
                p[t][g] = __dp4a(static_cast<int32_t>(x0),
                                 *reinterpret_cast<const int32_t*>(&saq[b][t][120u]), p[t][g]);
                p[t][g] = __dp4a(static_cast<int32_t>(x1),
                                 *reinterpret_cast<const int32_t*>(&saq[b][t][124u]), p[t][g]);
            }
        }
        const uint16_t hbits = static_cast<uint16_t>(w[6] >> 16);
        const float d = __half2float(*reinterpret_cast<const __half*>(&hbits));
        for (uint32_t t = 0; t < N; ++t) {
            const float* db = &sad[b][t][0];
            float v = static_cast<float>(p[t][0]) * db[0];
            v += static_cast<float>(p[t][1]) * db[1];
            v += static_cast<float>(p[t][2]) * db[2];
            v += static_cast<float>(p[t][3]) * db[3];
            acc[t] += v * d;
        }
        }
        __syncthreads();
    }
    __shared__ float sm[RB][4][N];
    for (uint32_t t = 0; t < N; ++t) sm[threadIdx.x >> 2][lane][t] = acc[t];
    __syncthreads();
    if (active && lane == 0) {
        for (uint32_t t = 0; t < N; ++t) {
            out[static_cast<uint64_t>(t) * rows + r] =
                sm[threadIdx.x >> 2][0][t] + sm[threadIdx.x >> 2][1][t] +
                sm[threadIdx.x >> 2][2][t] + sm[threadIdx.x >> 2][3][t];
        }
    }
}

// Срез 5: 2 строки x 4 токена на поток. Декод PTQ1-весов делает только sub=0,
// sub=1 получает те же слова через __shfl_sync (width=8 = rp-группа), поэтому
// shared-активации читаются вдвое реже без дублирования декода.
// SWAR-декод 4 тритов слова: два 16-битных lane (байты 0/2 и 1/3), маска до
// умножения на 3 держит q = (byte*3^n) mod 256, затем один __byte_perm. Байты
// результата - xi из {0,1,2}; перевод в {-1,0,1} идёт после перестановки:
// (x + 0x7F) ^ 0x80, без переносов между байтами.
__device__ __forceinline__ uint32_t trit_word(uint32_t word, uint32_t stage) {
    constexpr uint32_t kMask = 0x00FF00FFu;
    constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
    const uint32_t p = kPow3[stage];
    const uint32_t a = (((word & kMask) * p) & kMask) * 3u;
    const uint32_t b = ((((word >> 8) & kMask) * p) & kMask) * 3u;
    const uint32_t x = __byte_perm(a, b, 0x7351);
    return (x + 0x7F7F7F7Fu) ^ 0x80808080u;
}

template <uint32_t RB>
// 4 блока/SM: ptxas укладывается в 64 регистра без спиллов, rb64 0,070
// против 0,078 при 80 регистрах и 3 блоках.
__global__ __launch_bounds__(256, 4) void matvec_ptq1_gemm8_row2_kernel(
    const uint8_t* __restrict__ blocks, uint32_t cols, uint32_t col_chunk,
                                              uint32_t rows, const int8_t* __restrict__ aq,
                                              const float* __restrict__ ad,
                                              float* __restrict__ out) {
    constexpr uint32_t N = 8;
    constexpr uint32_t mask = 0xffffffffu;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 3u;
    const uint32_t sub = (tid >> 2) & 1u;
    const uint32_t rp = tid >> 3;
    const uint32_t r0 = blockIdx.x * RB + rp * 2u;
    const uint32_t r1 = r0 + 1u;
    const uint32_t sp = blockIdx.y;
    const uint32_t col_lo = sp * col_chunk;
    const uint32_t nblk = col_chunk / kPtq1Group;
    const uint32_t nblk_all = cols / kPtq1Group;
    const uint32_t ng = cols / 32u;
    // rows кратен RB, cols кратен 512 (проверка в обёртке): все 4 блока группы валидны.
    const uint8_t* row0 = blocks + static_cast<uint64_t>(r0) * nblk_all * kPtq1BlockBytes +
                          static_cast<uint64_t>(col_lo / kPtq1Group) * kPtq1BlockBytes;
    const uint8_t* row1 = blocks + static_cast<uint64_t>(r1) * nblk_all * kPtq1BlockBytes +
                          static_cast<uint64_t>(col_lo / kPtq1Group) * kPtq1BlockBytes;
    float* obase = out + static_cast<uint64_t>(sp) * 8ull * rows;
    __shared__ __align__(16) int8_t saq[4][N][kPtq1Group + 4];
    __shared__ float sad[4][N][5];
    float acc[2][4] = {};
    const uint32_t groups = nblk / 4u;
    for (uint32_t k = 0; k < groups; ++k) {
        const uint32_t pbase = k * 4u;
        for (uint32_t u = tid; u < 4u * N * (kPtq1Group / 4u); u += blockDim.x) {
            const uint32_t b = u / (N * (kPtq1Group / 4u));
            const uint32_t rem = u % (N * (kPtq1Group / 4u));
            const uint32_t t = rem / (kPtq1Group / 4u);
            const uint32_t j = rem % (kPtq1Group / 4u);
            const uint32_t pb = pbase + b;
            const int8_t* ap = aq + static_cast<uint64_t>(t) * cols +
                               static_cast<uint64_t>(col_lo / kPtq1Group + pb) * kPtq1Group;
            const int32_t v = *reinterpret_cast<const int32_t*>(ap + 4u * j);
            *reinterpret_cast<int32_t*>(&saq[b][t][4u * j]) = v;
        }
        for (uint32_t u = tid; u < 4u * N * 4u; u += blockDim.x) {
            const uint32_t b = (u >> 2) / N;
            const uint32_t t = (u >> 2) % N;
            const uint32_t g = u & 3u;
            const uint32_t pb = pbase + b;
            sad[b][t][g] = ad[static_cast<uint64_t>(t) * ng +
                              static_cast<uint64_t>(col_lo / kPtq1Group + pb) * 4u + g];
        }
        __syncthreads();
        const uint32_t pb = pbase + lane;
        const uint32_t* w0 =
            reinterpret_cast<const uint32_t*>(row0 + static_cast<uint64_t>(pb) * kPtq1BlockBytes);
        const uint32_t* w1 =
            reinterpret_cast<const uint32_t*>(row1 + static_cast<uint64_t>(pb) * kPtq1BlockBytes);
        int32_t p[2][4][4] = {};
#pragma unroll
        for (uint32_t n = 0; n < 5; ++n) {
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t o = 16 * n + 4 * i;
                const uint32_t g = o >> 5;
                const uint32_t* ws = sub ? w1 : w0;
                const uint32_t xo = trit_word(__ldg(&ws[i]), n);
                const uint32_t xm = __shfl_xor_sync(mask, xo, 4);
                const uint32_t x0 = sub == 0 ? xo : xm;
                const uint32_t x1 = sub == 0 ? xm : xo;
#pragma unroll
                for (uint32_t u = 0; u < 4; ++u) {
                    const int32_t av =
                        *reinterpret_cast<const int32_t*>(&saq[lane][sub * 4u + u][o]);
                    p[0][u][g] = __dp4a(static_cast<int32_t>(x0), av, p[0][u][g]);
                    p[1][u][g] = __dp4a(static_cast<int32_t>(x1), av, p[1][u][g]);
                }
            }
        }
#pragma unroll
        for (uint32_t n = 0; n < 5; ++n) {
#pragma unroll
            for (uint32_t i = 0; i < 2; ++i) {
                const uint32_t o = 80 + 8 * n + 4 * i;
                const uint32_t g = o >> 5;
                const uint32_t* ws = sub ? w1 : w0;
                const uint32_t xo = trit_word(__ldg(&ws[4 + i]), n);
                const uint32_t xm = __shfl_xor_sync(mask, xo, 4);
                const uint32_t x0 = sub == 0 ? xo : xm;
                const uint32_t x1 = sub == 0 ? xm : xo;
#pragma unroll
                for (uint32_t u = 0; u < 4; ++u) {
                    const int32_t av =
                        *reinterpret_cast<const int32_t*>(&saq[lane][sub * 4u + u][o]);
                    p[0][u][g] = __dp4a(static_cast<int32_t>(x0), av, p[0][u][g]);
                    p[1][u][g] = __dp4a(static_cast<int32_t>(x1), av, p[1][u][g]);
                }
            }
        }
        {
            const uint32_t* ws = sub ? w1 : w0;
            const uint32_t w6 = __ldg(&ws[6]);
            const uint32_t qh0 = w6 & 0xFF, qh1 = (w6 >> 8) & 0xFF;
            const uint32_t a0 = pack4(trit(qh0, 0), trit(qh1, 0), trit(qh0, 1), trit(qh1, 1));
            const uint32_t a1 = pack4(trit(qh0, 2), trit(qh1, 2), trit(qh0, 3), trit(qh1, 3));
            const uint16_t hb = static_cast<uint16_t>(w6 >> 16);
            const float ds = __half2float(*reinterpret_cast<const __half*>(&hb));
            const uint32_t m0 = __shfl_xor_sync(mask, a0, 4);
            const uint32_t m1 = __shfl_xor_sync(mask, a1, 4);
            const float dm = __shfl_xor_sync(mask, ds, 4);
            const uint32_t x00 = sub == 0 ? a0 : m0;
            const uint32_t x01 = sub == 0 ? a1 : m1;
            const uint32_t x10 = sub == 0 ? m0 : a0;
            const uint32_t x11 = sub == 0 ? m1 : a1;
            const float d0 = sub == 0 ? ds : dm;
            const float d1 = sub == 0 ? dm : ds;
            const uint32_t g = 120u >> 5;
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                const int32_t av0 =
                    *reinterpret_cast<const int32_t*>(&saq[lane][sub * 4u + u][120u]);
                const int32_t av1 =
                    *reinterpret_cast<const int32_t*>(&saq[lane][sub * 4u + u][124u]);
                p[0][u][g] = __dp4a(static_cast<int32_t>(x00), av0, p[0][u][g]);
                p[0][u][g] = __dp4a(static_cast<int32_t>(x01), av1, p[0][u][g]);
                p[1][u][g] = __dp4a(static_cast<int32_t>(x10), av0, p[1][u][g]);
                p[1][u][g] = __dp4a(static_cast<int32_t>(x11), av1, p[1][u][g]);
            }
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                const float* db = &sad[lane][sub * 4u + u][0];
                float v = static_cast<float>(p[0][u][0]) * db[0];
                v += static_cast<float>(p[0][u][1]) * db[1];
                v += static_cast<float>(p[0][u][2]) * db[2];
                v += static_cast<float>(p[0][u][3]) * db[3];
                acc[0][u] += v * d0;
                float w = static_cast<float>(p[1][u][0]) * db[0];
                w += static_cast<float>(p[1][u][1]) * db[1];
                w += static_cast<float>(p[1][u][2]) * db[2];
                w += static_cast<float>(p[1][u][3]) * db[3];
                acc[1][u] += w * d1;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t rr = 0; rr < 2; ++rr) {
        const uint32_t row = rr == 0 ? r0 : r1;
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) {
            const float v = acc[rr][u];
            const float b1 = __shfl_down_sync(mask, v, 1);
            const float b2 = __shfl_down_sync(mask, v, 2);
            const float b3 = __shfl_down_sync(mask, v, 3);
            if (lane == 0) {
                obase[static_cast<uint64_t>(sub * 4u + u) * rows + row] = ((v + b1) + b2) + b3;
            }
        }
    }
}


// 16 токенов за одно чтение весов: 4 sub-потока на пару строк (4 подгруппы по 4
// токена), декод PTQ1-слов шарится через __shfl_sync; арифметика на токен та же,
// что у gemm8_row2 (тот же порядок dp4a и float-аккумуляции), поэтому bit-exact.
template <uint32_t RB>
__global__ __launch_bounds__(256, 3) void matvec_ptq1_gemm16_row2_kernel(
    const uint8_t* __restrict__ blocks, uint32_t cols, uint32_t col_chunk,
    uint32_t rows, const int8_t* __restrict__ aq, const float* __restrict__ ad,
    float* __restrict__ out) {
    constexpr uint32_t N = 16;
    constexpr uint32_t mask = 0xffffffffu;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 3u;
    const uint32_t sub = (tid >> 2) & 3u;
    const uint32_t rp = tid >> 4;
    const uint32_t r0 = blockIdx.x * RB + rp * 2u;
    const uint32_t r1 = r0 + 1u;
    const uint32_t sp = blockIdx.y;
    const uint32_t col_lo = sp * col_chunk;
    const uint32_t nblk = col_chunk / kPtq1Group;
    const uint32_t nblk_all = cols / kPtq1Group;
    const uint32_t ng = cols / 32u;
    const uint8_t* row0 = blocks + static_cast<uint64_t>(r0) * nblk_all * kPtq1BlockBytes +
                          static_cast<uint64_t>(col_lo / kPtq1Group) * kPtq1BlockBytes;
    const uint8_t* row1 = blocks + static_cast<uint64_t>(r1) * nblk_all * kPtq1BlockBytes +
                          static_cast<uint64_t>(col_lo / kPtq1Group) * kPtq1BlockBytes;
    float* obase = out + static_cast<uint64_t>(sp) * 16ull * rows;
    __shared__ __align__(16) int8_t saq[4][N][kPtq1Group + 4];
    __shared__ float sad[4][N][5];
    float acc[2][4] = {};
    const uint32_t groups = nblk / 4u;
    for (uint32_t k = 0; k < groups; ++k) {
        const uint32_t pbase = k * 4u;
        for (uint32_t u = tid; u < 4u * N * (kPtq1Group / 4u); u += blockDim.x) {
            const uint32_t b = u / (N * (kPtq1Group / 4u));
            const uint32_t rem = u % (N * (kPtq1Group / 4u));
            const uint32_t t = rem / (kPtq1Group / 4u);
            const uint32_t j = rem % (kPtq1Group / 4u);
            const uint32_t pb = pbase + b;
            const int8_t* ap = aq + static_cast<uint64_t>(t) * cols +
                               static_cast<uint64_t>(col_lo / kPtq1Group + pb) * kPtq1Group;
            const int32_t v = *reinterpret_cast<const int32_t*>(ap + 4u * j);
            *reinterpret_cast<int32_t*>(&saq[b][t][4u * j]) = v;
        }
        for (uint32_t u = tid; u < 4u * N * 4u; u += blockDim.x) {
            const uint32_t b = (u >> 2) / N;
            const uint32_t t = (u >> 2) % N;
            const uint32_t g = u & 3u;
            const uint32_t pb = pbase + b;
            sad[b][t][g] = ad[static_cast<uint64_t>(t) * ng +
                              static_cast<uint64_t>(col_lo / kPtq1Group + pb) * 4u + g];
        }
        __syncthreads();
        const uint32_t pb = pbase + lane;
        const uint32_t* w0 =
            reinterpret_cast<const uint32_t*>(row0 + static_cast<uint64_t>(pb) * kPtq1BlockBytes);
        const uint32_t* w1 =
            reinterpret_cast<const uint32_t*>(row1 + static_cast<uint64_t>(pb) * kPtq1BlockBytes);
        int32_t p[2][4][4] = {};
#pragma unroll
        for (uint32_t n = 0; n < 5; ++n) {
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t o = 16 * n + 4 * i;
                const uint32_t g = o >> 5;
                const uint32_t xo = trit_word(__ldg(&((sub & 1u) ? w1 : w0)[i]), n);
                const uint32_t xm = __shfl_xor_sync(mask, xo, 4);
                const uint32_t x0 = (sub & 1u) ? xm : xo;
                const uint32_t x1 = (sub & 1u) ? xo : xm;
#pragma unroll
                for (uint32_t u = 0; u < 4; ++u) {
                    const int32_t av =
                        *reinterpret_cast<const int32_t*>(&saq[lane][sub * 4u + u][o]);
                    p[0][u][g] = __dp4a(static_cast<int32_t>(x0), av, p[0][u][g]);
                    p[1][u][g] = __dp4a(static_cast<int32_t>(x1), av, p[1][u][g]);
                }
            }
        }
#pragma unroll
        for (uint32_t n = 0; n < 5; ++n) {
#pragma unroll
            for (uint32_t i = 0; i < 2; ++i) {
                const uint32_t o = 80 + 8 * n + 4 * i;
                const uint32_t g = o >> 5;
                const uint32_t xo = trit_word(__ldg(&((sub & 1u) ? w1 : w0)[4 + i]), n);
                const uint32_t xm = __shfl_xor_sync(mask, xo, 4);
                const uint32_t x0 = (sub & 1u) ? xm : xo;
                const uint32_t x1 = (sub & 1u) ? xo : xm;
#pragma unroll
                for (uint32_t u = 0; u < 4; ++u) {
                    const int32_t av =
                        *reinterpret_cast<const int32_t*>(&saq[lane][sub * 4u + u][o]);
                    p[0][u][g] = __dp4a(static_cast<int32_t>(x0), av, p[0][u][g]);
                    p[1][u][g] = __dp4a(static_cast<int32_t>(x1), av, p[1][u][g]);
                }
            }
        }
        {
            const uint32_t w6 = __ldg(&((sub & 1u) ? w1 : w0)[6]);
            const uint32_t qh0 = w6 & 0xFF, qh1 = (w6 >> 8) & 0xFF;
            const uint32_t a0 = pack4(trit(qh0, 0), trit(qh1, 0), trit(qh0, 1), trit(qh1, 1));
            const uint32_t a1 = pack4(trit(qh0, 2), trit(qh1, 2), trit(qh0, 3), trit(qh1, 3));
            const uint16_t hb = static_cast<uint16_t>(w6 >> 16);
            const float ds = __half2float(*reinterpret_cast<const __half*>(&hb));
            const uint32_t m0 = __shfl_xor_sync(mask, a0, 4);
            const uint32_t m1 = __shfl_xor_sync(mask, a1, 4);
            const float dm = __shfl_xor_sync(mask, ds, 4);
            const uint32_t x00 = (sub & 1u) ? m0 : a0;
            const uint32_t x01 = (sub & 1u) ? m1 : a1;
            const uint32_t x10 = (sub & 1u) ? a0 : m0;
            const uint32_t x11 = (sub & 1u) ? a1 : m1;
            const float d0 = (sub & 1u) ? dm : ds;
            const float d1 = (sub & 1u) ? ds : dm;
            const uint32_t g = 120u >> 5;
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                const int32_t av0 =
                    *reinterpret_cast<const int32_t*>(&saq[lane][sub * 4u + u][120u]);
                const int32_t av1 =
                    *reinterpret_cast<const int32_t*>(&saq[lane][sub * 4u + u][124u]);
                p[0][u][g] = __dp4a(static_cast<int32_t>(x00), av0, p[0][u][g]);
                p[0][u][g] = __dp4a(static_cast<int32_t>(x01), av1, p[0][u][g]);
                p[1][u][g] = __dp4a(static_cast<int32_t>(x10), av0, p[1][u][g]);
                p[1][u][g] = __dp4a(static_cast<int32_t>(x11), av1, p[1][u][g]);
            }
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                const float* db = &sad[lane][sub * 4u + u][0];
                float v = static_cast<float>(p[0][u][0]) * db[0];
                v += static_cast<float>(p[0][u][1]) * db[1];
                v += static_cast<float>(p[0][u][2]) * db[2];
                v += static_cast<float>(p[0][u][3]) * db[3];
                acc[0][u] += v * d0;
                float w = static_cast<float>(p[1][u][0]) * db[0];
                w += static_cast<float>(p[1][u][1]) * db[1];
                w += static_cast<float>(p[1][u][2]) * db[2];
                w += static_cast<float>(p[1][u][3]) * db[3];
                acc[1][u] += w * d1;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t rr = 0; rr < 2; ++rr) {
        const uint32_t row = rr == 0 ? r0 : r1;
#pragma unroll
        for (uint32_t u = 0; u < 4; ++u) {
            const float v = acc[rr][u];
            const float b1 = __shfl_down_sync(mask, v, 1);
            const float b2 = __shfl_down_sync(mask, v, 2);
            const float b3 = __shfl_down_sync(mask, v, 3);
            if (lane == 0) {
                obase[static_cast<uint64_t>(sub * 4u + u) * rows + row] = ((v + b1) + b2) + b3;
            }
        }
    }
}

}  // namespace

bool matvec_ptq1_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                      const int8_t* d_aq, const float* d_ad, float* d_out) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || rows == 0 || cols == 0 || cols % 32 != 0) {
        return false;
    }
    matvec_ptq1_kernel<<<(rows + 31) / 32, 32, 0, rt_stream()>>>(d_blocks, cols, rows, d_aq, d_ad, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_ptq1_split4_ref_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                 const int8_t* d_aq, const float* d_ad, float* d_out) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || rows == 0 || cols == 0 || cols % kPtq1Group != 0) {
        return false;
    }
    matvec_ptq1_split4_kernel<<<(rows + 31) / 32, 128, 0, rt_stream()>>>(d_blocks, cols, rows, d_aq, d_ad, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_ptq1_split4_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                            const int8_t* d_aq, const float* d_ad, float* d_out) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || rows == 0 || cols == 0 || cols % kPtq1Group != 0) {
        return false;
    }
    matvec_ptq1_dp4a_kernel<<<(rows + 31) / 32, 128, 0, rt_stream()>>>(d_blocks, cols, rows, d_aq, d_ad, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_ptq1_gemm8_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                           const int8_t* d_aq, const float* d_ad, float* d_out) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || rows == 0 || cols == 0 ||
        cols % kPtq1Group != 0) {
        return false;
    }
    matvec_ptq1_gemm_kernel<8><<<(rows + 31) / 32, 128, 0, rt_stream()>>>(
        d_blocks, cols, rows, d_aq, d_ad, d_out);
    return cudaGetLastError() == cudaSuccess;
}


bool matvec_ptq1_gemm_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                           const int8_t* d_aq, const float* d_ad, float* d_out, uint32_t n) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || rows == 0 || cols == 0 ||
        cols % kPtq1Group != 0 || n == 0 || n > 8) {
        return false;
    }
    const uint32_t threads = (rows + 31) / 32;
    if (n <= 1) {
        matvec_ptq1_gemm_kernel<1><<<threads, 128, 0, rt_stream()>>>(d_blocks, cols, rows, d_aq,
                                                                    d_ad, d_out);
    } else if (n <= 2) {
        matvec_ptq1_gemm_kernel<2><<<threads, 128, 0, rt_stream()>>>(d_blocks, cols, rows, d_aq,
                                                                    d_ad, d_out);
    } else if (n <= 4) {
        matvec_ptq1_gemm_kernel<4><<<threads, 128, 0, rt_stream()>>>(d_blocks, cols, rows, d_aq,
                                                                    d_ad, d_out);
    } else if (rows % 64 == 0 && cols % 512 == 0) {
        // 2 строки x 4 токена, SWAR-декод: rb64 0,126 на паре 16 токенов
        // против 0,130 у rb32 и 0,146 у прежнего скалярного декода.
        matvec_ptq1_gemm8_row2_kernel<64><<<rows / 64, 256, 0, rt_stream()>>>(
            d_blocks, cols, cols, rows, d_aq, d_ad, d_out);
    } else {
        matvec_ptq1_gemm_kernel<8, 64><<<(rows + 63) / 64, 256, 0, rt_stream()>>>(
            d_blocks, cols, rows, d_aq, d_ad, d_out);
    }
    return cudaGetLastError() == cudaSuccess;
}


bool matvec_ptq1_gemm8_row2_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                 const int8_t* d_aq, const float* d_ad, float* d_out,
                                 uint32_t rb) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || rows == 0 || cols == 0 ||
        cols % kPtq1Group != 0 || (rb != 32 && rb != 64) || rows % rb != 0 || cols % 512 != 0) {
        return false;
    }
    const uint32_t blocks = rows / rb;
    if (rb == 32) {
        matvec_ptq1_gemm8_row2_kernel<32><<<blocks, 128, 0, rt_stream()>>>(
            d_blocks, cols, cols, rows, d_aq, d_ad, d_out);
    } else {
        matvec_ptq1_gemm8_row2_kernel<64><<<blocks, 256, 0, rt_stream()>>>(
            d_blocks, cols, cols, rows, d_aq, d_ad, d_out);
    }
    return cudaGetLastError() == cudaSuccess;
}

__global__ void gemm8_reduce_kernel(const float* __restrict__ part, float* __restrict__ out,
                                   uint32_t rows, uint32_t n, uint32_t splits) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * rows) return;
    const uint32_t t = i / rows;
    const uint32_t r = i % rows;
    float sum = 0.0f;
    for (uint32_t s = 0; s < splits; ++s)
        sum += part[(static_cast<size_t>(s) * n + t) * rows + r];
    out[i] = sum;
}

bool matvec_ptq1_gemm8_splitk_part_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                        const int8_t* d_aq, const float* d_ad, float* d_partial,
                                        uint32_t splits) {
    if (!d_blocks || !d_aq || !d_ad || !d_partial || rows == 0 || cols == 0 ||
        cols % 512 != 0 || rows % 64 != 0 || splits < 2 || splits > 16 ||
        (cols / 512) % splits != 0) {
        return false;
    }
    const uint32_t chunk = cols / splits;
    matvec_ptq1_gemm8_row2_kernel<64><<<dim3(rows / 64, splits), 256, 0, rt_stream()>>>(
        d_blocks, cols, chunk, rows, d_aq, d_ad, d_partial);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_ptq1_gemm8_reduce_cuda(const float* d_partial, float* d_out, uint32_t rows,
                                   uint32_t splits) {
    if (!d_partial || !d_out || rows == 0 || splits < 2 || splits > 16) return false;
    const uint32_t total = 8u * rows;
    gemm8_reduce_kernel<<<(total + 255) / 256, 256, 0, rt_stream()>>>(d_partial, d_out, rows, 8,
                                                                      splits);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_ptq1_gemm8_splitk_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                   const int8_t* d_aq, const float* d_ad, float* d_out,
                                   float* d_partial, uint32_t splits) {
    if (!matvec_ptq1_gemm8_splitk_part_cuda(d_blocks, cols, rows, d_aq, d_ad, d_partial, splits))
        return false;
    return matvec_ptq1_gemm8_reduce_cuda(d_partial, d_out, rows, splits);
}

bool matvec_ptq1_gemm16_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                             const int8_t* d_aq, const float* d_ad, float* d_out) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || rows == 0 || cols == 0 ||
        cols % 512 != 0 || rows % 32 != 0) {
        return false;
    }
    matvec_ptq1_gemm16_row2_kernel<32><<<rows / 32, 256, 0, rt_stream()>>>(
        d_blocks, cols, cols, rows, d_aq, d_ad, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_ptq1_gemm16_splitk_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                    const int8_t* d_aq, const float* d_ad, float* d_out,
                                    float* d_partial, uint32_t splits) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || !d_partial || rows == 0 || cols == 0 ||
        cols % 512 != 0 || rows % 32 != 0 || splits < 2 || splits > 16 ||
        (cols / 512) % splits != 0) {
        return false;
    }
    const uint32_t chunk = cols / splits;
    matvec_ptq1_gemm16_row2_kernel<32><<<dim3(rows / 32, splits), 256, 0, rt_stream()>>>(
        d_blocks, cols, chunk, rows, d_aq, d_ad, d_partial);
    const uint32_t total = 16u * rows;
    gemm8_reduce_kernel<<<(total + 255) / 256, 256, 0, rt_stream()>>>(d_partial, d_out, rows, 16,
                                                                      splits);
    return cudaGetLastError() == cudaSuccess;
}

// 64 rows x 32 tokens через WMMA s8 x s8 -> s32 (16x16x16). 256 потоков = 8 варпов,
// один выходной 16x16 тайл на варп (4 row-tile x 2 token-tile). K-блок 128:
// sW[64][128] и sA[32][128]; веса читаются один раз на 32 токена. Масштабы в
// порядке gemm8: S_g по 32-группам -> v=(((S0*ad0+S1*ad1)+S2*ad2)+S3*ad3)*d,
// 4 набора float-аккумулятора по b%4 и дерево ((A0+A1)+A2)+A3.
__device__ __forceinline__ uint32_t wmma_pow3(uint32_t n) {
    return n == 0 ? 1u : n == 1 ? 3u : n == 2 ? 9u : n == 3 ? 27u : 81u;
}
__device__ __forceinline__ uint32_t wmma_trit_word(uint32_t word, uint32_t p) {
    constexpr uint32_t kMask = 0x00FF00FFu;
    const uint32_t a = (((word & kMask) * p) & kMask) * 3u;
    const uint32_t b = ((((word >> 8) & kMask) * p) & kMask) * 3u;
    const uint32_t x = __byte_perm(a, b, 0x7351);
    return (x + 0x7F7F7F7Fu) ^ 0x80808080u;
}
__device__ __forceinline__ int8_t wmma_trit(uint32_t b, uint32_t p) {
    const uint8_t q = static_cast<uint8_t>(b * p);
    return static_cast<int8_t>(static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1);
}

__global__ __launch_bounds__(256, 4) void matvec_ptq1_gemm32_wmma_kernel(
    const uint8_t* __restrict__ blocks, uint32_t cols, uint32_t col_chunk,
    uint32_t rows, const int8_t* __restrict__ aq, const float* __restrict__ ad,
    float* __restrict__ out) {
    using namespace nvcuda::wmma;
    constexpr uint32_t STR = 144;
    const uint32_t tid = threadIdx.x;
    const uint32_t nblk_all = cols / kPtq1Group;
    const uint32_t nblk = col_chunk / kPtq1Group;
    const uint32_t ng = cols / 32u;
    const uint32_t sp = blockIdx.y;
    const uint32_t col_lo = sp * col_chunk;
    const uint32_t row_base = blockIdx.x * 64u;

    __shared__ __align__(16) int8_t sW[64][STR];
    __shared__ __align__(16) int8_t sA[32][STR];
    __shared__ float sD[64];
    __shared__ float sAd[32][4];

    float a0[8] = {}, a1[8] = {}, a2[8] = {}, a3[8] = {};
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt = warp >> 1;
    const uint32_t tt = warp & 1u;
    const uint32_t gid = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t wrow = tid >> 2;
    const uint32_t wpiece = tid & 3u;

    for (uint32_t b = 0; b < nblk; ++b) {
        const uint32_t gblk = col_lo / kPtq1Group + b;
        // Активции: 256 x int4 = 32 x 128 байт Q8.
        {
            const uint32_t t = tid >> 3;
            const uint32_t off = (tid & 7u) * 16u;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(aq) +
                static_cast<uint64_t>(t) * cols + col_lo +
                static_cast<uint64_t>(b) * kPtq1Group + off;
            *reinterpret_cast<int4*>(&sA[t][off]) = __ldg(reinterpret_cast<const int4*>(src));
        }
        if (tid < 128u) {
            const uint32_t t = tid >> 2;
            const uint32_t g = tid & 3u;
            const uint32_t kg = col_lo / 32u + b * 4u + g;
            sAd[t][g] = ad[static_cast<uint64_t>(t) * ng + kg];
        }
        // Вес: 4 потока на строку, каждый декодирует 32 трита прямо в sW;
        // 128-байтный блок читается из global один раз (кэш L1).
        {
            const uint8_t* rp = blocks +
                static_cast<uint64_t>(row_base + wrow) * nblk_all * kPtq1BlockBytes +
                static_cast<uint64_t>(gblk) * kPtq1BlockBytes;
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(rp);
            const uint32_t w0 = __ldg(wp + 0), w1 = __ldg(wp + 1), w2 = __ldg(wp + 2),
                           w3 = __ldg(wp + 3), w4 = __ldg(wp + 4), w5 = __ldg(wp + 5),
                           w6 = __ldg(wp + 6);
            if (wpiece == 0u) {
                const uint16_t hb = static_cast<uint16_t>(w6 >> 16);
                sD[wrow] = __half2float(*reinterpret_cast<const __half*>(&hb));
            }
#pragma unroll
            for (uint32_t c = 0; c < 8u; ++c) {
                const uint32_t o = wpiece * 32u + c * 4u;
                uint32_t x;
                if (o < 80u) {
                    const uint32_t n = o >> 4;
                    const uint32_t i = (o & 15u) >> 2;
                    const uint32_t word = i == 0 ? w0 : i == 1 ? w1 : i == 2 ? w2 : w3;
                    x = wmma_trit_word(word, wmma_pow3(n));
                } else if (o < 120u) {
                    const uint32_t q = o - 80u;
                    const uint32_t n = q >> 3;
                    const uint32_t i = (q & 7u) >> 2;
                    x = wmma_trit_word(i == 0 ? w4 : w5, wmma_pow3(n));
                } else {
                    const uint32_t qh0 = w6 & 0xFF, qh1 = (w6 >> 8) & 0xFF;
                    if (o == 120u)
                        x = pack4(wmma_trit(qh0, 1), wmma_trit(qh1, 1),
                                  wmma_trit(qh0, 3), wmma_trit(qh1, 3));
                    else
                        x = pack4(wmma_trit(qh0, 9), wmma_trit(qh1, 9),
                                  wmma_trit(qh0, 27), wmma_trit(qh1, 27));
                }
                *reinterpret_cast<uint32_t*>(&sW[wrow][o]) = x;
            }
        }
        __syncthreads();

        float v[8];
#pragma unroll 1
        for (uint32_t g = 0; g < 4u; ++g) {
            fragment<matrix_a, 16, 16, 16, signed char, row_major> fa;
            fragment<matrix_b, 16, 16, 16, signed char, col_major> fb;
            fragment<accumulator, 16, 16, 16, int> fc;
            fill_fragment(fc, 0);
#pragma unroll
            for (uint32_t ks = 0; ks < 2u; ++ks) {
                const uint32_t k0 = g * 32u + ks * 16u;
                load_matrix_sync(fa, sW[rt * 16u] + k0, STR);
                load_matrix_sync(fb, sA[tt * 16u] + k0, STR);
                mma_sync(fc, fa, fb, fc);
            }
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint32_t col = tt * 16u + t4 * 2u + (j & 1u) + ((j & 4u) ? 8u : 0u);
                const float term = static_cast<float>(fc.x[j]) * sAd[col][g];
                if (g == 0) v[j] = term; else v[j] += term;
            }
        }
        const uint32_t ph = b & 3u;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t rowl = rt * 16u + gid + ((j & 2u) ? 8u : 0u);
            const float val = v[j] * sD[rowl];
            if (ph == 0u) a0[j] += val;
            else if (ph == 1u) a1[j] += val;
            else if (ph == 2u) a2[j] += val;
            else a3[j] += val;
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t rowl = rt * 16u + gid + ((j & 2u) ? 8u : 0u);
        const uint32_t col = tt * 16u + t4 * 2u + (j & 1u) + ((j & 4u) ? 8u : 0u);
        const uint32_t rowg = row_base + rowl;
        const float sum = ((a0[j] + a1[j]) + a2[j]) + a3[j];
        out[static_cast<uint64_t>(sp * 32u + col) * rows + rowg] = sum;
    }
}

bool matvec_ptq1_gemm32_wmma_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                  const int8_t* d_aq, const float* d_ad, float* d_out) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || rows == 0 || cols == 0 ||
        cols % 512 != 0 || rows % 64 != 0) {
        return false;
    }
    matvec_ptq1_gemm32_wmma_kernel<<<rows / 64, 256, 0, rt_stream()>>>(
        d_blocks, cols, cols, rows, d_aq, d_ad, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_ptq1_gemm32_wmma_splitk_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                         const int8_t* d_aq, const float* d_ad, float* d_out,
                                         float* d_partial, uint32_t splits) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || !d_partial || rows == 0 || cols == 0 ||
        cols % 512 != 0 || rows % 64 != 0 || splits < 2 || splits > 16 ||
        (cols / 512) % splits != 0) {
        return false;
    }
    const uint32_t chunk = cols / splits;
    matvec_ptq1_gemm32_wmma_kernel<<<dim3(rows / 64, splits), 256, 0, rt_stream()>>>(
        d_blocks, cols, chunk, rows, d_aq, d_ad, d_partial);
    const uint32_t total = 32u * rows;
    gemm8_reduce_kernel<<<(total + 255) / 256, 256, 0, rt_stream()>>>(d_partial, d_out, rows, 32,
                                                                      splits);
    return cudaGetLastError() == cudaSuccess;
}

// 64 rows x 64 tokens через WMMA s8->s32: 8 варпов = 4 row-tile x 2 token-tile,
// каждый варп ведёт два 16x16 выходных тайла (t_half=0/1). sW[64][144] декодируется
// один раз на 64 токена (LUT 243 для base-3), активации 32x128 грузятся по очереди
// в один sA[32][144]. Порядок масштабов и аккумуляции как у gemm8.
__global__ __launch_bounds__(256, 2) void matvec_ptq1_gemm64_wmma_kernel(
    const uint8_t* __restrict__ blocks, uint32_t cols, uint32_t col_chunk,
    uint32_t rows, const int8_t* __restrict__ aq, const float* __restrict__ ad,
    float* __restrict__ out) {
    using namespace nvcuda::wmma;
    constexpr uint32_t STR = 144;
    const uint32_t tid = threadIdx.x;
    const uint32_t nblk_all = cols / kPtq1Group;
    const uint32_t nblk = col_chunk / kPtq1Group;
    const uint32_t ng = cols / 32u;
    const uint32_t sp = blockIdx.y;
    const uint32_t col_lo = sp * col_chunk;
    const uint32_t row_base = blockIdx.x * 64u;

    __shared__ __align__(16) int8_t sW[64][STR];
    __shared__ __align__(16) int8_t sA[32][STR];
    __shared__ float sD[64];
    __shared__ float sAd[64][4];
    __shared__ uint64_t sLut[243];

    if (tid < 243u) {
        uint64_t v = 0;
#pragma unroll
        for (uint32_t n = 0; n < 5u; ++n) {
            v |= static_cast<uint64_t>(static_cast<uint8_t>(trit(tid, n))) << (8u * n);
        }
        sLut[tid] = v;
    }
    __syncthreads();

    float h0a0[8] = {}, h0a1[8] = {}, h0a2[8] = {}, h0a3[8] = {};
    float h1a0[8] = {}, h1a1[8] = {}, h1a2[8] = {}, h1a3[8] = {};
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt = warp >> 1;
    const uint32_t tt = warp & 1u;
    const uint32_t gid = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t wrow = tid >> 2;
    const uint32_t wi = tid & 3u;

    for (uint32_t b = 0; b < nblk; ++b) {
        const uint32_t gblk = col_lo / kPtq1Group + b;
        // Активации первого 32-токенного среза (tokens 0..31).
        {
            const uint32_t t = tid >> 3;
            const uint32_t off = (tid & 7u) * 16u;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(aq) +
                static_cast<uint64_t>(t) * cols + col_lo +
                static_cast<uint64_t>(b) * kPtq1Group + off;
            *reinterpret_cast<int4*>(&sA[t][off]) = __ldg(reinterpret_cast<const int4*>(src));
        }
        // Масштабы активаций на все 64 токена x 4 группы (256 значений).
        {
            const uint32_t st = tid >> 2;
            const uint32_t sg = tid & 3u;
            sAd[st][sg] = ad[static_cast<uint64_t>(st) * ng + col_lo / 32u + b * 4u + sg];
        }
        // Декод веса: 4 потока на строку; LUT по байту -> 5 тритов.
        {
            const uint8_t* rp = blocks +
                static_cast<uint64_t>(row_base + wrow) * nblk_all * kPtq1BlockBytes +
                static_cast<uint64_t>(gblk) * kPtq1BlockBytes;
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(rp);
            const uint32_t word = __ldg(wp + wi);
            const uint64_t l0 = sLut[word & 0xFFu];
            const uint64_t l1 = sLut[(word >> 8) & 0xFFu];
            const uint64_t l2 = sLut[(word >> 16) & 0xFFu];
            const uint64_t l3 = sLut[word >> 24];
#pragma unroll
            for (uint32_t n = 0; n < 5u; ++n) {
                const uint32_t x = pack4(
                    static_cast<int8_t>((l0 >> (8u * n)) & 0xFFu),
                    static_cast<int8_t>((l1 >> (8u * n)) & 0xFFu),
                    static_cast<int8_t>((l2 >> (8u * n)) & 0xFFu),
                    static_cast<int8_t>((l3 >> (8u * n)) & 0xFFu));
                *reinterpret_cast<uint32_t*>(&sW[wrow][16u * n + 4u * wi]) = x;
            }
            if (wi < 2u) {
                const uint32_t w45 = __ldg(wp + 4u + wi);
                const uint64_t m0 = sLut[w45 & 0xFFu];
                const uint64_t m1 = sLut[(w45 >> 8) & 0xFFu];
                const uint64_t m2 = sLut[(w45 >> 16) & 0xFFu];
                const uint64_t m3 = sLut[w45 >> 24];
#pragma unroll
                for (uint32_t n = 0; n < 5u; ++n) {
                    const uint32_t x = pack4(
                        static_cast<int8_t>((m0 >> (8u * n)) & 0xFFu),
                        static_cast<int8_t>((m1 >> (8u * n)) & 0xFFu),
                        static_cast<int8_t>((m2 >> (8u * n)) & 0xFFu),
                        static_cast<int8_t>((m3 >> (8u * n)) & 0xFFu));
                    *reinterpret_cast<uint32_t*>(&sW[wrow][80u + 8u * n + 4u * wi]) = x;
                }
            }
            if (wi == 0u) {
                const uint32_t w6 = __ldg(wp + 6);
                const uint16_t hb = static_cast<uint16_t>(w6 >> 16);
                sD[wrow] = __half2float(*reinterpret_cast<const __half*>(&hb));
                const uint64_t q0 = sLut[w6 & 0xFFu];
                const uint64_t q1 = sLut[(w6 >> 8) & 0xFFu];
                const uint32_t a0 = pack4(
                    static_cast<int8_t>(q0 & 0xFFu), static_cast<int8_t>(q1 & 0xFFu),
                    static_cast<int8_t>((q0 >> 8) & 0xFFu),
                    static_cast<int8_t>((q1 >> 8) & 0xFFu));
                const uint32_t a1 = pack4(
                    static_cast<int8_t>((q0 >> 16) & 0xFFu),
                    static_cast<int8_t>((q1 >> 16) & 0xFFu),
                    static_cast<int8_t>((q0 >> 24) & 0xFFu),
                    static_cast<int8_t>((q1 >> 24) & 0xFFu));
                *reinterpret_cast<uint32_t*>(&sW[wrow][120]) = a0;
                *reinterpret_cast<uint32_t*>(&sW[wrow][124]) = a1;
            }
        }
        __syncthreads();
        {
            float v[8];
#pragma unroll 1
            for (uint32_t g = 0; g < 4u; ++g) {
                fragment<matrix_a, 16, 16, 16, signed char, row_major> fa;
                fragment<matrix_b, 16, 16, 16, signed char, col_major> fb;
                fragment<accumulator, 16, 16, 16, int> fc;
                fill_fragment(fc, 0);
#pragma unroll
                for (uint32_t ks = 0; ks < 2u; ++ks) {
                    const uint32_t k0 = g * 32u + ks * 16u;
                    load_matrix_sync(fa, sW[rt * 16u] + k0, STR);
                    load_matrix_sync(fb, sA[tt * 16u] + k0, STR);
                    mma_sync(fc, fa, fb, fc);
                }
#pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint32_t col = 0u + tt * 16u + t4 * 2u + (j & 1u) +
                                         ((j & 4u) ? 8u : 0u);
                    const float term = static_cast<float>(fc.x[j]) * sAd[col][g];
                    if (g == 0) v[j] = term; else v[j] += term;
                }
            }
            const uint32_t ph = b & 3u;
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint32_t rowl = rt * 16u + gid + ((j & 2u) ? 8u : 0u);
                const float val = v[j] * sD[rowl];
                if (ph == 0u) h0a0[j] += val;
                else if (ph == 1u) h0a1[j] += val;
                else if (ph == 2u) h0a2[j] += val;
                else h0a3[j] += val;
            }
        }

        __syncthreads();
        // Активации второго среза (tokens 32..63) в тот же sA.
        {
            const uint32_t t = tid >> 3;
            const uint32_t off = (tid & 7u) * 16u;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(aq) +
                static_cast<uint64_t>(32u + t) * cols + col_lo +
                static_cast<uint64_t>(b) * kPtq1Group + off;
            *reinterpret_cast<int4*>(&sA[t][off]) = __ldg(reinterpret_cast<const int4*>(src));
        }
        __syncthreads();
        {
            float v[8];
#pragma unroll 1
            for (uint32_t g = 0; g < 4u; ++g) {
                fragment<matrix_a, 16, 16, 16, signed char, row_major> fa;
                fragment<matrix_b, 16, 16, 16, signed char, col_major> fb;
                fragment<accumulator, 16, 16, 16, int> fc;
                fill_fragment(fc, 0);
#pragma unroll
                for (uint32_t ks = 0; ks < 2u; ++ks) {
                    const uint32_t k0 = g * 32u + ks * 16u;
                    load_matrix_sync(fa, sW[rt * 16u] + k0, STR);
                    load_matrix_sync(fb, sA[tt * 16u] + k0, STR);
                    mma_sync(fc, fa, fb, fc);
                }
#pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint32_t col = 32u + tt * 16u + t4 * 2u + (j & 1u) +
                                         ((j & 4u) ? 8u : 0u);
                    const float term = static_cast<float>(fc.x[j]) * sAd[col][g];
                    if (g == 0) v[j] = term; else v[j] += term;
                }
            }
            const uint32_t ph = b & 3u;
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint32_t rowl = rt * 16u + gid + ((j & 2u) ? 8u : 0u);
                const float val = v[j] * sD[rowl];
                if (ph == 0u) h1a0[j] += val;
                else if (ph == 1u) h1a1[j] += val;
                else if (ph == 2u) h1a2[j] += val;
                else h1a3[j] += val;
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t rowl = rt * 16u + gid + ((j & 2u) ? 8u : 0u);
        const uint32_t cin = t4 * 2u + (j & 1u) + ((j & 4u) ? 8u : 0u);
        const uint32_t rowg = row_base + rowl;
        out[static_cast<uint64_t>(sp * 64u + tt * 16u + cin) * rows + rowg] =
            ((h0a0[j] + h0a1[j]) + h0a2[j]) + h0a3[j];
        out[static_cast<uint64_t>(sp * 64u + 32u + tt * 16u + cin) * rows + rowg] =
            ((h1a0[j] + h1a1[j]) + h1a2[j]) + h1a3[j];
    }
}

bool matvec_ptq1_gemm64_wmma_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                  const int8_t* d_aq, const float* d_ad, float* d_out) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || rows == 0 || cols == 0 ||
        cols % 512 != 0 || rows % 64 != 0) {
        return false;
    }
    matvec_ptq1_gemm64_wmma_kernel<<<rows / 64, 256, 0, rt_stream()>>>(
        d_blocks, cols, cols, rows, d_aq, d_ad, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool matvec_ptq1_gemm64_wmma_splitk_cuda(const uint8_t* d_blocks, uint32_t cols, uint32_t rows,
                                         const int8_t* d_aq, const float* d_ad, float* d_out,
                                         float* d_partial, uint32_t splits) {
    if (!d_blocks || !d_aq || !d_ad || !d_out || !d_partial || rows == 0 || cols == 0 ||
        cols % 512 != 0 || rows % 64 != 0 || splits < 2 || splits > 16 ||
        (cols / 512) % splits != 0) {
        return false;
    }
    const uint32_t chunk = cols / splits;
    matvec_ptq1_gemm64_wmma_kernel<<<dim3(rows / 64, splits), 256, 0, rt_stream()>>>(
        d_blocks, cols, chunk, rows, d_aq, d_ad, d_partial);
    const uint32_t total = 64u * rows;
    gemm8_reduce_kernel<<<(total + 255) / 256, 256, 0, rt_stream()>>>(d_partial, d_out, rows, 64,
                                                                      splits);
    return cudaGetLastError() == cudaSuccess;
}

// Q8_0-квантование активации на GPU: блок 32, тот же порядок, что host quantize_q8.
__global__ void quantize_q8_kernel(const float* x, int8_t* q, float* d, uint32_t cols) {
    const uint32_t b = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const uint32_t i = b * 32 + t;
    if (i >= cols) return;
    const float v = x[i];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = amax / 127.0f;
    const float r = v / (scale != 0.0f ? scale : 1.0f);
    int val = static_cast<int>(r >= 0.0f ? floorf(r + 0.5f) : ceilf(r - 0.5f));
    val = max(-127, min(127, val));
    q[i] = static_cast<int8_t>(val);
    if (t == 0) d[b] = scale;
}

bool quantize_q8_cuda(const float* d_x, int8_t* d_q, float* d_scale, uint32_t cols) {
    if (!d_x || !d_q || !d_scale || cols == 0 || cols % 32 != 0) return false;
    quantize_q8_kernel<<<cols / 32, 32, 0, rt_stream()>>>(d_x, d_q, d_scale, cols);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace vela::rt

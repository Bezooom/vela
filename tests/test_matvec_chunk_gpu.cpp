// M4c: чанк-GEMM PTQ1 на 8 токенов против split4 на тех же байтах: результат и скорость.
#include <rt/matvec_ptq1_cuda.hpp>
#include <rt/ptq1.hpp>
#include <rt/stream.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace vela::rt;

static int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

int main() {
    const uint32_t cols = 1024, rows = 320, n = 8;
    const uint32_t nblk = cols / kPtq1Group;
    const uint64_t row_bytes = static_cast<uint64_t>(nblk) * kPtq1BlockBytes;
    std::vector<uint8_t> blocks(static_cast<size_t>(rows) * row_bytes);
    uint32_t x = 20261207u;
    auto next = [&]() {
        x = x * 1664525u + 1013904223u;
        return x;
    };
    for (auto& b : blocks) b = static_cast<uint8_t>(next() >> 24);
    for (uint64_t k = 0; k < static_cast<uint64_t>(rows) * nblk; ++k) {
        const uint16_t h = static_cast<uint16_t>(0x2C00 + (next() >> 20) % 0x1000);
        blocks[k * kPtq1BlockBytes + 26] = static_cast<uint8_t>(h & 0xFF);
        blocks[k * kPtq1BlockBytes + 27] = static_cast<uint8_t>(h >> 8);
    }
    std::vector<int8_t> aq(static_cast<size_t>(n) * cols);
    std::vector<float> ad(static_cast<size_t>(n) * (cols / 32));
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t i = 0; i < cols; ++i) {
            aq[static_cast<size_t>(t) * cols + i] =
                static_cast<int8_t>(static_cast<int>(next() % 255) - 127);
        }
        for (uint32_t g = 0; g < cols / 32; ++g) {
            ad[static_cast<size_t>(t) * (cols / 32) + g] =
                0.001f + static_cast<float>(next() % 1000) * 1e-5f;
        }
    }

    uint8_t* d_w = nullptr;
    int8_t* d_aq = nullptr;
    float* d_ad = nullptr;
    float* d_ref = nullptr;
    float* d_chunk = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_w), blocks.size()) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_aq), aq.size()) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ad), ad.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ref),
                     static_cast<size_t>(n) * rows * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_chunk),
                     static_cast<size_t>(n) * rows * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d_w, blocks.data(), blocks.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_aq, aq.data(), aq.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ad, ad.data(), ad.size() * sizeof(float), cudaMemcpyHostToDevice) ==
          cudaSuccess);

    // Эталон: split4 по одному токену.
    for (uint32_t t = 0; t < n; ++t) {
        CHECK(matvec_ptq1_split4_cuda(d_w, cols, rows, d_aq + static_cast<size_t>(t) * cols,
                                      d_ad + static_cast<size_t>(t) * (cols / 32),
                                      d_ref + static_cast<size_t>(t) * rows));
    }
    CHECK(matvec_ptq1_gemm8_cuda(d_w, cols, rows, d_aq, d_ad, d_chunk));
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> ref(static_cast<size_t>(n) * rows), chunk(ref.size());
    CHECK(cudaMemcpy(ref.data(), d_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    CHECK(cudaMemcpy(chunk.data(), d_chunk, chunk.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    double md = 0.0;
    uint32_t exact = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] == chunk[i]) ++exact;
        md = std::max(md, std::fabs(static_cast<double>(ref[i]) - static_cast<double>(chunk[i])));
    }
    std::printf("chunk8 maxdiff %.3e exact %u/%zu\n", md, exact, ref.size());
    CHECK(md < 1e-6);

    // Бакеты N=1/2/4 обязаны давать тот же результат по своим токенам, что split4
    // (порядок сложения у шаблона общий), и не читать хвостовые слоты в ответ.
    for (uint32_t nb : {1u, 2u, 4u, 8u}) {
        CHECK(matvec_ptq1_gemm_cuda(d_w, cols, rows, d_aq, d_ad, d_chunk, nb));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(cudaMemcpy(chunk.data(), d_chunk, chunk.size() * sizeof(float),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
        double bmd = 0.0;
        size_t bad = 0;
        for (uint32_t t = 0; t < nb; ++t) {
            for (uint32_t r = 0; r < rows; ++r) {
                const double d = std::fabs(static_cast<double>(
                    chunk[static_cast<size_t>(t) * rows + r] -
                    ref[static_cast<size_t>(t) * rows + r]));
                if (d > 0.0) ++bad;
                bmd = std::max(bmd, d);
            }
        }
        std::printf("bucket N=%u maxdiff %.3e bad %zu/%zu\n", nb, bmd, bad,
                    static_cast<size_t>(nb) * rows);
        CHECK(bad == 0);
    }
    std::printf("gemm buckets N=1/2/4/8 match split4 bitwise\n");

    // Split-K одной сеткой: сумма частей сходится с gemm8 (порядок другой).
    {
        float* d_part = nullptr;
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_part),
                         static_cast<size_t>(2) * n * rows * sizeof(float)) == cudaSuccess);
        CHECK(matvec_ptq1_gemm8_splitk_cuda(d_w, cols, rows, d_aq, d_ad, d_chunk, d_part, 2));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<float> sk(chunk.size());
        CHECK(cudaMemcpy(sk.data(), d_chunk, sk.size() * sizeof(float),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
        double smd = 0.0;
        for (size_t i = 0; i < sk.size(); ++i)
            smd = std::max(smd, std::fabs(static_cast<double>(sk[i]) -
                                          static_cast<double>(chunk[i])));
        std::printf("splitk2 maxdiff %.3e (vs gemm8)\n", smd);
        CHECK(smd < 1e-5);
        cudaFree(d_part);
    }

    // Скорость на реальной форме FFN: один токен против восьми.
    const uint32_t C = 5120, R = 17408;
    const uint64_t rb2 = static_cast<uint64_t>(C / kPtq1Group) * kPtq1BlockBytes;
    std::vector<uint8_t> big(static_cast<size_t>(R) * rb2, 0x5A);
    for (uint64_t k = 0; k < static_cast<uint64_t>(R) * (C / kPtq1Group); ++k) {
        big[k * kPtq1BlockBytes + 26] = 0x40;
        big[k * kPtq1BlockBytes + 27] = 0x2C;
    }
    std::vector<int8_t> aq_big(static_cast<size_t>(n) * C, 1);
    std::vector<float> ad_big(static_cast<size_t>(n) * (C / 32), 0.01f);
    uint8_t* dw = nullptr;
    int8_t* dq = nullptr;
    float* dsc = nullptr;
    float* dout = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dw), big.size()) == cudaSuccess);
    CHECK(cudaMemcpy(dw, big.data(), big.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dq), aq_big.size()) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dsc), ad_big.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dout),
                     static_cast<size_t>(n) * R * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(dq, aq_big.data(), aq_big.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dsc, ad_big.data(), ad_big.size() * sizeof(float), cudaMemcpyHostToDevice) ==
          cudaSuccess);
    cudaStream_t s = nullptr;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
    rt_set_stream(s);
    const int iters = 20;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const double gb = static_cast<double>(big.size()) / 1e9;

    for (int i = 0; i < 3; ++i)
        matvec_ptq1_split4_cuda(dw, C, R, dq, dsc, dout);
    cudaStreamSynchronize(s);
    cudaEventRecord(e0, s);
    for (int i = 0; i < iters; ++i) {
        for (uint32_t t = 0; t < n; ++t) {
            matvec_ptq1_split4_cuda(dw, C, R, dq + static_cast<size_t>(t) * C,
                                    dsc + static_cast<size_t>(t) * (C / 32),
                                    dout + static_cast<size_t>(t) * R);
        }
    }
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float ms8 = 0.0f;
    cudaEventElapsedTime(&ms8, e0, e1);

    for (int i = 0; i < 3; ++i) matvec_ptq1_gemm8_cuda(dw, C, R, dq, dsc, dout);
    cudaStreamSynchronize(s);
    cudaEventRecord(e0, s);
    for (int i = 0; i < iters; ++i) matvec_ptq1_gemm8_cuda(dw, C, R, dq, dsc, dout);
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float msg = 0.0f;
    cudaEventElapsedTime(&msg, e0, e1);
    static_cast<void>(gb);
    const double t8 = ms8 / iters;
    const double tg = msg / iters;
    std::printf("ffn 5120x17408: split4 x8 %.3f ms (%.2f ms/token), gemm8 %.3f ms (%.2f ms/token), "
                "ускорение %.2fx\n",
                t8, t8 / n, tg, tg / n, t8 / tg);
    CHECK(tg < t8);

    // 2 строки x 4 токена с шарингом декода через shfl: бит-в-бит и замер.
    for (uint32_t rb : {32u, 64u}) {
        CHECK(matvec_ptq1_gemm8_row2_cuda(d_w, cols, rows, d_aq, d_ad, d_chunk, rb));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(cudaMemcpy(chunk.data(), d_chunk, chunk.size() * sizeof(float),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
        size_t bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) bad += (chunk[i] != ref[i]) ? 1u : 0u;
        std::printf("gemm8 row2 shfl rb%u bad %zu/%zu\n", rb, bad, ref.size());
        CHECK(bad == 0);
        for (int i = 0; i < 3; ++i) matvec_ptq1_gemm8_row2_cuda(dw, C, R, dq, dsc, dout, rb);
        cudaStreamSynchronize(s);
        cudaEventRecord(e0, s);
        for (int i = 0; i < iters; ++i)
            matvec_ptq1_gemm8_row2_cuda(dw, C, R, dq, dsc, dout, rb);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float ms_r = 0.0f;
        cudaEventElapsedTime(&ms_r, e0, e1);
        std::printf("ffn gemm8 row2 shfl rb%u %.3f ms (gemm8 был %.3f)\n", rb, ms_r / iters, tg);
    }

    // B=2: два вызова split4 против одного gemm2 на той же форме.
    for (int i = 0; i < 3; ++i) {
        for (uint32_t t = 0; t < 2; ++t) {
            matvec_ptq1_split4_cuda(dw, C, R, dq + static_cast<size_t>(t) * C,
                                    dsc + static_cast<size_t>(t) * (C / 32),
                                    dout + static_cast<size_t>(t) * R);
        }
    }
    cudaStreamSynchronize(s);
    cudaEventRecord(e0, s);
    for (int i = 0; i < iters; ++i) {
        for (uint32_t t = 0; t < 2; ++t) {
            matvec_ptq1_split4_cuda(dw, C, R, dq + static_cast<size_t>(t) * C,
                                    dsc + static_cast<size_t>(t) * (C / 32),
                                    dout + static_cast<size_t>(t) * R);
        }
    }
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float ms2 = 0.0f;
    cudaEventElapsedTime(&ms2, e0, e1);
    for (int i = 0; i < 3; ++i) matvec_ptq1_gemm_cuda(dw, C, R, dq, dsc, dout, 2);
    cudaStreamSynchronize(s);
    cudaEventRecord(e0, s);
    for (int i = 0; i < iters; ++i) matvec_ptq1_gemm_cuda(dw, C, R, dq, dsc, dout, 2);
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float mg2 = 0.0f;
    cudaEventElapsedTime(&mg2, e0, e1);
    const double s2ms = ms2 / iters;
    const double g2ms = mg2 / iters;
    std::printf("ffn B=2: split4 x2 %.3f ms, gemm2 %.3f ms (%.2fx)\n", s2ms, g2ms, s2ms / g2ms);
    CHECK(g2ms < s2ms);
    CHECK(g2ms < tg * 1.6);  // gemm2 не дороже 8-полосного на той же форме

    cudaFree(dw);
    return failures == 0 ? 0 : 1;
}

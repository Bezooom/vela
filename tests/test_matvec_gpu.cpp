// M4c: PTQ1-matvec на GPU против host matvec_q8: бит-в-бит и скорость.
#include <rt/matvec_ptq1_cuda.hpp>
#include <rt/ptq1.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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

static void quantize_q8(const float* a, uint32_t cols, std::vector<int8_t>& q,
                        std::vector<float>& d) {
    d.resize(cols / 32);
    q.resize(cols);
    for (uint32_t b = 0; b < cols / 32; ++b) {
        float amax = 0.0f;
        for (uint32_t k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(a[b * 32 + k]));
        const float scale = amax / 127.0f;
        d[b] = scale;
        for (uint32_t k = 0; k < 32; ++k) {
            const float x = a[b * 32 + k] / (scale != 0.0f ? scale : 1.0f);
            const long v = std::lround(x);
            q[b * 32 + k] = static_cast<int8_t>(std::max(-127L, std::min(127L, v)));
        }
    }
}

int main() {
    const uint32_t cols = 5120, rows = 10240;
    const uint64_t row_bytes = static_cast<uint64_t>(cols / kPtq1Group) * kPtq1BlockBytes;
    std::vector<uint8_t> blocks(static_cast<size_t>(rows) * row_bytes);
    uint32_t x = 20261205u;
    for (auto& b : blocks) {
        x = x * 1664525u + 1013904223u;
        b = static_cast<uint8_t>(x >> 24);
    }
    for (uint64_t k = 0; k < static_cast<uint64_t>(rows) * (cols / kPtq1Group); ++k) {
        const uint16_t h = static_cast<uint16_t>(0x2C00 + (x >> 20) % 0x1000);
        blocks[k * kPtq1BlockBytes + 26] = static_cast<uint8_t>(h & 0xFF);
        blocks[k * kPtq1BlockBytes + 27] = static_cast<uint8_t>(h >> 8);
    }
    std::vector<float> act(cols);
    for (auto& v : act) {
        x = x * 1664525u + 1013904223u;
        v = static_cast<float>(static_cast<double>(x) / 2147483648.0 - 1.0);
    }
    std::vector<int8_t> aq;
    std::vector<float> ad;
    quantize_q8(act.data(), cols, aq, ad);

    std::vector<float> host(rows);
    std::vector<float> row(cols);
    auto host_once = [&] {
        for (uint32_t r = 0; r < rows; ++r) {
            ptq1_dequant(blocks.data() + static_cast<uint64_t>(r) * row_bytes,
                         cols / kPtq1Group, row.data());
            float acc = 0.0f;
            for (uint32_t b = 0; b < cols / 32; ++b) {
                float part = 0.0f;
                for (uint32_t k = 0; k < 32; ++k) {
                    part += row[b * 32 + k] * static_cast<float>(aq[b * 32 + k]);
                }
                acc += part * ad[b];
            }
            host[r] = acc;
        }
    };
    host_once();
    const auto h0 = std::chrono::steady_clock::now();
    host_once();
    const auto h1 = std::chrono::steady_clock::now();
    const double host_ms = std::chrono::duration<double, std::milli>(h1 - h0).count();

    uint8_t* d_blocks = nullptr;
    int8_t* d_aq = nullptr;
    float* d_ad = nullptr;
    float* d_out = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_blocks), blocks.size()) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_aq), aq.size()) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ad), ad.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), rows * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d_blocks, blocks.data(), blocks.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_aq, aq.data(), aq.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_ad, ad.data(), ad.size() * sizeof(float), cudaMemcpyHostToDevice) ==
          cudaSuccess);
    CHECK(matvec_ptq1_cuda(d_blocks, cols, rows, d_aq, d_ad, d_out));
    std::vector<float> dev(rows);
    CHECK(cudaMemcpy(dev.data(), d_out, rows * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    double maxdiff = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        const double d =
            std::fabs(static_cast<double>(host[r]) - static_cast<double>(dev[r])) /
            std::max(1.0, std::fabs(static_cast<double>(host[r])));
        if (d > maxdiff) maxdiff = d;
    }
    if (maxdiff > 1e-5) {
        std::printf("FAIL max relative diff %.3e\n", maxdiff);
        ++failures;
    }

    // dp4a-путь на тех же байтах: сверка с host и с прежним split4.
    for (int i = 0; i < 2; ++i) {
        CHECK(matvec_ptq1_split4_cuda(d_blocks, cols, rows, d_aq, d_ad, d_out));
    }
    std::vector<float> dev_ref(rows), dev_dp(rows);
    CHECK(matvec_ptq1_split4_ref_cuda(d_blocks, cols, rows, d_aq, d_ad, d_out));
    CHECK(cudaMemcpy(dev_ref.data(), d_out, rows * sizeof(float), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    CHECK(matvec_ptq1_split4_cuda(d_blocks, cols, rows, d_aq, d_ad, d_out));
    CHECK(cudaMemcpy(dev_dp.data(), d_out, rows * sizeof(float), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    double dp_host = 0.0, dp_ref = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        const double h = std::fabs(static_cast<double>(host[r]));
        dp_host = std::max(dp_host, std::fabs(static_cast<double>(host[r]) - dev_dp[r]) /
                                          std::max(1.0, h));
        dp_ref = std::max(dp_ref, std::fabs(static_cast<double>(dev_ref[r]) - dev_dp[r]) /
                                         std::max(1.0, h));
    }
    if (dp_host > 1e-5 || dp_ref > 1e-5) {
        std::printf("FAIL dp4a maxdiff host %.3e ref %.3e\n", dp_host, dp_ref);
        ++failures;
    }

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int iters = 20;
    auto bench = [&](bool dp4a) {
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) {
            CHECK(dp4a ? matvec_ptq1_split4_cuda(d_blocks, cols, rows, d_aq, d_ad, d_out)
                       : matvec_ptq1_split4_ref_cuda(d_blocks, cols, rows, d_aq, d_ad, d_out));
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        return static_cast<double>(ms) / iters;
    };
    const double ref_ms = bench(false);
    const double dp_ms = bench(true);
    const double gb = static_cast<double>(blocks.size()) / (dp_ms * 1e6);

    if (failures == 0) {
        std::printf(
            "OK: rt matvec gpu host %.1f ms split4 %.3f ms dp4a %.3f ms (%.0f GB/s, %.2fx) "
            "maxdiff strict %.2e dp4a %.2e\n",
            host_ms, ref_ms, dp_ms, gb, ref_ms / dp_ms, maxdiff, dp_host);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_blocks);
    cudaFree(d_aq);
    cudaFree(d_ad);
    cudaFree(d_out);
    return failures == 0 ? 0 : 1;
}

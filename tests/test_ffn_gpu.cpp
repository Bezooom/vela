// M4c: FFN-ядра GPU против host: Hadamard fold, SwiGLU, residual add.
#include <rt/ffn_cuda.hpp>
#include <rt/hadamard.hpp>

#include <cuda_runtime.h>

#include <algorithm>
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

static float rnd(uint32_t& x, float lo, float hi) {
    x = x * 1664525u + 1013904223u;
    return lo + (hi - lo) * static_cast<float>(static_cast<double>(x) / 4294967295.0);
}

static double max_rel(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) /
                         std::max(1.0, std::fabs(static_cast<double>(a[i])));
        if (d > m) m = d;
    }
    return m;
}

int main() {
    uint32_t x = 20261205u;

    // Hadamard fold: x *= signs, затем FWHT блоками 1024.
    {
        const uint32_t width = 5120, block = 1024;
        std::vector<float> v(width), signs(width), host;
        for (auto& e : v) e = rnd(x, -1.0f, 1.0f);
        for (auto& e : signs) e = (x & 1) ? 1.0f : -1.0f, x = x * 1664525u + 1013904223u;
        host = v;
        for (uint32_t i = 0; i < width; ++i) host[i] *= signs[i];
        fwht_blocks_inplace(host.data(), width, block);
        float *d_x = nullptr, *d_s = nullptr;
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_x), width * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_s), width * 4) == cudaSuccess);
        CHECK(cudaMemcpy(d_x, v.data(), width * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_s, signs.data(), width * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(hadamard_fold_cuda(d_x, width, d_s, block));
        std::vector<float> dev(width);
        CHECK(cudaMemcpy(dev.data(), d_x, width * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        const double md = max_rel(host, dev);
        CHECK(md < 1e-5);
        std::printf("fold maxdiff %.2e\n", md);
        cudaFree(d_x);
        cudaFree(d_s);
    }

    // SwiGLU
    {
        const uint32_t n = 17408;
        std::vector<float> g(n), u(n), host(n);
        for (auto& e : g) e = rnd(x, -2.0f, 2.0f);
        for (auto& e : u) e = rnd(x, -1.0f, 1.0f);
        for (uint32_t i = 0; i < n; ++i) host[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
        float *d_g = nullptr, *d_u = nullptr, *d_sw = nullptr;
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_g), n * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_u), n * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sw), n * 4) == cudaSuccess);
        CHECK(cudaMemcpy(d_g, g.data(), n * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_u, u.data(), n * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(swiglu_cuda(d_g, d_u, d_sw, n));
        std::vector<float> dev(n);
        CHECK(cudaMemcpy(dev.data(), d_sw, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        const double md = max_rel(host, dev);
        CHECK(md < 1e-6);
        std::printf("swiglu maxdiff %.2e\n", md);
        cudaFree(d_g);
        cudaFree(d_u);
        cudaFree(d_sw);
    }

    // Residual add
    {
        const uint32_t n = 5120;
        std::vector<float> a(n), b(n), host(n);
        for (auto& e : a) e = rnd(x, -1.0f, 1.0f);
        for (auto& e : b) e = rnd(x, -1.0f, 1.0f);
        for (uint32_t i = 0; i < n; ++i) host[i] = a[i] + b[i];
        float *d_a = nullptr, *d_b = nullptr, *d_o = nullptr;
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_a), n * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_b), n * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_o), n * 4) == cudaSuccess);
        CHECK(cudaMemcpy(d_a, a.data(), n * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_b, b.data(), n * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(add_cuda(d_a, d_b, d_o, n));
        std::vector<float> dev(n);
        CHECK(cudaMemcpy(dev.data(), d_o, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(host.data(), dev.data(), n * 4) == 0);
        std::printf("add exact\n");
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_o);
    }

    if (failures == 0) std::printf("OK: rt ffn gpu\n");
    return failures == 0 ? 0 : 1;
}

// Паритет CUDA-FWHT с хостом на блоках 1024.
#include <rt/fwht_cuda.hpp>
#include <rt/hadamard.hpp>

#include <cuda_runtime.h>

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
    const uint32_t width = 5120, block = 1024;
    std::vector<float> a(width), b;
    for (uint32_t k = 0; k < width; ++k) {
        a[k] = std::sin(static_cast<float>(k) * 0.017f) + 0.25f * std::cos(static_cast<float>(k) * 0.003f);
    }
    b = a;
    fwht_blocks_inplace(a.data(), width, block);
    float* d = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d), width * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d, b.data(), width * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(fwht_blocks_cuda(d, width, block));
    CHECK(cudaMemcpy(b.data(), d, width * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    cudaFree(d);
    double worst = 0.0;
    for (uint32_t k = 0; k < width; ++k) {
        worst = std::max(worst, static_cast<double>(std::fabs(a[k] - b[k])));
    }
    CHECK(worst < 1e-5);
    if (failures == 0) std::printf("OK: rt hadamard gpu (max diff %.3g)\n", worst);
    return failures == 0 ? 0 : 1;
}

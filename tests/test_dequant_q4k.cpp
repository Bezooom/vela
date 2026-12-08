// Паритет Q4_K/Q6_K декванта:
// - синтетический золотой Q4_K (golden_dequant.inc, numpy-формулы ggml);
// - реальные тензоры Qwen3-4B через пакет gguf: каталог VELA_GGUF_GOLDEN
//   с q12_block.bin / q12_exp.bin / q14_block.bin / q14_exp.bin
//   (генератор: NeuroControl scripts/vela_dequant_golden.py).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "../src/rt/gguf_dequant.hpp"
#include "golden_dequant.inc"

static double rel_maxdiff(const std::vector<float> & got,
                          const std::vector<float> & exp) {
    double scale = 1.0;
    for (float v : exp) scale = std::max(scale, (double) std::fabs(v));
    double diff = 0.0;
    for (size_t i = 0; i < exp.size(); ++i) {
        diff = std::max(diff, std::fabs((double) got[i] - (double) exp[i]));
    }
    return diff / scale;
}

static std::vector<float> read_floats_n(const std::string & path, size_t n) {
    std::ifstream in(path, std::ios::binary);
    std::vector<float> v(n);
    in.read(reinterpret_cast<char *>(v.data()), sizeof(float) * n);
    return v;
}

static std::vector<float> read_floats(const std::string & path) {
    return read_floats_n(path, 256);
}

static std::vector<unsigned char> read_bytes(const std::string & path, size_t n) {
    std::ifstream in(path, std::ios::binary);
    std::vector<unsigned char> b(n);
    in.read(reinterpret_cast<char *>(b.data()), n);
    return b;
}

int main() {
    float y4[256];
    vela::rt::dequant_q4_k(blk_q4k, y4);
    double max4 = 0.0;
    for (int i = 0; i < 256; ++i) {
        max4 = std::max(max4, std::fabs((double) y4[i] - (double) exp_q4k[i]));
    }
    std::printf("synthetic q4k maxdiff %.3g\n", max4);
    int rc = (max4 < 1e-6) ? 0 : 1;

    const char * dir = std::getenv("VELA_GGUF_GOLDEN");
    if (!dir) {
        std::printf("VELA_GGUF_GOLDEN not set — real-tensor parity skipped\n");
        return rc;
    }

    // matvec-паритет: dot(W[row], x) против dot(package-row, x)
    for (int q = 12; q <= 14; q += 2) {
        const int cols = 2560;  // ne0: контигуален, операнд матвектора
        const std::string base_row = std::string(dir) + "/q" + std::to_string(q);
        const std::vector<unsigned char> row =
            read_bytes(base_row + "_row.bin", cols / 256 * (q == 12 ? 144 : 210));
        const std::vector<float> rowexp = read_floats_n(base_row + "_rowexp.bin", cols);
        std::vector<float> x(cols);
        for (int i = 0; i < cols; ++i) x[i] = std::sin((double) i * 0.01);
        float dot_cpp = 0.0f;
        vela::rt::matvec_row((uint32_t) q, row.data(), (uint32_t) cols, 0, x.data(), &dot_cpp);
        double dot_ref = 0.0;
        for (int i = 0; i < cols; ++i) dot_ref += (double) rowexp[i] * x[i];
        const double rel_dot = std::fabs(dot_cpp - (float) dot_ref) /
                               (std::fabs((float) dot_ref) + 1e-9);
        std::printf("real q%d matvec rel %.3g\n", q, rel_dot);
        if (!(rel_dot < 1e-5)) rc = 1;
    }

    for (int q = 12; q <= 14; q += 2) {
        const size_t block = (q == 12) ? 144 : 210;
        const std::string base = std::string(dir) + "/q" + std::to_string(q);
        const auto blk = read_bytes(base + "_block.bin", block);
        const auto exp = read_floats(base + "_exp.bin");
        float y[256];
        if (q == 12) {
            vela::rt::dequant_q4_k(blk.data(), y);
        } else {
            vela::rt::dequant_q6_k(blk.data(), y);
        }
        const std::vector<float> got(y, y + 256);
        const double rel = rel_maxdiff(got, exp);
        if (std::getenv("VELA_Q6K_DEBUG")) {
            std::printf("dbg d=%.9g q1=%d sc0=%d blk208=%u blk209=%u\n",
                        vela::rt::fp16_to_fp32((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)),
                        (int) (((blk[0] & 0xF) | (((blk[128] >> 0) & 3) << 4)) - 32),
                        (int) ((int8_t) blk[192]),
                        (unsigned) blk[208], (unsigned) blk[209]);
            std::printf("got[0:4]: %.6g %.6g %.6g %.6g | exp[0:4]: %.6g %.6g %.6g %.6g\n",
                        got[0], got[1], got[2], got[3],
                        exp[0], exp[1], exp[2], exp[3]);
        }
        std::printf("real q%d rel maxdiff %.3g\n", q, rel);
        if (!(rel < 1e-5)) rc = 1;
    }
    return rc;
}
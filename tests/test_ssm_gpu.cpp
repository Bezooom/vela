// M4c: SSM-ядра GPU против host: conv+SiLU, L2, F32-matvec, decay/beta, шаг GDN.
#include <rt/gdn.hpp>
#include <rt/ssm_cuda.hpp>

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
    const float u = static_cast<float>(static_cast<double>(x) / 4294967295.0);
    return lo + (hi - lo) * u;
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

static bool to_dev(const void* src, size_t bytes, void** dst) {
    if (cudaMalloc(dst, bytes) != cudaSuccess) return false;
    return cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

int main() {
    uint32_t x = 20261205u;

    // conv1d k=4 + SiLU
    {
        const uint32_t ch = 10240;
        std::vector<float> qkv(ch), hist(3 * ch), cw(4 * ch), host(ch), dev(ch);
        for (auto& v : qkv) v = rnd(x, -1.0f, 1.0f);
        for (auto& v : hist) v = rnd(x, -1.0f, 1.0f);
        for (auto& v : cw) v = rnd(x, -1.0f, 1.0f);
        for (uint32_t c = 0; c < ch; ++c) {
            const float v = cw[4u * c] * hist[c] + cw[4u * c + 1] * hist[ch + c] +
                            cw[4u * c + 2] * hist[2u * ch + c] + cw[4u * c + 3] * qkv[c];
            host[c] = v / (1.0f + std::exp(-v));
        }
        float *d_qkv = nullptr, *d_cw = nullptr, *d_hist = nullptr, *d_sil = nullptr;
        uint32_t* d_pos = nullptr;
        const uint32_t pos0 = 0;  // слот 0: порядок строк [0,1,2], как у линейной истории
        CHECK(to_dev(qkv.data(), qkv.size() * 4, reinterpret_cast<void**>(&d_qkv)));
        CHECK(to_dev(cw.data(), cw.size() * 4, reinterpret_cast<void**>(&d_cw)));
        CHECK(to_dev(hist.data(), hist.size() * 4, reinterpret_cast<void**>(&d_hist)));
        CHECK(to_dev(&pos0, sizeof pos0, reinterpret_cast<void**>(&d_pos)));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sil), ch * 4) == cudaSuccess);
        CHECK(conv_silu_cuda(d_qkv, d_cw, d_hist, d_pos, d_sil, ch));
        CHECK(cudaMemcpy(dev.data(), d_sil, ch * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        const double md = max_rel(host, dev);
        CHECK(md < 1e-5);
        std::printf("conv maxdiff %.2e\n", md);
        // Кольцо: токен pos записан в слот 0, остальные строки не тронуты.
        std::vector<float> ring(3 * ch);
        CHECK(cudaMemcpy(ring.data(), d_hist, ring.size() * 4, cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        double hd = 0.0;
        for (uint32_t c = 0; c < ch; ++c) {
            hd = std::max(hd, std::fabs(static_cast<double>(ring[c]) - qkv[c]));
            hd = std::max(hd, std::fabs(static_cast<double>(ring[ch + c]) - hist[ch + c]));
            hd = std::max(hd, std::fabs(static_cast<double>(ring[2 * ch + c]) - hist[2 * ch + c]));
        }
        CHECK(hd == 0.0);
        cudaFree(d_qkv);
        cudaFree(d_cw);
        cudaFree(d_hist);
        cudaFree(d_pos);
        cudaFree(d_sil);
    }

    // Срез 5: батч двух одинаковых последовательностей, позиция 4 (слот 1).
    {
        const uint32_t ch = 10240;
        std::vector<float> qkv(ch), cw(4 * ch), hist(3 * ch), host(ch);
        for (auto& v : qkv) v = rnd(x, -1.0f, 1.0f);
        for (auto& v : hist) v = rnd(x, -1.0f, 1.0f);
        for (auto& v : cw) v = rnd(x, -1.0f, 1.0f);
        const uint32_t pos = 4;
        const uint32_t k = pos % 3, i1 = (k + 1) % 3, i2 = (k + 2) % 3;
        for (uint32_t c = 0; c < ch; ++c) {
            const float v = cw[4u * c] * hist[k * ch + c] + cw[4u * c + 1] * hist[i1 * ch + c] +
                            cw[4u * c + 2] * hist[i2 * ch + c] + cw[4u * c + 3] * qkv[c];
            host[c] = v / (1.0f + std::exp(-v));
        }
        std::vector<float> q2(2 * ch), h2(6 * ch);
        std::vector<uint32_t> p2 = {pos, pos};
        for (uint32_t b = 0; b < 2; ++b) {
            for (uint32_t c = 0; c < ch; ++c) q2[b * ch + c] = qkv[c];
            for (uint32_t j = 0; j < 3 * ch; ++j) h2[b * 3 * ch + j] = hist[j];
        }
        float *d_qkv = nullptr, *d_cw = nullptr, *d_hist = nullptr, *d_sil = nullptr;
        uint32_t* d_pos = nullptr;
        CHECK(to_dev(q2.data(), q2.size() * 4, reinterpret_cast<void**>(&d_qkv)));
        CHECK(to_dev(cw.data(), cw.size() * 4, reinterpret_cast<void**>(&d_cw)));
        CHECK(to_dev(h2.data(), h2.size() * 4, reinterpret_cast<void**>(&d_hist)));
        CHECK(to_dev(p2.data(), p2.size() * 4, reinterpret_cast<void**>(&d_pos)));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sil), 2 * ch * 4) == cudaSuccess);
        CHECK(conv_silu_batch_cuda(d_qkv, d_cw, d_hist, d_pos, d_sil, ch, 2, 3ull * ch));
        std::vector<float> dev2(2 * ch);
        CHECK(cudaMemcpy(dev2.data(), d_sil, dev2.size() * 4, cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        for (uint32_t b = 0; b < 2; ++b) {
            for (uint32_t c = 0; c < ch; ++c) {
                const double d = std::fabs(static_cast<double>(dev2[b * ch + c] - host[c]));
                CHECK(d < 1e-6);
            }
        }
        std::printf("conv batch exact\n");
        cudaFree(d_qkv);
        cudaFree(d_cw);
        cudaFree(d_hist);
        cudaFree(d_pos);
        cudaFree(d_sil);
    }

    // L2 по группам
    {
        const uint32_t groups = 32, s = 128;
        std::vector<float> v(groups * s), host;
        for (auto& e : v) e = rnd(x, -1.0f, 1.0f);
        host = v;
        for (uint32_t g = 0; g < groups; ++g) {
            float* p = host.data() + static_cast<size_t>(g) * s;
            double ss = 0.0;
            for (uint32_t i = 0; i < s; ++i) ss += static_cast<double>(p[i]) * p[i];
            const float k = 1.0f / std::sqrt(static_cast<float>(ss) + 1e-6f);
            for (uint32_t i = 0; i < s; ++i) p[i] *= k;
        }
        float* d_x = nullptr;
        CHECK(to_dev(v.data(), v.size() * 4, reinterpret_cast<void**>(&d_x)));
        CHECK(l2_norm_cuda(d_x, groups, s));
        std::vector<float> dev(v.size());
        CHECK(cudaMemcpy(dev.data(), d_x, v.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        const double md = max_rel(host, dev);
        CHECK(md < 1e-6);
        std::printf("l2 maxdiff %.2e\n", md);
        cudaFree(d_x);
    }

    // F32 matvec (alpha/beta)
    {
        const uint32_t cols = 5120, rows = 48;
        std::vector<float> w(static_cast<size_t>(cols) * rows), a(cols), host(rows);
        for (auto& v : w) v = rnd(x, -1.0f, 1.0f);
        for (auto& v : a) v = rnd(x, -1.0f, 1.0f);
        for (uint32_t r = 0; r < rows; ++r) {
            const float* row = w.data() + static_cast<size_t>(r) * cols;
            float acc = 0.0f;
            for (uint32_t i = 0; i < cols; ++i) acc += row[i] * a[i];
            host[r] = acc;
        }
        float *d_w = nullptr, *d_a = nullptr, *d_out = nullptr;
        CHECK(to_dev(w.data(), w.size() * 4, reinterpret_cast<void**>(&d_w)));
        CHECK(to_dev(a.data(), a.size() * 4, reinterpret_cast<void**>(&d_a)));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), rows * 4) == cudaSuccess);
        CHECK(matvec_f32_cuda(d_w, cols, rows, d_a, d_out));
        std::vector<float> dev(rows);
        CHECK(cudaMemcpy(dev.data(), d_out, rows * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        const double md = max_rel(host, dev);
        CHECK(md < 1e-5);
        std::printf("matvec_f32 maxdiff %.2e\n", md);
        cudaFree(d_w);
        cudaFree(d_a);
        cudaFree(d_out);
    }

    // decay и beta
    {
        const uint32_t n = 48;
        std::vector<float> alpha(n), bin(n), dt(n), aw(n), host_d(n), host_b(n);
        for (uint32_t i = 0; i < n; ++i) {
            alpha[i] = rnd(x, -2.0f, 2.0f);
            bin[i] = rnd(x, -2.0f, 2.0f);
            dt[i] = rnd(x, -1.0f, 1.0f);
            aw[i] = rnd(x, -1.0f, 0.5f);
            const float sp = (alpha[i] + dt[i]) > 20.0f ? (alpha[i] + dt[i])
                                                        : std::log1p(std::exp(alpha[i] + dt[i]));
            host_d[i] = std::exp(sp * aw[i]);
            host_b[i] = 1.0f / (1.0f + std::exp(-bin[i]));
        }
        float *d_alpha = nullptr, *d_bin = nullptr, *d_dt = nullptr, *d_aw = nullptr;
        float *d_decay = nullptr, *d_beta = nullptr;
        CHECK(to_dev(alpha.data(), n * 4, reinterpret_cast<void**>(&d_alpha)));
        CHECK(to_dev(bin.data(), n * 4, reinterpret_cast<void**>(&d_bin)));
        CHECK(to_dev(dt.data(), n * 4, reinterpret_cast<void**>(&d_dt)));
        CHECK(to_dev(aw.data(), n * 4, reinterpret_cast<void**>(&d_aw)));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_decay), n * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_beta), n * 4) == cudaSuccess);
        CHECK(decay_beta_cuda(d_alpha, d_bin, d_dt, d_aw, d_decay, d_beta, n));
        std::vector<float> ddev(n), bdev(n);
        CHECK(cudaMemcpy(ddev.data(), d_decay, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(bdev.data(), d_beta, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(max_rel(host_d, ddev) < 1e-5);
        CHECK(max_rel(host_b, bdev) < 1e-5);
        std::printf("decay maxdiff %.2e beta maxdiff %.2e\n", max_rel(host_d, ddev),
                    max_rel(host_b, bdev));
        cudaFree(d_alpha);
        cudaFree(d_bin);
        cudaFree(d_dt);
        cudaFree(d_aw);
        cudaFree(d_decay);
        cudaFree(d_beta);
    }

    // Шаг GDN
    {
        const GdnDims gd{128, 16, 48};
        const size_t st = static_cast<size_t>(gd.hv) * gd.s * gd.s;
        std::vector<float> state(st), q(gd.hk * gd.s), k(gd.hk * gd.s), v(gd.hv * gd.s);
        std::vector<float> decay(gd.hv), beta(gd.hv);
        for (auto& e : state) e = rnd(x, -0.05f, 0.05f);
        for (auto& e : q) e = rnd(x, -1.0f, 1.0f);
        for (auto& e : k) e = rnd(x, -1.0f, 1.0f);
        for (auto& e : v) e = rnd(x, -1.0f, 1.0f);
        for (auto& e : decay) e = rnd(x, 0.9f, 0.999f);
        for (auto& e : beta) e = rnd(x, 0.1f, 0.9f);
        std::vector<float> host_out(gd.hv * gd.s), host_state = state;
        std::vector<float> kv(gd.s), delta(gd.s);
        gdn_step(host_state.data(), gd, q.data(), k.data(), v.data(), decay.data(), beta.data(),
                 host_out.data(), kv.data(), delta.data());
        float *d_state = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
        float *d_decay = nullptr, *d_beta = nullptr, *d_out = nullptr;
        CHECK(to_dev(state.data(), state.size() * 4, reinterpret_cast<void**>(&d_state)));
        CHECK(to_dev(q.data(), q.size() * 4, reinterpret_cast<void**>(&d_q)));
        CHECK(to_dev(k.data(), k.size() * 4, reinterpret_cast<void**>(&d_k)));
        CHECK(to_dev(v.data(), v.size() * 4, reinterpret_cast<void**>(&d_v)));
        CHECK(to_dev(decay.data(), decay.size() * 4, reinterpret_cast<void**>(&d_decay)));
        CHECK(to_dev(beta.data(), beta.size() * 4, reinterpret_cast<void**>(&d_beta)));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), host_out.size() * 4) == cudaSuccess);
        CHECK(gdn_step_cuda(d_state, gd.s, gd.hk, gd.hv, d_q, d_k, d_v, d_decay, d_beta, d_out));
        std::vector<float> dev_out(host_out.size());
        std::vector<float> dev_state(state.size());
        CHECK(cudaMemcpy(dev_out.data(), d_out, host_out.size() * 4, cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        CHECK(cudaMemcpy(dev_state.data(), d_state, state.size() * 4, cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        const double mo = max_rel(host_out, dev_out);
        const double ms = max_rel(host_state, dev_state);
        CHECK(mo < 1e-4 && ms < 1e-4);
        std::printf("gdn out maxdiff %.2e state maxdiff %.2e\n", mo, ms);
        cudaFree(d_state);
        cudaFree(d_q);
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_decay);
        cudaFree(d_beta);
        cudaFree(d_out);
    }

    if (failures == 0) std::printf("OK: rt ssm gpu\n");
    return failures == 0 ? 0 : 1;
}

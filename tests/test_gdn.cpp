// S5: рекуррентность Gated DeltaNet против независимого FP64-оракула.
// Оракул написан отдельно от gdn.hpp: другой порядок циклов, double, прямой перебор.
#include <rt/gdn.hpp>

#include <cmath>
#include <cstdint>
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

namespace {

uint64_t lcg_state = 12345;

float rnd() {
    lcg_state = lcg_state * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>((lcg_state >> 33) % 2001) / 1000.0f - 1.0f;  // [-1, 1]
}

// Оракул в double: S^T k, delta, обновление, S^T q / sqrt(s).
// Всё пишется заново, без вызовов gdn_step, чтобы тест ловил ошибку индексации.
std::vector<double> oracle(const std::vector<double>& state0, int s, int hk, int hv,
                           const std::vector<double>& q, const std::vector<double>& k,
                           const std::vector<double>& v, const std::vector<double>& g,
                           const std::vector<double>& beta) {
    std::vector<double> st = state0;
    // S[h][i][j] -> st[h*s*s + i*s + j]
    for (int h = 0; h < hv; ++h) {
        const int kh = h % hk;
        for (int j = 0; j < s; ++j) {
            double kv = 0.0;
            for (int i = 0; i < s; ++i) kv += st[h * s * s + i * s + j] * k[kh * s + i];
            const double delta = (v[h * s + j] - g[h] * kv) * beta[h];
            for (int i = 0; i < s; ++i) {
                st[h * s * s + i * s + j] = g[h] * st[h * s * s + i * s + j] + k[kh * s + i] * delta;
            }
        }
    }
    std::vector<double> out(static_cast<size_t>(hv) * s);
    for (int h = 0; h < hv; ++h) {
        const int kh = h % hk;
        for (int j = 0; j < s; ++j) {
            double acc = 0.0;
            for (int i = 0; i < s; ++i) acc += st[h * s * s + i * s + j] * q[kh * s + i];
            out[h * s + j] = acc / std::sqrt(static_cast<double>(s));
        }
    }
    return out;
}

}  // namespace

int main() {
    for (int trial = 0; trial < 3; ++trial) {
        GdnDims d;
        d.s = 16;
        d.hk = 2;
        d.hv = 6;
        const size_t nqk = static_cast<size_t>(d.hk) * d.s;
        const size_t nv = static_cast<size_t>(d.hv) * d.s;
        const size_t nst = static_cast<size_t>(d.hv) * d.s * d.s;

        std::vector<float> q(nqk), k(nqk), v(nv), g(d.hv), b(d.hv), st(nst), out(nv);
        std::vector<float> kv(d.s), delta(d.s);
        for (float& x : q) x = rnd();
        for (float& x : k) x = rnd();
        for (float& x : v) x = rnd();
        for (float& x : st) x = rnd() * 0.1f;
        for (int h = 0; h < static_cast<int>(d.hv); ++h) {
            g[h] = 0.5f + 0.4f * std::fabs(rnd());
            b[h] = 0.2f + 0.7f * std::fabs(rnd());
        }
        std::vector<double> qd(q.begin(), q.end()), kd(k.begin(), k.end()), vd(v.begin(), v.end());
        std::vector<double> gd(g.begin(), g.end()), bd(b.begin(), b.end());
        std::vector<double> std0(st.begin(), st.end());
        std::vector<double> ref = oracle(std0, d.s, d.hk, d.hv, qd, kd, vd, gd, bd);

        gdn_step(st.data(), d, q.data(), k.data(), v.data(), g.data(), b.data(), out.data(),
                 kv.data(), delta.data());

        double worst_o = 0.0;
        for (size_t i = 0; i < nv; ++i) worst_o = std::max(worst_o, std::fabs(out[i] - ref[i]));
        CHECK(worst_o < 2e-5);

        // Свойство нулевого состояния: o = (k.q)/sqrt(s) * beta * v, от g не зависит.
        std::vector<float> zero(nst, 0.0f), out0(nv), out0b(nv);
        std::vector<float> gzero(d.hv, 0.0f), gone(d.hv, 1.0f);
        gdn_step(zero.data(), d, q.data(), k.data(), v.data(), gzero.data(), b.data(), out0.data(),
                 kv.data(), delta.data());
        std::vector<float> zero2(nst, 0.0f);
        gdn_step(zero2.data(), d, q.data(), k.data(), v.data(), gone.data(), b.data(), out0b.data(),
                 kv.data(), delta.data());
        for (int h = 0; h < static_cast<int>(d.hv); ++h) {
            const int kh = h % d.hk;
            double dot = 0.0;
            for (uint32_t i = 0; i < d.s; ++i) {
                dot += static_cast<double>(k[kh * d.s + i]) * q[kh * d.s + i];
            }
            const double scale = dot / std::sqrt(static_cast<double>(d.s)) * b[h];
            for (uint32_t j = 0; j < d.s; ++j) {
                const double want = scale * v[h * d.s + j];
                CHECK(std::fabs(out0[h * d.s + j] - want) < 1e-5);
                CHECK(std::fabs(out0[h * d.s + j] - out0b[h * d.s + j]) < 1e-6);
            }
        }

        // beta = 0 из нулевого состояния: состояние и выход остаются нулевыми.
        std::vector<float> zero3(nst, 0.0f), outb(nv);
        std::vector<float> b0(d.hv, 0.0f);
        gdn_step(zero3.data(), d, q.data(), k.data(), v.data(), g.data(), b0.data(), outb.data(),
                 kv.data(), delta.data());
        for (size_t i = 0; i < nst; ++i) CHECK(zero3[i] == 0.0f);
        for (size_t i = 0; i < nv; ++i) CHECK(outb[i] == 0.0f);
    }

    if (failures == 0) std::printf("gdn ok\n");
    return failures == 0 ? 0 : 1;
}

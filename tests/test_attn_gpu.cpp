// M4c: attention-ядра GPU против host: RMS по головам, RoPE, KV f16, внимание с гейтом.
#include <rt/attn_cuda.hpp>
#include <rt/gguf.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace vela::rt;

static int failures = 0;

// pos читается ядром с устройства: тест держит его в device-скаляре.
static const uint32_t* pos_dev(uint32_t pos) {
    static uint32_t* d = nullptr;
    if (!d) cudaMalloc(reinterpret_cast<void**>(&d), sizeof(uint32_t));
    cudaMemcpy(d, &pos, sizeof pos, cudaMemcpyHostToDevice);
    return d;
}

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

static float round_f16(float x) { return f16_to_f32(f32_to_f16(x)); }

static void apply_rope_host(float* x, uint32_t n_rot, uint32_t pos, float base) {
    const float scale = std::pow(base, -2.0f / static_cast<float>(n_rot));
    const uint32_t half = n_rot / 2;
    float theta = static_cast<float>(pos);
    for (uint32_t i = 0; i < half; ++i) {
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x0 = x[i];
        const float x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        theta *= scale;
    }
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

    // RMS по головам
    {
        const uint32_t heads = 24, s = 256;
        std::vector<float> v(heads * s), w(s), host;
        for (auto& e : v) e = rnd(x, -1.0f, 1.0f);
        for (auto& e : w) e = rnd(x, 0.5f, 1.5f);
        host = v;
        for (uint32_t h = 0; h < heads; ++h) {
            float* p = host.data() + static_cast<size_t>(h) * s;
            double ss = 0.0;
            for (uint32_t i = 0; i < s; ++i) ss += static_cast<double>(p[i]) * p[i];
            const float r = 1.0f / std::sqrt(static_cast<float>(ss / s) + 1e-6f);
            for (uint32_t i = 0; i < s; ++i) p[i] *= r * w[i];
        }
        float *d_x = nullptr, *d_w = nullptr;
        CHECK(to_dev(v.data(), v.size() * 4, reinterpret_cast<void**>(&d_x)));
        CHECK(to_dev(w.data(), w.size() * 4, reinterpret_cast<void**>(&d_w)));
        CHECK(rms_norm_heads_cuda(d_x, heads, s, d_w, 1e-6f));
        std::vector<float> dev(v.size());
        CHECK(cudaMemcpy(dev.data(), d_x, v.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        const double md = max_rel(host, dev);
        CHECK(md < 1e-6);
        std::printf("rms maxdiff %.2e\n", md);
        cudaFree(d_x);
        cudaFree(d_w);
    }

    // RoPE
    {
        const uint32_t heads = 24, head_dim = 256, n_rot = 64, pos = 7;
        std::vector<float> v(heads * head_dim), host;
        for (auto& e : v) e = rnd(x, -1.0f, 1.0f);
        host = v;
        for (uint32_t h = 0; h < heads; ++h) {
            apply_rope_host(host.data() + static_cast<size_t>(h) * head_dim, n_rot, pos, 1e7f);
        }
        float* d_x = nullptr;
        CHECK(to_dev(v.data(), v.size() * 4, reinterpret_cast<void**>(&d_x)));
        CHECK(rope_cuda(d_x, heads, head_dim, n_rot, pos_dev(pos), 1e7f));
        std::vector<float> dev(v.size());
        CHECK(cudaMemcpy(dev.data(), d_x, v.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        const double md = max_rel(host, dev);
        CHECK(md < 1e-5);
        std::printf("rope maxdiff %.2e\n", md);
        cudaFree(d_x);
    }

    const uint32_t n_head = 24, n_kv = 4, head = 256, cap = 64, ctx = 64, pos = 63;
    std::vector<float> q(n_head * head), gate(n_head * head);
    for (auto& e : q) e = rnd(x, -1.0f, 1.0f);
    for (auto& e : gate) e = rnd(x, -1.0f, 1.0f);

    // KV-запись с f16-округлением
    std::vector<float> k(n_kv * head), vv(n_kv * head);
    for (auto& e : k) e = rnd(x, -1.0f, 1.0f);
    for (auto& e : vv) e = rnd(x, -1.0f, 1.0f);
    std::vector<float> kc(static_cast<size_t>(n_kv) * cap * head, 0.0f);
    std::vector<float> vc(kc.size(), 0.0f);
    for (uint32_t h = 0; h < n_kv; ++h) {
        for (uint32_t i = 0; i < head; ++i) {
            kc[(static_cast<size_t>(pos) * n_kv + h) * head + i] = round_f16(k[h * head + i]);
            vc[(static_cast<size_t>(pos) * n_kv + h) * head + i] = round_f16(vv[h * head + i]);
        }
    }
    {
        float *d_k = nullptr, *d_v = nullptr;
        uint16_t *d_kc = nullptr, *d_vc = nullptr;
        CHECK(to_dev(k.data(), k.size() * 4, reinterpret_cast<void**>(&d_k)));
        CHECK(to_dev(vv.data(), vv.size() * 4, reinterpret_cast<void**>(&d_v)));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_kc), kc.size() * 2) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_vc), vc.size() * 2) == cudaSuccess);
        CHECK(cudaMemset(d_kc, 0, kc.size() * 2) == cudaSuccess);
        CHECK(cudaMemset(d_vc, 0, vc.size() * 2) == cudaSuccess);
        CHECK(kv_store_cuda(d_k, d_v, n_kv, head, d_kc, d_vc, pos_dev(pos), cap));
        std::vector<uint16_t> kdev(kc.size()), vdev(vc.size());
        CHECK(cudaMemcpy(kdev.data(), d_kc, kc.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(vdev.data(), d_vc, vc.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        std::vector<uint16_t> kexp(kc.size()), vexp(vc.size());
        for (size_t i = 0; i < kc.size(); ++i) {
            kexp[i] = f32_to_f16(kc[i]);
            vexp[i] = f32_to_f16(vc[i]);
        }
        CHECK(kdev == kexp);
        CHECK(vdev == vexp);
        std::printf("kv store exact\n");
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_kc);
        cudaFree(d_vc);
    }

    // Срез 5: запись KV двух последовательностей в соседние блоки кэша.
    {
        const uint64_t elems = kc.size();
        std::vector<float> k2(2 * k.size()), v2(2 * vv.size());
        for (size_t i = 0; i < k.size(); ++i) {
            k2[i] = k[i];
            k2[k.size() + i] = -k[i] * 0.5f;
            v2[i] = vv[i];
            v2[vv.size() + i] = vv[i] * 0.25f;
        }
        float *d_k = nullptr, *d_v = nullptr;
        uint16_t *d_kc = nullptr, *d_vc = nullptr;
        uint32_t* d_pos = nullptr;
        CHECK(to_dev(k2.data(), k2.size() * 4, reinterpret_cast<void**>(&d_k)));
        CHECK(to_dev(v2.data(), v2.size() * 4, reinterpret_cast<void**>(&d_v)));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_kc), 2 * elems * 2) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_vc), 2 * elems * 2) == cudaSuccess);
        CHECK(cudaMemset(d_kc, 0, 2 * elems * 2) == cudaSuccess);
        CHECK(cudaMemset(d_vc, 0, 2 * elems * 2) == cudaSuccess);
        const std::vector<uint32_t> pos2 = {pos, pos};
        CHECK(to_dev(pos2.data(), pos2.size() * 4, reinterpret_cast<void**>(&d_pos)));
        CHECK(kv_store_batch_cuda(d_k, d_v, n_kv, head, d_kc, d_vc, elems, d_pos, cap, 2));
        std::vector<uint16_t> kdev(2 * elems), vdev(2 * elems);
        CHECK(cudaMemcpy(kdev.data(), d_kc, kdev.size() * 2, cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        CHECK(cudaMemcpy(vdev.data(), d_vc, vdev.size() * 2, cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        for (uint32_t b = 0; b < 2; ++b) {
            for (uint32_t h = 0; h < n_kv; ++h) {
                for (uint32_t i = 0; i < head; ++i) {
                    const size_t dst = static_cast<size_t>(b) * elems +
                                       (static_cast<size_t>(pos) * n_kv + h) * head + i;
                    const size_t src = static_cast<size_t>(b) * n_kv * head + h * head + i;
                    CHECK(kdev[dst] == f32_to_f16(k2[src]));
                    CHECK(vdev[dst] == f32_to_f16(v2[src]));
                }
            }
        }
        std::printf("kv store batch exact\n");
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_kc);
        cudaFree(d_vc);
        cudaFree(d_pos);
    }

    // Внимание: KV заполнен для всех позиций, gейт отдельным массивом.
    for (uint32_t h = 0; h < n_kv; ++h) {
        for (uint32_t j = 0; j <= pos; ++j) {
            for (uint32_t i = 0; i < head; ++i) {
                kc[(static_cast<size_t>(j) * n_kv + h) * head + i] =
                    round_f16(rnd(x, -1.0f, 1.0f));
                vc[(static_cast<size_t>(j) * n_kv + h) * head + i] =
                    round_f16(rnd(x, -1.0f, 1.0f));
            }
        }
    }
    std::vector<float> host(n_head * head);
    const uint32_t group = n_head / n_kv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head));
    for (uint32_t h = 0; h < n_head; ++h) {
        const uint32_t kh = h / group;
        std::vector<float> sc(pos + 1);
        float mx = -INFINITY;
        for (uint32_t j = 0; j <= pos; ++j) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < head; ++i) {
                acc += round_f16(q[static_cast<size_t>(h) * head + i]) *
                       kc[(static_cast<size_t>(j) * n_kv + kh) * head + i];
            }
            sc[j] = acc * scale;
            mx = std::max(mx, sc[j]);
        }
        float sum = 0.0f;
        for (uint32_t j = 0; j <= pos; ++j) {
            sc[j] = std::exp(sc[j] - mx);
            sum += sc[j];
        }
        for (uint32_t i = 0; i < head; ++i) {
            float acc = 0.0f;
            for (uint32_t j = 0; j <= pos; ++j) {
                acc += sc[j] / sum * vc[(static_cast<size_t>(j) * n_kv + kh) * head + i];
            }
            const float g = 1.0f / (1.0f + std::exp(-gate[static_cast<size_t>(h) * head + i]));
            host[static_cast<size_t>(h) * head + i] = acc * g;
        }
    }
    {
        float *d_q = nullptr, *d_gate = nullptr;
        uint16_t *d_kc = nullptr, *d_vc = nullptr;
        float *d_out = nullptr, *d_scores = nullptr;
        CHECK(to_dev(q.data(), q.size() * 4, reinterpret_cast<void**>(&d_q)));
        CHECK(to_dev(gate.data(), gate.size() * 4, reinterpret_cast<void**>(&d_gate)));
        std::vector<uint16_t> kh(kc.size()), vh(vc.size());
        for (size_t i = 0; i < kc.size(); ++i) {
            kh[i] = f32_to_f16(kc[i]);
            vh[i] = f32_to_f16(vc[i]);
        }
        CHECK(to_dev(kh.data(), kh.size() * 2, reinterpret_cast<void**>(&d_kc)));
        CHECK(to_dev(vh.data(), vh.size() * 2, reinterpret_cast<void**>(&d_vc)));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), host.size() * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_scores),
                         static_cast<size_t>(n_head) * ctx * 4) == cudaSuccess);
        CHECK(attention_cuda(d_q, d_kc, d_vc, n_head, n_kv, head, pos_dev(pos), cap, ctx,
                             d_gate, d_out, d_scores));
        std::vector<float> dev(host.size());
        CHECK(cudaMemcpy(dev.data(), d_out, host.size() * 4, cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        const double md = max_rel(host, dev);
        CHECK(md < 1e-5);
        std::printf("attention maxdiff %.2e\n", md);
        cudaFree(d_q);
        cudaFree(d_gate);
        cudaFree(d_kc);
        cudaFree(d_vc);
        cudaFree(d_out);
        cudaFree(d_scores);
    }

    // Tiled prefill: полосы ключей не должны пересекаться на неделимых на 32
    // позициях. Сверка с attention_batch_cuda, где каждая query - свой блок.
    {
        const uint32_t cap2 = 1100, ctx2 = 1100;
        const uint32_t poss[3] = {0, 100, 1030};
        std::vector<float> q2(n_head * head), g2(n_head * head);
        for (auto& e : q2) e = rnd(x, -1.0f, 1.0f);
        for (auto& e : g2) e = rnd(x, -1.0f, 1.0f);
        std::vector<uint16_t> kh(static_cast<size_t>(cap2) * n_kv * head);
        std::vector<uint16_t> vh(kh.size());
        for (auto& e : kh) e = f32_to_f16(rnd(x, -1.0f, 1.0f));
        for (auto& e : vh) e = f32_to_f16(rnd(x, -1.0f, 1.0f));
        float *d_q = nullptr, *d_g = nullptr, *d_ob = nullptr, *d_ot = nullptr,
              *d_scores = nullptr;
        uint16_t *d_kc = nullptr, *d_vc = nullptr;
        float *d_num = nullptr, *d_max = nullptr, *d_sum = nullptr;
        CHECK(to_dev(q2.data(), q2.size() * 4, reinterpret_cast<void**>(&d_q)));
        CHECK(to_dev(g2.data(), g2.size() * 4, reinterpret_cast<void**>(&d_g)));
        CHECK(to_dev(kh.data(), kh.size() * 2, reinterpret_cast<void**>(&d_kc)));
        CHECK(to_dev(vh.data(), vh.size() * 2, reinterpret_cast<void**>(&d_vc)));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ob), q2.size() * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ot), q2.size() * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_scores),
                         static_cast<size_t>(n_head) * ctx2 * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_num),
                         static_cast<size_t>(16) * 16 * n_head * head * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_max),
                         static_cast<size_t>(16) * 16 * n_head * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sum),
                         static_cast<size_t>(16) * 16 * n_head * 4) == cudaSuccess);
        float* d_sct = nullptr;
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sct),
                         static_cast<size_t>(16) * 16 * n_head * (cap2 / 16 + 2) * 4) ==
              cudaSuccess);
        std::vector<float> ob(q2.size()), ot(q2.size());
        for (uint32_t p : poss) {
            CHECK(attention_batch_cuda(d_q, d_kc, d_vc, n_head, n_kv, head, p, pos_dev(p), 1,
                                       cap2, ctx2, d_g, d_ob, d_scores));
            CHECK(attention_tile_cuda(d_q, d_kc, d_vc, nullptr, 0, n_head, n_kv, head, p, pos_dev(p), 1,
                                      cap2, 16, d_num, d_max, d_sum, d_sct, d_g, d_ot));
            CHECK(cudaMemcpy(ob.data(), d_ob, ob.size() * 4, cudaMemcpyDeviceToHost) ==
                  cudaSuccess);
            CHECK(cudaMemcpy(ot.data(), d_ot, ot.size() * 4, cudaMemcpyDeviceToHost) ==
                  cudaSuccess);
            const double md = max_rel(ob, ot);
            std::printf("tile parity pos=%u maxdiff %.2e\n", p, md);
            CHECK(md < 1e-4);
        }
        // Чанк 16: один вызов tile против 16 блоков batch, числа те же.
        {
            std::vector<float> q16(static_cast<size_t>(16) * n_head * head);
            std::vector<float> g16(q16.size());
            for (auto& e : q16) e = rnd(x, -1.0f, 1.0f);
            for (auto& e : g16) e = rnd(x, -1.0f, 1.0f);
            float *dq16 = nullptr, *dg16 = nullptr, *dob16 = nullptr, *dot16 = nullptr,
                  *dsc16 = nullptr;
            uint32_t* dpos16 = nullptr;
            CHECK(to_dev(q16.data(), q16.size() * 4, reinterpret_cast<void**>(&dq16)));
            CHECK(to_dev(g16.data(), g16.size() * 4, reinterpret_cast<void**>(&dg16)));
            CHECK(cudaMalloc(reinterpret_cast<void**>(&dob16), q16.size() * 4) == cudaSuccess);
            CHECK(cudaMalloc(reinterpret_cast<void**>(&dot16), q16.size() * 4) == cudaSuccess);
            CHECK(cudaMalloc(reinterpret_cast<void**>(&dsc16),
                             static_cast<size_t>(16) * n_head * ctx2 * 4) == cudaSuccess);
            std::vector<uint32_t> pp(16);
            std::vector<float> ob16(q16.size()), ot16(q16.size());
            for (uint32_t p0 : {100u, 1030u}) {
                for (uint32_t i = 0; i < 16; ++i) pp[i] = p0 + i;
                CHECK(to_dev(pp.data(), pp.size() * 4, reinterpret_cast<void**>(&dpos16)));
                CHECK(attention_batch_cuda(dq16, d_kc, d_vc, n_head, n_kv, head, p0, dpos16, 16,
                                           cap2, ctx2, dg16, dob16, dsc16));
                CHECK(attention_tile_cuda(dq16, d_kc, d_vc, nullptr, 0, n_head, n_kv, head, p0, dpos16, 16,
                                          cap2, 16, d_num, d_max, d_sum, d_sct, dg16, dot16));
                CHECK(cudaMemcpy(ob16.data(), dob16, ob16.size() * 4,
                                 cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(cudaMemcpy(ot16.data(), dot16, ot16.size() * 4,
                                 cudaMemcpyDeviceToHost) == cudaSuccess);
                const double md16 = max_rel(ob16, ot16);
                std::printf("tile16 parity pos0=%u maxdiff %.2e\n", p0, md16);
                CHECK(md16 < 1e-4);
            }
            cudaFree(dq16);
            cudaFree(dg16);
            cudaFree(dob16);
            cudaFree(dot16);
            cudaFree(dsc16);
            cudaFree(dpos16);
        }
        cudaFree(d_q);
        cudaFree(d_g);
        cudaFree(d_ob);
        cudaFree(d_ot);
        cudaFree(d_scores);
        cudaFree(d_kc);
        cudaFree(d_vc);
        cudaFree(d_sct);
        cudaFree(d_num);
        cudaFree(d_max);
        cudaFree(d_sum);
    }

    // Срез 5: батч двух независимых последовательностей тем же ядром; KV-блоки
    // лежат подряд, сверка каждого выхода с host-эталоном одного токена.
    {
        const uint64_t elems = kc.size();
        std::vector<uint16_t> kh(elems), vh(elems);
        for (size_t i = 0; i < elems; ++i) {
            kh[i] = f32_to_f16(kc[i]);
            vh[i] = f32_to_f16(vc[i]);
        }
        std::vector<float> q2(2 * q.size()), g2(2 * gate.size());
        for (size_t i = 0; i < q.size(); ++i) {
            q2[i] = q[i];
            q2[q.size() + i] = q[i];
            g2[i] = gate[i];
            g2[gate.size() + i] = gate[i];
        }
        float *d_q = nullptr, *d_gate = nullptr, *d_out = nullptr, *d_scores = nullptr;
        uint16_t *d_kc = nullptr, *d_vc = nullptr;
        uint32_t* d_pos = nullptr;
        CHECK(to_dev(q2.data(), q2.size() * 4, reinterpret_cast<void**>(&d_q)));
        CHECK(to_dev(g2.data(), g2.size() * 4, reinterpret_cast<void**>(&d_gate)));
        std::vector<uint16_t> kc2(2 * elems), vc2(2 * elems);
        for (size_t i = 0; i < elems; ++i) {
            kc2[i] = kh[i];
            kc2[elems + i] = kh[i];
            vc2[i] = vh[i];
            vc2[elems + i] = vh[i];
        }
        CHECK(to_dev(kc2.data(), kc2.size() * 2, reinterpret_cast<void**>(&d_kc)));
        CHECK(to_dev(vc2.data(), vc2.size() * 2, reinterpret_cast<void**>(&d_vc)));
        const std::vector<uint32_t> pos2 = {pos, pos};
        CHECK(to_dev(pos2.data(), pos2.size() * 4, reinterpret_cast<void**>(&d_pos)));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), 2 * host.size() * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_scores), 2ull * n_head * ctx * 4) ==
              cudaSuccess);
        CHECK(attention_seq_batch_cuda(d_q, d_kc, d_vc, n_head, n_kv, head, elems, d_pos, cap,
                                       ctx, d_gate, d_out, d_scores, 2));
        std::vector<float> dev(2 * host.size());
        CHECK(cudaMemcpy(dev.data(), d_out, dev.size() * 4, cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        std::vector<float> ref(2 * host.size());
        for (size_t i = 0; i < host.size(); ++i) {
            ref[i] = host[i];
            ref[host.size() + i] = host[i];
        }
        const double md = max_rel(ref, dev);
        CHECK(md < 1e-6);
        std::printf("attention batch maxdiff %.2e\n", md);
        cudaFree(d_q);
        cudaFree(d_gate);
        cudaFree(d_kc);
        cudaFree(d_vc);
        cudaFree(d_pos);
        cudaFree(d_out);
        cudaFree(d_scores);
    }

    // K8/V4: те же q/gate и KV, но кэш в int8/int4; сверка с host-эталоном по допуску.
    {
        const uint32_t stride = 8 + head + (head + 1) / 2;
        const size_t bytes = static_cast<size_t>(n_kv) * cap * stride;
        uint8_t* d_cache = nullptr;
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_cache), bytes) == cudaSuccess);
        CHECK(cudaMemset(d_cache, 0, bytes) == cudaSuccess);
        float *d_kin = nullptr, *d_vin = nullptr, *d_q = nullptr, *d_gate = nullptr;
        float *d_out = nullptr, *d_scores = nullptr;
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_kin), n_kv * head * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_vin), n_kv * head * 4) == cudaSuccess);
        CHECK(to_dev(q.data(), q.size() * 4, reinterpret_cast<void**>(&d_q)));
        CHECK(to_dev(gate.data(), gate.size() * 4, reinterpret_cast<void**>(&d_gate)));
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), host.size() * 4) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_scores),
                         static_cast<size_t>(n_head) * ctx * 4) == cudaSuccess);
        std::vector<float> kin(n_kv * head), vin(n_kv * head);
        for (uint32_t j = 0; j <= pos; ++j) {
            for (uint32_t h = 0; h < n_kv; ++h) {
                for (uint32_t i = 0; i < head; ++i) {
                    kin[static_cast<size_t>(h) * head + i] =
                        kc[(static_cast<size_t>(j) * n_kv + h) * head + i];
                    vin[static_cast<size_t>(h) * head + i] =
                        vc[(static_cast<size_t>(j) * n_kv + h) * head + i];
                }
            }
            CHECK(cudaMemcpy(d_kin, kin.data(), kin.size() * 4, cudaMemcpyHostToDevice) ==
                  cudaSuccess);
            CHECK(cudaMemcpy(d_vin, vin.data(), vin.size() * 4, cudaMemcpyHostToDevice) ==
                  cudaSuccess);
            CHECK(kv_store_q_cuda(d_kin, d_vin, n_kv, head, d_cache, stride, pos_dev(j), cap));
        }
        CHECK(attention_q_cuda(d_q, d_cache, n_head, n_kv, head, stride, pos_dev(pos), cap, ctx,
                               d_gate, d_out, d_scores));
        std::vector<float> qdev(host.size());
        CHECK(cudaMemcpy(qdev.data(), d_out, host.size() * 4, cudaMemcpyDeviceToHost) ==
              cudaSuccess);
        const double qmd = max_rel(host, qdev);
        std::printf("attention k8v4 maxrel %.3e\n", qmd);
        CHECK(qmd < 5e-2);
        cudaFree(d_kin);
        cudaFree(d_vin);
        cudaFree(d_q);
        cudaFree(d_gate);
        cudaFree(d_out);
        cudaFree(d_scores);
        cudaFree(d_cache);
    }

    if (failures == 0) std::printf("OK: rt attn gpu\n");
    return failures == 0 ? 0 : 1;
}

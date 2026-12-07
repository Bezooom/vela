// M4c: оркестрация GPU-слоя 0 (SSM) на реальных весах Bonsai.
// Сверка с host `velart layers --last 0`: суммы/abs `l_out-0`.
#include <rt/attn_cuda.hpp>
#include <rt/ffn_cuda.hpp>
#include <rt/gguf.hpp>
#include <rt/hadamard.hpp>
#include <rt/matvec_ptq1_cuda.hpp>
#include <rt/ptq1.hpp>
#include <rt/ssm_cuda.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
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

static std::string tn(int il, const char* s) {
    char b[96];
    std::snprintf(b, sizeof b, "blk.%d.%s", il, s);
    return b;
}

static void quantize_q8(const std::vector<float>& a, std::vector<int8_t>& q,
                        std::vector<float>& d) {
    const uint32_t cols = static_cast<uint32_t>(a.size());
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

static uint8_t* dev_ptq1(const GgufFile& g, const GgufTensor& t) {
    const uint32_t cols = static_cast<uint32_t>(t.dims[0]);
    const uint32_t rows = static_cast<uint32_t>(t.dims[1]);
    const size_t bytes = static_cast<size_t>(rows) * (cols / kPtq1Group) * kPtq1BlockBytes;
    uint8_t* d = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d), bytes) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, g.data(t), bytes, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    return d;
}

static float* dev_f32(const GgufFile& g, const GgufTensor& t, size_t n) {
    float* d = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d), n * sizeof(float)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, g.data(t), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return nullptr;
    }
    return d;
}

static bool matvec_dev(const uint8_t* d_w, uint32_t cols, uint32_t rows, const float* d_a,
                       float* d_out, int8_t* d_aq, float* d_ad) {
    std::vector<float> a(cols);
    if (cudaMemcpy(a.data(), d_a, cols * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    std::vector<int8_t> q;
    std::vector<float> d;
    quantize_q8(a, q, d);
    if (cudaMemcpy(d_aq, q.data(), cols, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(d_ad, d.data(), (cols / 32) * sizeof(float), cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        return false;
    }
    return matvec_ptq1_cuda(d_w, cols, rows, d_aq, d_ad, d_out);
}


static bool pick_device() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return false;
    if (n == 1) {
        if (cudaSetDevice(0) != cudaSuccess) return false;
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) std::printf("cuda device 0 free %zu MiB\n", f >> 20);
        return true;
    }
    int best = 0;
    size_t bestfree = 0;
    for (int i = 0; i < n; ++i) {
        size_t f = 0, t = 0;
        if (cudaSetDevice(i) != cudaSuccess || cudaMemGetInfo(&f, &t) != cudaSuccess) continue;
        if (f > bestfree) {
            bestfree = f;
            best = i;
        }
    }
    if (cudaSetDevice(best) != cudaSuccess) return false;
    std::printf("cuda device %d free %zu MiB\n", best, bestfree >> 20);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: test_layer0_gpu VELART MODEL\n");
        return 2;
    }
    if (!pick_device()) { std::printf("FAIL: no CUDA device\n"); return 1; }
    const char* velart = argv[1];
    const char* model = argv[2];

    // Host-эталон: l_out-0 из velart layers --last 0.
    double h_sum = 0.0, h_abs = 0.0, h_s[6] = {0};
    {
        std::string cmd = std::string(velart) + " layers \"" + model +
                          "\" --tokens 1 --last 0 2>/dev/null";
        FILE* p = popen(cmd.c_str(), "r");
        if (!p) {
            std::printf("FAIL: popen\n");
            return 1;
        }
        char line[4096];
        bool found = false;
        while (std::fgets(line, sizeof line, p)) {
            if (std::strncmp(line, "l_out-0 ", 8) == 0) {
                std::sscanf(line, "l_out-0 %lf %lf %lf %lf %lf %lf sum %lf abs %lf", &h_s[0],
                            &h_s[1], &h_s[2], &h_s[3], &h_s[4], &h_s[5], &h_sum, &h_abs);
                found = true;
                break;
            }
        }
        pclose(p);
        if (!found) {
            std::printf("FAIL: l_out-0 not found in host output\n");
            return 1;
        }
    }

    GgufFile g;
    std::string err;
    if (!g.open(model, err)) {
        std::printf("FAIL: %s\n", err.c_str());
        return 1;
    }
    HadamardMeta hm;
    if (!parse_hadamard(g, hm, err)) {
        std::printf("FAIL: %s\n", err.c_str());
        return 1;
    }
    const GgufTensor* emb = g.find("token_embd.weight");
    const GgufTensor* an = g.find(tn(0, "attn_norm.weight"));
    const GgufTensor* wqkv = g.find(tn(0, "attn_qkv.weight"));
    const GgufTensor* cw = g.find(tn(0, "ssm_conv1d.weight"));
    const GgufTensor* wa = g.find(tn(0, "ssm_alpha.weight"));
    const GgufTensor* wb = g.find(tn(0, "ssm_beta.weight"));
    const GgufTensor* da = g.find(tn(0, "ssm_a"));
    const GgufTensor* dt = g.find(tn(0, "ssm_dt.bias"));
    const GgufTensor* gn = g.find(tn(0, "ssm_norm.weight"));
    const GgufTensor* wg = g.find(tn(0, "attn_gate.weight"));
    const GgufTensor* wo = g.find(tn(0, "ssm_out.weight"));
    const GgufTensor* pn = g.find(tn(0, "post_attention_norm.weight"));
    const GgufTensor* fgt = g.find(tn(0, "ffn_gate.weight"));
    const GgufTensor* fup = g.find(tn(0, "ffn_up.weight"));
    const GgufTensor* fdn = g.find(tn(0, "ffn_down.weight"));
    if (!emb || !an || !wqkv || !cw || !wa || !wb || !da || !dt || !gn || !wg || !wo || !pn ||
        !fgt || !fup || !fdn) {
        std::printf("FAIL: layer 0 tensors missing\n");
        return 1;
    }
    const uint32_t hidden = static_cast<uint32_t>(emb->dims[0]);
    const uint32_t conv_out = static_cast<uint32_t>(wqkv->dims[1]);
    const uint32_t inner = static_cast<uint32_t>(wo->dims[0]);
    const uint32_t ffn = static_cast<uint32_t>(fgt->dims[1]);
    const uint32_t s = static_cast<uint32_t>(gn->dims[0]);
    const uint32_t hv = static_cast<uint32_t>(wa->dims[1]);
    const uint32_t hk = (conv_out - inner) / (2 * s);
    float eps = 1e-6f;
    if (const GgufKv* e = g.find_kv("qwen35.attention.layer_norm_rms_epsilon")) {
        if (e->kind == GgufKv::Kind::Float) eps = static_cast<float>(e->f);
    }
    std::printf("dims hidden=%u conv=%u inner=%u ffn=%u s=%u hv=%u hk=%u\n", hidden, conv_out,
                inner, ffn, s, hv, hk);

    const std::vector<float>* sh = hm.signs_for(hidden);
    const std::vector<float>* si = hm.signs_for(inner);
    const std::vector<float>* sf = hm.signs_for(ffn);
    if (!sh || !si || !sf) {
        std::printf("FAIL: hadamard signs missing\n");
        return 1;
    }

    // Веса и знаки на GPU.
    uint8_t *d_wqkv = dev_ptq1(g, *wqkv), *d_wg = dev_ptq1(g, *wg), *d_wo = dev_ptq1(g, *wo);
    uint8_t *d_fgt = dev_ptq1(g, *fgt), *d_fup = dev_ptq1(g, *fup), *d_fdn = dev_ptq1(g, *fdn);
    float* d_cw = dev_f32(g, *cw, 4u * conv_out);
    float* d_wa = dev_f32(g, *wa, static_cast<size_t>(hv) * hidden);
    float* d_wb = dev_f32(g, *wb, static_cast<size_t>(hv) * hidden);
    float* d_da = dev_f32(g, *da, hv);
    float* d_dt = dev_f32(g, *dt, hv);
    float* d_gn = dev_f32(g, *gn, s);
    float* d_an = dev_f32(g, *an, hidden);
    float* d_pn = dev_f32(g, *pn, hidden);
    float *d_sh = nullptr, *d_si = nullptr, *d_sf = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sh), hidden * 4) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_si), inner * 4) == cudaSuccess);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sf), ffn * 4) == cudaSuccess);
    CHECK(cudaMemcpy(d_sh, sh->data(), hidden * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_si, si->data(), inner * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_sf, sf->data(), ffn * 4, cudaMemcpyHostToDevice) == cudaSuccess);

    // Вход: embedding токена 1 с unfold.
    std::vector<float> x(hidden);
    const uint64_t emb_row =
        static_cast<uint64_t>(hidden) / kPtq1Group * kPtq1BlockBytes;
    ptq1_dequant(g.data(*emb) + emb_row, hidden / kPtq1Group, x.data());
    hadamard_unfold(x.data(), hidden, hm);
    float* d_x = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&d_x), hidden * 4) == cudaSuccess);
    CHECK(cudaMemcpy(d_x, x.data(), hidden * 4, cudaMemcpyHostToDevice) == cudaSuccess);

    // Буферы.
    const uint32_t max_cols = std::max({hidden, inner, ffn});
    float *d_attn = nullptr, *d_a = nullptr, *d_qkv = nullptr, *d_hist = nullptr, *d_sil = nullptr;
    float *d_alpha = nullptr, *d_betain = nullptr, *d_decay = nullptr, *d_beta = nullptr;
    float *d_y = nullptr, *d_z = nullptr, *d_fout = nullptr, *d_linear = nullptr, *d_res = nullptr;
    float *d_post = nullptr, *d_fg = nullptr, *d_fu = nullptr, *d_fsw = nullptr, *d_down = nullptr;
    float *d_lout = nullptr, *d_state = nullptr;
    uint32_t* d_pos = nullptr;
    int8_t* d_aq = nullptr;
    float* d_ad = nullptr;
    auto alloc = [](void** p, size_t bytes) {
        CHECK(cudaMalloc(p, bytes) == cudaSuccess);
    };
    alloc(reinterpret_cast<void**>(&d_attn), hidden * 4);
    alloc(reinterpret_cast<void**>(&d_a), hidden * 4);
    alloc(reinterpret_cast<void**>(&d_qkv), conv_out * 4);
    alloc(reinterpret_cast<void**>(&d_hist), 3ull * conv_out * 4);
    alloc(reinterpret_cast<void**>(&d_sil), conv_out * 4);
    alloc(reinterpret_cast<void**>(&d_alpha), hv * 4);
    alloc(reinterpret_cast<void**>(&d_betain), hv * 4);
    alloc(reinterpret_cast<void**>(&d_decay), hv * 4);
    alloc(reinterpret_cast<void**>(&d_beta), hv * 4);
    alloc(reinterpret_cast<void**>(&d_y), inner * 4);
    alloc(reinterpret_cast<void**>(&d_z), inner * 4);
    alloc(reinterpret_cast<void**>(&d_fout), inner * 4);
    alloc(reinterpret_cast<void**>(&d_linear), hidden * 4);
    alloc(reinterpret_cast<void**>(&d_res), hidden * 4);
    alloc(reinterpret_cast<void**>(&d_post), hidden * 4);
    alloc(reinterpret_cast<void**>(&d_fg), ffn * 4);
    alloc(reinterpret_cast<void**>(&d_fu), ffn * 4);
    alloc(reinterpret_cast<void**>(&d_fsw), ffn * 4);
    alloc(reinterpret_cast<void**>(&d_down), hidden * 4);
    alloc(reinterpret_cast<void**>(&d_lout), hidden * 4);
    alloc(reinterpret_cast<void**>(&d_state), static_cast<size_t>(hv) * s * s * 4);
    alloc(reinterpret_cast<void**>(&d_aq), max_cols);
    alloc(reinterpret_cast<void**>(&d_ad), (max_cols / 32) * 4);
    CHECK(cudaMemset(d_hist, 0, 3ull * conv_out * 4) == cudaSuccess);
    CHECK(cudaMemset(d_state, 0, static_cast<size_t>(hv) * s * s * 4) == cudaSuccess);
    const uint32_t pos0 = 0;
    alloc(reinterpret_cast<void**>(&d_pos), sizeof pos0);
    CHECK(cudaMemcpy(d_pos, &pos0, sizeof pos0, cudaMemcpyHostToDevice) == cudaSuccess);

    // Слой.
    CHECK(cudaMemcpy(d_attn, d_x, hidden * 4, cudaMemcpyDeviceToDevice) == cudaSuccess);
    CHECK(rms_norm_heads_cuda(d_attn, 1, hidden, d_an, eps));
    CHECK(cudaMemcpy(d_a, d_attn, hidden * 4, cudaMemcpyDeviceToDevice) == cudaSuccess);
    CHECK(hadamard_fold_cuda(d_a, hidden, d_sh, hm.block_size));
    CHECK(matvec_dev(d_wqkv, hidden, conv_out, d_a, d_qkv, d_aq, d_ad));
    CHECK(conv_silu_cuda(d_qkv, d_cw, d_hist, d_pos, d_sil, conv_out));
    CHECK(l2_norm_cuda(d_sil, 2 * hk, s));
    CHECK(matvec_f32_cuda(d_wa, hidden, hv, d_attn, d_alpha));
    CHECK(matvec_f32_cuda(d_wb, hidden, hv, d_attn, d_betain));
    CHECK(decay_beta_cuda(d_alpha, d_betain, d_dt, d_da, d_decay, d_beta, hv));
    CHECK(gdn_step_cuda(d_state, s, hk, hv, d_sil, d_sil + hk * s, d_sil + 2ull * hk * s, d_decay,
                        d_beta, d_y));
    CHECK(matvec_dev(d_wg, hidden, inner, d_a, d_z, d_aq, d_ad));
    CHECK(gdn_gate_cuda(d_y, d_z, d_gn, d_fout, hv, hk, s, eps));
    CHECK(hadamard_fold_cuda(d_fout, inner, d_si, hm.block_size));
    CHECK(matvec_dev(d_wo, inner, hidden, d_fout, d_linear, d_aq, d_ad));
    CHECK(add_cuda(d_x, d_linear, d_res, hidden));
    CHECK(cudaMemcpy(d_post, d_res, hidden * 4, cudaMemcpyDeviceToDevice) == cudaSuccess);
    CHECK(rms_norm_heads_cuda(d_post, 1, hidden, d_pn, eps));
    CHECK(hadamard_fold_cuda(d_post, hidden, d_sh, hm.block_size));
    CHECK(matvec_dev(d_fgt, hidden, ffn, d_post, d_fg, d_aq, d_ad));
    CHECK(matvec_dev(d_fup, hidden, ffn, d_post, d_fu, d_aq, d_ad));
    CHECK(swiglu_cuda(d_fg, d_fu, d_fsw, ffn));
    CHECK(hadamard_fold_cuda(d_fsw, ffn, d_sf, hm.block_size));
    CHECK(matvec_dev(d_fdn, ffn, hidden, d_fsw, d_down, d_aq, d_ad));
    CHECK(add_cuda(d_res, d_down, d_lout, hidden));

    // Сверка сумм и шести значений с host.
    std::vector<float> lout(hidden);
    CHECK(cudaMemcpy(lout.data(), d_lout, hidden * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    double g_sum = 0.0, g_abs = 0.0;
    for (uint32_t i = 0; i < hidden; ++i) {
        g_sum += lout[i];
        g_abs += std::fabs(lout[i]);
    }
    const double ds = std::fabs(g_sum - h_sum);
    const double dab = std::fabs(g_abs - h_abs);
    std::printf("l_out host sum %.6f abs %.6f | gpu sum %.6f abs %.6f | dsum %.4f dabs %.4f\n",
                h_sum, h_abs, g_sum, g_abs, ds, dab);
    CHECK(ds < 0.05);
    CHECK(dab < 0.5);
    const double gs[6] = {lout[0], lout[1], lout[2], lout[hidden - 3], lout[hidden - 2],
                          lout[hidden - 1]};
    for (int i = 0; i < 6; ++i) {
        std::printf("  s%d host %.4f gpu %.4f\n", i, h_s[i], gs[i]);
        CHECK(std::fabs(gs[i] - h_s[i]) < 0.01);
    }

    if (failures == 0) std::printf("OK: rt layer0 gpu\n");
    return failures == 0 ? 0 : 1;
}

// Forward слоя 0 Ternary-Bonsai (qwen35, Gated DeltaNet).
//
// Узлы повторяют граф Prism по порядку: embedding -> unfold -> RMSNorm -> attn_norm ->
// fold -> attn_qkv -> conv1d(k=4)+SiLU -> L2(q,k) -> alpha/beta -> GDN -> RMS+gamma+SiLU(z)
// -> перестановка голов -> fold -> ssm_out -> residual -> post_norm -> FFN -> l_out.
// Проекции PTQ1_0 считаются тем же путём, что и движок: активация квантуется в Q8_0
// блоками 32. Остальное — FP32.
#include <rt/layer.hpp>

#include <rt/gdn.hpp>
#include <rt/gguf.hpp>
#include <rt/hadamard.hpp>
#include <rt/ptq1.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace vela::rt {
namespace {

struct Acc {
    struct Entry {
        std::string name;
        double total = 0.0;
        double total_abs = 0.0;
        std::vector<double> per_token;
        std::vector<float> head;  // первые/последние значения первого токена
    };
    std::vector<Entry> entries;

    void add(const char* name, const float* v, size_t n, size_t token) {
        Entry* e = nullptr;
        for (auto& x : entries) {
            if (x.name == name) {
                e = &x;
                break;
            }
        }
        if (!e) {
            entries.push_back(Entry{name, 0.0, 0.0, {}, {}});
            e = &entries.back();
        }
        double s = 0.0, sa = 0.0;
        for (size_t i = 0; i < n; ++i) {
            s += static_cast<double>(v[i]);
            sa += std::fabs(static_cast<double>(v[i]));
        }
        e->total += s;
        e->total_abs += sa;
        if (e->per_token.size() <= token) e->per_token.resize(token + 1, 0.0);
        e->per_token[token] += s;
        if (token == 0 && n >= 6 && e->head.empty()) {
            e->head.assign({v[0], v[1], v[2], v[n - 3], v[n - 2], v[n - 1]});
        }
    }
};

// Те же имена, что в llama-eval-callback, для сравнения сумм.
void print_acc(const Acc& acc) {
    for (const auto& e : acc.entries) {
        std::printf("%s", e.name.c_str());
        if (!e.head.empty()) {
            for (float v : e.head) std::printf(" %.4f", v);
        }
        std::printf(" sum %.6f abs %.6f", e.total, e.total_abs);
        for (size_t i = 0; i < e.per_token.size(); ++i) {
            std::printf(" t%zu %.6f", i, e.per_token[i]);
        }
        std::printf("\n");
    }
}

// Движок считает PTQ1_0 x Q8_0: активация квантуется блоками 32, скейл f32.
void quantize_q8(const float* a, uint32_t cols, std::vector<int8_t>& q, std::vector<float>& d) {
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

void matvec_q8(const GgufFile& g, const GgufTensor& w, uint32_t cols, uint32_t rows,
               const float* a, float* out, std::vector<float>& row, std::vector<int8_t>& aq,
               std::vector<float>& ad) {
    quantize_q8(a, cols, aq, ad);
    row.resize(cols);
    const uint64_t w_row = static_cast<uint64_t>(cols) / kPtq1Group * kPtq1BlockBytes;
    const uint8_t* base = g.data(w);
    for (uint32_t r = 0; r < rows; ++r) {
        ptq1_dequant(base + static_cast<uint64_t>(r) * w_row, cols / kPtq1Group, row.data());
        float acc = 0.0f;
        for (uint32_t b = 0; b < cols / 32; ++b) {
            float part = 0.0f;
            for (uint32_t k = 0; k < 32; ++k) {
                part += row[b * 32 + k] * static_cast<float>(aq[b * 32 + k]);
            }
            acc += part * ad[b];
        }
        out[r] = acc;
    }
}

void matvec_f32(const GgufFile& g, const GgufTensor& w, uint32_t cols, uint32_t rows,
                const float* a, float* out) {
    const float* base = reinterpret_cast<const float*>(g.data(w));
    for (uint32_t r = 0; r < rows; ++r) {
        const float* row = base + static_cast<uint64_t>(r) * cols;
        float acc = 0.0f;
        for (uint32_t i = 0; i < cols; ++i) acc += row[i] * a[i];
        out[r] = acc;
    }
}

float rms_scale(const float* x, uint32_t n, float eps) {
    double msq = 0.0;
    for (uint32_t i = 0; i < n; ++i) msq += static_cast<double>(x[i]) * x[i];
    return 1.0f / std::sqrt(static_cast<float>(msq / n) + eps);
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

const GgufTensor* need(const GgufFile& g, const char* name, uint32_t type, uint32_t dims,
                       std::string& err) {
    const GgufTensor* t = g.find(name);
    if (!t) {
        err = std::string("no tensor ") + name;
        return nullptr;
    }
    if (t->type != type) {
        err = std::string("wrong type for ") + name;
        return nullptr;
    }
    if (t->dims.size() != dims) {
        err = std::string("wrong rank for ") + name;
        return nullptr;
    }
    return t;
}

}  // namespace

int layer0_forward(const char* path, const std::vector<int>& tokens) {
    GgufFile g;
    std::string err;
    if (!g.open(path, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    HadamardMeta hm;
    if (!parse_hadamard(g, hm, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }

    const GgufTensor* emb = need(g, "token_embd.weight", 143, 2, err);
    const GgufTensor* an = need(g, "blk.0.attn_norm.weight", 0, 1, err);
    const GgufTensor* wqkv = need(g, "blk.0.attn_qkv.weight", 143, 2, err);
    const GgufTensor* cw = need(g, "blk.0.ssm_conv1d.weight", 0, 2, err);
    const GgufTensor* wa = need(g, "blk.0.ssm_alpha.weight", 0, 2, err);
    const GgufTensor* wb = need(g, "blk.0.ssm_beta.weight", 0, 2, err);
    const GgufTensor* da = need(g, "blk.0.ssm_a", 0, 1, err);
    const GgufTensor* dt = need(g, "blk.0.ssm_dt.bias", 0, 1, err);
    const GgufTensor* gn = need(g, "blk.0.ssm_norm.weight", 0, 1, err);
    const GgufTensor* wg = need(g, "blk.0.attn_gate.weight", 143, 2, err);
    const GgufTensor* wo = need(g, "blk.0.ssm_out.weight", 143, 2, err);
    const GgufTensor* pn = need(g, "blk.0.post_attention_norm.weight", 0, 1, err);
    const GgufTensor* fg = need(g, "blk.0.ffn_gate.weight", 143, 2, err);
    const GgufTensor* fu = need(g, "blk.0.ffn_up.weight", 143, 2, err);
    const GgufTensor* fd = need(g, "blk.0.ffn_down.weight", 143, 2, err);
    if (!emb || !an || !wqkv || !cw || !wa || !wb || !da || !dt || !gn || !wg || !wo || !pn ||
        !fg || !fu || !fd) {
        std::fprintf(stderr, "velart: layer0: %s\n", err.c_str());
        return 1;
    }

    const uint32_t hidden = static_cast<uint32_t>(emb->dims[0]);
    const uint32_t conv_out = static_cast<uint32_t>(wqkv->dims[1]);
    const uint32_t inner = static_cast<uint32_t>(wo->dims[0]);
    const uint32_t ffn = static_cast<uint32_t>(fg->dims[1]);
    const uint32_t s = static_cast<uint32_t>(gn->dims[0]);
    const uint32_t hv = static_cast<uint32_t>(wa->dims[1]);
    if (conv_out < inner || (conv_out - inner) % (2 * s) != 0) {
        std::fprintf(stderr, "velart: layer0: cannot derive head split\n");
        return 1;
    }
    const uint32_t hk = (conv_out - inner) / (2 * s);
    if (hidden != static_cast<uint32_t>(an->dims[0]) || inner != hv * s ||
        static_cast<uint32_t>(cw->dims[1]) != conv_out || cw->dims[0] != 4 ||
        da->dims[0] != hv || dt->dims[0] != hv || static_cast<uint32_t>(wo->dims[1]) != hidden) {
        std::fprintf(stderr, "velart: layer0: inconsistent tensor shapes\n");
        return 1;
    }
    if (static_cast<uint32_t>(wqkv->dims[0]) != hidden || static_cast<uint32_t>(wg->dims[0]) != hidden ||
        static_cast<uint32_t>(wg->dims[1]) != inner) {
        std::fprintf(stderr, "velart: layer0: projection shapes\n");
        return 1;
    }
    float eps = 1e-6f;
    if (const GgufKv* e = g.find_kv("qwen35.attention.layer_norm_rms_epsilon")) {
        if (e->kind == GgufKv::Kind::Float) eps = static_cast<float>(e->f);
    }

    GdnDims gd;
    gd.s = s;
    gd.hk = hk;
    gd.hv = hv;

    const float* anw = reinterpret_cast<const float*>(g.data(*an));
    const float* cwf = reinterpret_cast<const float*>(g.data(*cw));
    const float* gnw = reinterpret_cast<const float*>(g.data(*gn));
    const float* pnw = reinterpret_cast<const float*>(g.data(*pn));
    const float* daw = reinterpret_cast<const float*>(g.data(*da));
    const float* dtw = reinterpret_cast<const float*>(g.data(*dt));

    std::vector<float> x(hidden), norm(hidden), attn(hidden), a(hidden);
    std::vector<float> qkv(conv_out), raw(conv_out), sil(conv_out);
    std::vector<float> alpha(hv), beta_in(hv), decay(hv), beta(hv);
    std::vector<float> y(inner), ypre(inner), gatebuf(inner), final_out(inner), norm_o(inner), z(inner);
    std::vector<float> linear(hidden), res(hidden), norm_r(hidden), attn_post(hidden), lout(hidden);
    std::vector<float> fold_buf;
    std::vector<float> gate(ffn), up(ffn), sw(ffn), down(hidden);
    std::vector<float> state(static_cast<size_t>(hv) * s * s, 0.0f);
    std::vector<float> hist(3 * static_cast<size_t>(conv_out), 0.0f);
    std::vector<float> kv_scratch(s), delta_scratch(s);
    std::vector<float> row;
    std::vector<int8_t> aq;
    std::vector<float> ad;

    const uint64_t emb_row = static_cast<uint64_t>(hidden) / kPtq1Group * kPtq1BlockBytes;

    Acc acc;
    for (size_t t = 0; t < tokens.size(); ++t) {
        const int token = tokens[t];
        if (token < 0 || static_cast<uint64_t>(token) >= emb->dims[1]) {
            std::fprintf(stderr, "velart: token %d out of range\n", token);
            return 1;
        }
        ptq1_dequant(g.data(*emb) + static_cast<uint64_t>(token) * emb_row, hidden / kPtq1Group,
                     x.data());
        hadamard_unfold(x.data(), hidden, hm);

        const float rstd = rms_scale(x.data(), hidden, eps);
        for (uint32_t i = 0; i < hidden; ++i) {
            norm[i] = x[i] * rstd;
            attn[i] = norm[i] * anw[i];
        }
        a = attn;
        hadamard_fold(a.data(), hidden, hm);

        matvec_q8(g, *wqkv, hidden, conv_out, a.data(), qkv.data(), row, aq, ad);
        acc.add("qkv-0q8", qkv.data(), conv_out, t);

        // SSM_CONV: depthwise k=4, tap 3 — текущий токен, taps 0..2 — история.
        for (uint32_t c = 0; c < conv_out; ++c) {
            float v = cwf[4u * c] * hist[c] + cwf[4u * c + 1] * hist[conv_out + c] +
                      cwf[4u * c + 2] * hist[2 * conv_out + c] + cwf[4u * c + 3] * qkv[c];
            raw[c] = v;
            sil[c] = silu(v);
        }
        acc.add("conv_raw-0", raw.data(), conv_out, t);
        acc.add("conv_silu-0", sil.data(), conv_out, t);
        std::memcpy(hist.data(), hist.data() + conv_out, 2 * static_cast<size_t>(conv_out) * sizeof(float));
        std::memcpy(hist.data() + 2 * static_cast<size_t>(conv_out), qkv.data(),
                    static_cast<size_t>(conv_out) * sizeof(float));

        // L2 по каждой голове q и k (2*hk групп по s).
        for (uint32_t r = 0; r < 2 * hk; ++r) {
            float* p = sil.data() + static_cast<size_t>(r) * s;
            double ss = 0.0;
            for (uint32_t i = 0; i < s; ++i) ss += static_cast<double>(p[i]) * p[i];
            const float k = 1.0f / std::sqrt(static_cast<float>(ss) + 1e-6f);
            for (uint32_t i = 0; i < s; ++i) p[i] *= k;
        }

        matvec_f32(g, *wa, hidden, hv, attn.data(), alpha.data());
        matvec_f32(g, *wb, hidden, hv, attn.data(), beta_in.data());
        for (uint32_t h = 0; h < hv; ++h) {
            decay[h] = std::exp(softplus(alpha[h] + dtw[h]) * daw[h]);
            beta[h] = sigmoid(beta_in[h]);
        }

        const float* qp = sil.data();
        const float* kp = sil.data() + static_cast<size_t>(hk) * s;
        const float* vp = sil.data() + 2 * static_cast<size_t>(hk) * s;
        gdn_step(state.data(), gd, qp, kp, vp, decay.data(), beta.data(), y.data(),
                 kv_scratch.data(), delta_scratch.data());

        matvec_q8(g, *wg, hidden, inner, a.data(), z.data(), row, aq, ad);

        // RMS+gamma+sigmoid(z) в порядке голов движка (h = khead + hk*vperk), затем
        // единственная перестановка h -> 3*khead+vperk для folded-веса ssm_out.
        for (uint32_t h = 0; h < hv; ++h) {
            const uint32_t oh = 3 * (h % hk) + h / hk;
            const float* yh = y.data() + static_cast<size_t>(h) * s;
            const float r = rms_scale(yh, s, eps);
            float* no = norm_o.data() + static_cast<size_t>(h) * s;
            float* gb = gatebuf.data() + static_cast<size_t>(h) * s;
            float* yp = ypre.data() + static_cast<size_t>(h) * s;
            float* fo = final_out.data() + static_cast<size_t>(oh) * s;
            for (uint32_t j = 0; j < s; ++j) {
                const float nrm = yh[j] * r;
                const float zc = z[static_cast<size_t>(h) * s + j];
                no[j] = nrm;
                gb[j] = nrm * gnw[j];
                yp[j] = gb[j] * (zc * sigmoid(zc));
                fo[j] = yp[j];
            }
        }
        hadamard_fold(final_out.data(), inner, hm);
        matvec_q8(g, *wo, inner, hidden, final_out.data(), linear.data(), row, aq, ad);
        for (uint32_t i = 0; i < hidden; ++i) res[i] = x[i] + linear[i];

        const float r2 = rms_scale(res.data(), hidden, eps);
        for (uint32_t i = 0; i < hidden; ++i) {
            norm_r[i] = res[i] * r2;
            attn_post[i] = norm_r[i] * pnw[i];
        }
        fold_buf = attn_post;
        hadamard_fold(fold_buf.data(), hidden, hm);
        matvec_q8(g, *fg, hidden, ffn, fold_buf.data(), gate.data(), row, aq, ad);
        matvec_q8(g, *fu, hidden, ffn, fold_buf.data(), up.data(), row, aq, ad);
        for (uint32_t i = 0; i < ffn; ++i) sw[i] = gate[i] * sigmoid(gate[i]) * up[i];
        fold_buf.assign(sw.begin(), sw.end());
        hadamard_fold(fold_buf.data(), ffn, hm);
        matvec_q8(g, *fd, ffn, hidden, fold_buf.data(), down.data(), row, aq, ad);

        for (uint32_t i = 0; i < hidden; ++i) lout[i] = res[i] + down[i];

        acc.add("qk_l2-0", sil.data(), 2 * static_cast<size_t>(hk) * s, t);
        acc.add("alpha-0", alpha.data(), hv, t);
        acc.add("beta-0", beta_in.data(), hv, t);
        acc.add("z-0", z.data(), inner, t);
        acc.add("attn_output-0", y.data(), inner, t);
        acc.add("norm_o-0", norm_o.data(), inner, t);
        acc.add("gate-0", gatebuf.data(), inner, t);
        acc.add("y-0", ypre.data(), inner, t);
        acc.add("final_output-0", ypre.data(), inner, t);
        acc.add("linear_attn_out-0", linear.data(), hidden, t);
        acc.add("attn_residual-0", res.data(), hidden, t);
        acc.add("norm_r-0", norm_r.data(), hidden, t);
        acc.add("attn_post_norm-0", attn_post.data(), hidden, t);
        acc.add("ffn_gate-0", gate.data(), ffn, t);
        acc.add("ffn_up-0", up.data(), ffn, t);
        acc.add("ffn_swiglu-0", sw.data(), ffn, t);
        acc.add("l_out-0", lout.data(), hidden, t);
    }

    std::printf("tokens %zu hidden %u conv %u inner %u ssm_s %u hk %u hv %u eps %.1e\n",
                tokens.size(), hidden, conv_out, inner, s, hk, hv, eps);
    print_acc(acc);
    g.close();
    return 0;
}

}  // namespace vela::rt

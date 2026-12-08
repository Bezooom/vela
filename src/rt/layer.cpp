// Forward слоёв Ternary-Bonsai (qwen35: 48 Gated DeltaNet + 16 full attention).
//
// Узлы повторяют граф Prism по порядку и печатаются с суффиксом -<слой>:
//   SSM: embedding -> attn_norm -> attn_qkv -> conv1d(k=4)+SiLU -> L2(q,k) -> alpha/beta -> GDN
//        -> RMS+gamma+SiLU(z) -> перестановка голов -> ssm_out -> residual -> post_norm -> FFN
//   ATT: attn_norm -> fused QG (q и гейт чередуются по головам) -> RMSNorm q/k -> RoPE ->
//        GQA 24/4 по f16 KV-кэшу -> *sigmoid(гейт) -> attn_output -> residual -> post_norm -> FFN
// Проекции PTQ1_0 считаются тем же путём, что и движок: активация квантуется в Q8_0
// блоками 32. Остальное — FP32.
#include <rt/layer.hpp>

#include <rt/budget.hpp>
#include <rt/gdn.hpp>
#include <rt/gguf.hpp>
#include <rt/hadamard.hpp>
#include <rt/gguf_dequant.hpp>
#include <rt/ptq1.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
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
        std::vector<std::vector<float>> samples;  // по 6 значений на токен, как в дампе движка
    };
    std::vector<Entry> entries;

    void add(const std::string& name, const float* v, size_t n, size_t token) {
        Entry* e = nullptr;
        for (auto& x : entries) {
            if (x.name == name) {
                e = &x;
                break;
            }
        }
        if (!e) {
            entries.push_back(Entry{name, 0.0, 0.0, {}, {}, {}});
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
        if (n >= 6 && e->samples.size() <= token) {
            e->samples.resize(token + 1);
            e->samples[token] = {v[0], v[1], v[2], v[n - 3], v[n - 2], v[n - 1]};
        }
    }
};

std::string node_name(const char* base, int layer) {
    return std::string(base) + "-" + std::to_string(layer);
}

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
        for (size_t i = 0; i < e.samples.size(); ++i) {
            std::printf(" s%zu", i);
            for (float v : e.samples[i]) std::printf(" %.4f", v);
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
float round_f16(float x) { return f16_to_f32(f32_to_f16(x)); }

// ggml ROPE_TYPE_IMROPE с равными позициями: NEOX-пары (i, i+n_dims/2) на первых n_dims
// измерениях головы, theta растёт умножением на base^(-2/n_dims), как в ggml.
void apply_rope(float* x, uint32_t n_rot, uint32_t pos, float base) {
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

const GgufTensor* need_any(const GgufFile& g, const std::string& name,
                           const std::vector<uint32_t>& types, uint32_t dims,
                           std::string& err) {
    const GgufTensor* t = g.find(name);
    if (!t) {
        err = "no tensor " + name;
        return nullptr;
    }
    bool ok = false;
    for (uint32_t ty : types) ok = ok || t->type == ty;
    if (!ok) {
        err = "wrong type for " + name;
        return nullptr;
    }
    if (t->dims.size() != dims) {
        err = "wrong rank for " + name;
        return nullptr;
    }
    return t;
}

const GgufTensor* need(const GgufFile& g, const std::string& name, uint32_t type, uint32_t dims,
                       std::string& err) {
    const GgufTensor* t = g.find(name);
    if (!t) {
        err = "no tensor " + name;
        return nullptr;
    }
    if (t->type != type) {
        err = "wrong type for " + name;
        return nullptr;
    }
    if (t->dims.size() != dims) {
        err = "wrong rank for " + name;
        return nullptr;
    }
    return t;
}

std::string tensor_name(int layer, const char* suffix) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "blk.%d.%s", layer, suffix);
    return buf;
}

// FFN одинаков в обоих типах слоёв: post_attention_norm -> SwiGLU -> down -> residual.
struct FfnBuf {
    std::vector<float> norm_r, attn_post, fold, gate, up, sw, down;
};

// Проекционная matvec: PTQ1_0 идёт k8-квантованной активацией (путь движка),
// K-кванты (Q4_K/Q6_K) — host-матвектором по непрерывным ne0-рядам.
void proj_matvec(const GgufFile& g, const GgufTensor& w, uint32_t in, uint32_t out,
                 const float* a, float* y, std::vector<float>& row, std::vector<int8_t>& aq,
                 std::vector<float>& ad) {
    if (w.type == 143) {
        matvec_q8(g, w, in, out, a, y, row, aq, ad);
        return;
    }
    for (uint32_t o = 0; o < out; ++o) matvec_row(w.type, g.data(w), in, o, a, y + o);
}

void ffn_block(const GgufFile& g, const HadamardMeta& hm, int il, float eps, uint32_t hidden,
               uint32_t ffn, const float* res, float* lout, FfnBuf& b, std::vector<float>& row,
               std::vector<int8_t>& aq, std::vector<float>& ad, Acc* acc, size_t token) {
    const float r2 = rms_scale(res, hidden, eps);
    const GgufTensor* pn = g.find(tensor_name(il, "post_attention_norm.weight"));
    if (!pn) pn = g.find(tensor_name(il, "ffn_norm.weight"));  // Qwen3: ffn_norm
    if (!pn) {
        std::fprintf(stderr, "velart: layer %d: post-attention norm missing\n", il);
        return;
    }
    const float* pnw = reinterpret_cast<const float*>(g.data(*pn));
    for (uint32_t i = 0; i < hidden; ++i) {
        b.norm_r[i] = res[i] * r2;
        b.attn_post[i] = b.norm_r[i] * pnw[i];
    }
    b.fold = b.attn_post;
    hadamard_fold(b.fold.data(), hidden, hm);
    proj_matvec(g, *g.find(tensor_name(il, "ffn_gate.weight")), hidden, ffn, b.fold.data(),
                b.gate.data(), row, aq, ad);
    proj_matvec(g, *g.find(tensor_name(il, "ffn_up.weight")), hidden, ffn, b.fold.data(),
                b.up.data(), row, aq, ad);
    for (uint32_t i = 0; i < ffn; ++i) b.sw[i] = b.gate[i] * sigmoid(b.gate[i]) * b.up[i];
    b.fold.assign(b.sw.begin(), b.sw.end());
    hadamard_fold(b.fold.data(), ffn, hm);
    proj_matvec(g, *g.find(tensor_name(il, "ffn_down.weight")), ffn, hidden, b.fold.data(),
                b.down.data(), row, aq, ad);
    for (uint32_t i = 0; i < hidden; ++i) lout[i] = res[i] + b.down[i];

    if (acc) {
        acc->add(node_name("attn_residual", il), res, hidden, token);
        acc->add(node_name("norm_r", il), b.norm_r.data(), hidden, token);
        acc->add(node_name("attn_post_norm", il), b.attn_post.data(), hidden, token);
        acc->add(node_name("ffn_gate", il), b.gate.data(), ffn, token);
        acc->add(node_name("ffn_up", il), b.up.data(), ffn, token);
        acc->add(node_name("ffn_swiglu", il), b.sw.data(), ffn, token);
        acc->add(node_name("l_out", il), lout, hidden, token);
    }
}

struct ModelDims {
    uint32_t hidden = 0;
    uint32_t vocab = 0;
    uint32_t n_layer = 0;  // 0 — скан blk.N.* как фолбэк
    float eps = 1e-6f;
};

bool open_model(const char* path, GgufFile& g, HadamardMeta& hm, ModelDims& d, std::string& err) {
    if (!g.open(path, err)) return false;
    if (!parse_hadamard(g, hm, err)) return false;
    const GgufTensor* emb = need_any(g, "token_embd.weight", {143, 0, 1, 12, 14}, 2, err);
    if (!emb) return false;
    // token_embd у обоих форматов: [hidden, vocab]
    d.hidden = static_cast<uint32_t>(emb->dims[0]);
    d.vocab = static_cast<uint32_t>(emb->dims[1]);
    if (const GgufKv* e = g.find_kv("qwen35.block_count")) d.n_layer = static_cast<uint32_t>(e->u);
    if (const GgufKv* e = g.find_kv("qwen3.block_count")) d.n_layer = static_cast<uint32_t>(e->u);
    if (!d.n_layer) {
        for (uint32_t l = 0;; ++l) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "blk.%d.", l);
            if (!g.find(std::string(buf) + "attn_q.weight")) break;
            d.n_layer = l + 1;
        }
    }
    if (!d.n_layer) {
        err = "no layer count (no block_count kv, no blk.N tensors)";
        return false;
    }
    if (const GgufKv* e = g.find_kv("qwen35.attention.layer_norm_rms_epsilon")) {
        if (e->kind == GgufKv::Kind::Float) d.eps = static_cast<float>(e->f);
    }
    return true;
}

}  // namespace

// M4b: постоянная сессия агента. Состояние SSM и KV живут в страницах арены
// между шагами; префикс не пересчитывается, decode идёт по одному токену.
struct Session {
    std::unique_ptr<BudgetedArena> ssm;
    std::vector<int> ssm_slots;
    uint32_t ssm_state_bytes = 0;
    uint32_t ssm_conv = 0;
    std::vector<std::unique_ptr<BudgetedArena>> kv;
    std::vector<std::vector<int>> kv_slots;
    std::vector<uint32_t> kv_next_page;
    uint32_t kv_cap = 0;
    uint32_t kv_plane = 0;
    uint32_t kv_n_kv = 0;
    uint32_t kv_head = 0;
    uint32_t kv_pages_per_layer = 0;
    uint32_t pages = 0;
    uint32_t budget_pages = 0;
    size_t pos = 0;
    size_t max_ctx = 0;
};

static bool session_ssm_page(Session& s, uint32_t il, uint32_t n_layer, uint32_t need_state,
                             uint32_t conv_out, float** state, float** hist) {
    if (!s.ssm) {
        s.ssm_slots.assign(n_layer, -1);
        s.ssm = std::make_unique<BudgetedArena>(n_layer, need_state, conv_out, kArenaConvWindow,
                                                kArenaReplayTokens, kArenaJournalTokenBytes,
                                                kAgentPageBudget);
        if (!s.ssm->valid()) return false;
        s.ssm_state_bytes = need_state;
        s.ssm_conv = conv_out;
        s.budget_pages = kAgentPageBudget;
    } else if (need_state != s.ssm_state_bytes || conv_out != s.ssm_conv) {
        return false;
    }
    if (il >= s.ssm_slots.size()) return false;
    if (s.ssm_slots[il] < 0) {
        const int slot = s.ssm->alloc(1, il, 1);
        if (slot < 0) return false;
        std::memset(s.ssm->arena().state(slot), 0, need_state);
        std::memset(s.ssm->arena().conv_row(slot, 0), 0,
                    static_cast<size_t>(conv_out) * kArenaConvWindow * sizeof(float));
        s.ssm_slots[il] = slot;
        ++s.pages;
    }
    *state = reinterpret_cast<float*>(s.ssm->arena().state(s.ssm_slots[il]));
    *hist = reinterpret_cast<float*>(s.ssm->arena().conv_row(s.ssm_slots[il], 0));
    return true;
}

static bool session_kv_touch(Session& s, uint32_t il, uint32_t n_layer, uint32_t n_kv,
                             uint32_t head, size_t pos) {
    if (s.kv.empty()) {
        const uint64_t per_token = 2ull * n_kv * head * sizeof(float);
        if (per_token == 0) return false;
        const uint64_t room = kArenaPageBytes - kArenaHeaderBytes - 4096;
        s.kv_cap = static_cast<uint32_t>(room / per_token);
        if (s.kv_cap == 0) return false;
        s.kv_plane = s.kv_cap * n_kv * head;
        s.kv_n_kv = n_kv;
        s.kv_head = head;
        s.kv_pages_per_layer = static_cast<uint32_t>((s.max_ctx + s.kv_cap - 1) / s.kv_cap);
        if (s.kv_pages_per_layer == 0) return false;
        const uint64_t total = uint64_t(kAgentPageBudget) + 16ull * s.kv_pages_per_layer;
        if (total > 4096) return false;  // 16 ГиБ — потолок сессии
        s.budget_pages = static_cast<uint32_t>(total);
        s.kv.resize(n_layer);
        s.kv_slots.resize(n_layer);
        s.kv_next_page.assign(n_layer, 0);
    }
    if (n_kv != s.kv_n_kv || head != s.kv_head) return false;
    if (il >= s.kv.size()) return false;
    const uint32_t page = static_cast<uint32_t>(pos / s.kv_cap);
    if (page >= s.kv_pages_per_layer) return false;
    if (!s.kv[il]) {
        const uint32_t state_bytes =
            static_cast<uint32_t>(static_cast<uint64_t>(s.kv_plane) * 2 * sizeof(float));
        s.kv[il] = std::make_unique<BudgetedArena>(s.kv_pages_per_layer, state_bytes, 1, 1, 1, 4,
                                                   s.kv_pages_per_layer);
        if (!s.kv[il]->valid()) return false;
        s.kv_slots[il].clear();
    }
    while (s.kv_next_page[il] <= page) {
        const int slot = s.kv[il]->alloc(1, s.kv_next_page[il], 1);
        if (slot < 0) return false;
        std::memset(s.kv[il]->arena().state(slot), 0,
                    static_cast<uint64_t>(s.kv_plane) * 2 * sizeof(float));
        s.kv_slots[il].push_back(slot);
        ++s.kv_next_page[il];
        ++s.pages;
    }
    return true;
}

static float* session_kv_ptr(Session& s, uint32_t il, uint32_t h, size_t pos, bool want_v) {
    const uint32_t page = static_cast<uint32_t>(pos / s.kv_cap);
    const uint32_t off = static_cast<uint32_t>(pos % s.kv_cap);
    float* base = reinterpret_cast<float*>(s.kv[il]->arena().state(s.kv_slots[il][page]));
    if (want_v) base += s.kv_plane;
    return base + (static_cast<size_t>(h) * s.kv_cap + off) * s.kv_head;
}

// Общий проход: embedding и слои 0..last_layer. Узлы копятся в acc, если он не nullptr.
static int stack_forward(GgufFile& g, const HadamardMeta& hm, const ModelDims& d,
                         const std::vector<int>& tokens, int last_layer, std::vector<float>& xs,
                         Acc* acc, bool use_arena, bool verbose, Session* session) {
    std::string err;
    const GgufTensor* emb = g.find("token_embd.weight");
    const uint32_t hidden = d.hidden;
    const uint32_t vocab = d.vocab;
    const float eps = d.eps;
    if (last_layer < 0 || last_layer >= static_cast<int>(d.n_layer))
        last_layer = static_cast<int>(d.n_layer) - 1;
    const auto add = [&](const std::string& name, const float* v, size_t n, size_t t) {
        if (acc) acc->add(name, v, n, t);
    };

    // Вход каждого токена: embedding -> unfold. Живёт между слоями, T*hidden float.
    xs.assign(tokens.size() * hidden, 0.0f);
    const uint64_t emb_row = static_cast<uint64_t>(hidden) / kPtq1Group * kPtq1BlockBytes;
    for (size_t t = 0; t < tokens.size(); ++t) {
        const int token = tokens[t];
        if (token < 0 || static_cast<uint64_t>(token) >= vocab) {
            std::fprintf(stderr, "velart: token %d out of range\n", token);
            return 1;
        }
        float* x = xs.data() + t * hidden;
        if (emb->type == 143) {
            ptq1_dequant(g.data(*emb) + static_cast<uint64_t>(token) * emb_row,
                         hidden / kPtq1Group, x);
        } else {
            // ne0 (hidden) контигуален: токен-вектор = непрерывный прогон
            for (uint32_t off = 0; off < hidden; off += 256) {
                dequant_row_segment(emb->type, g.data(*emb), hidden, token, off, x + off);
            }
        }
        hadamard_unfold(x, hidden, hm);
    }

    std::vector<float> row;
    std::vector<int8_t> aq;
    std::vector<float> ad;

    // M1: состояние GDN и история свёртки живут в странице арены, а не в куче.
    // Арена создаётся на первом SSM-слое, когда известны размеры; дальше страницы
    // остаются за агентом до конца прохода, как в продуктовом цикле.
    std::unique_ptr<BudgetedArena> arena;
    uint32_t arena_state_bytes = 0;
    uint32_t arena_conv_channels = 0;

    // M1b: KV полного внимания в отдельных страницах (K-плоскость, затем V).
    std::unique_ptr<BudgetedArena> kv_arena;
    uint32_t kv_n_kv = 0;
    uint32_t kv_head_dim = 0;
    uint32_t kv_cap = 0;   // токенов на страницу
    uint32_t kv_plane = 0; // float на K-плоскость страницы
    uint32_t kv_pages_total = 0;
    uint32_t kv_pages_max = 0;

    for (int il = 0; il <= last_layer; ++il) {
        const bool is_attn = g.find(tensor_name(il, "attn_q.weight")) != nullptr;
        if (!is_attn) {
            const GgufTensor* an = need(g, tensor_name(il, "attn_norm.weight"), 0, 1, err);
            const GgufTensor* wqkv = need(g, tensor_name(il, "attn_qkv.weight"), 143, 2, err);
            const GgufTensor* cw = need(g, tensor_name(il, "ssm_conv1d.weight"), 0, 2, err);
            const GgufTensor* wa = need(g, tensor_name(il, "ssm_alpha.weight"), 0, 2, err);
            const GgufTensor* wb = need(g, tensor_name(il, "ssm_beta.weight"), 0, 2, err);
            const GgufTensor* da = need(g, tensor_name(il, "ssm_a"), 0, 1, err);
            const GgufTensor* dt = need(g, tensor_name(il, "ssm_dt.bias"), 0, 1, err);
            const GgufTensor* gn = need(g, tensor_name(il, "ssm_norm.weight"), 0, 1, err);
            const GgufTensor* wg = need(g, tensor_name(il, "attn_gate.weight"), 143, 2, err);
            const GgufTensor* wo = need(g, tensor_name(il, "ssm_out.weight"), 143, 2, err);
            if (!an || !wqkv || !cw || !wa || !wb || !da || !dt || !gn || !wg || !wo) {
                std::fprintf(stderr, "velart: layer %d: %s\n", il, err.c_str());
                return 1;
            }
            const uint32_t conv_out = static_cast<uint32_t>(wqkv->dims[1]);
            const uint32_t inner = static_cast<uint32_t>(wo->dims[0]);
            const uint32_t ffn = static_cast<uint32_t>(g.find(tensor_name(il, "ffn_gate.weight"))->dims[1]);
            const uint32_t s = static_cast<uint32_t>(gn->dims[0]);
            const uint32_t hv = static_cast<uint32_t>(wa->dims[1]);
            if (conv_out < inner || (conv_out - inner) % (2 * s) != 0) {
                std::fprintf(stderr, "velart: layer %d: cannot derive head split\n", il);
                return 1;
            }
            const uint32_t hk = (conv_out - inner) / (2 * s);
            if (hidden != static_cast<uint32_t>(an->dims[0]) || inner != hv * s ||
                static_cast<uint32_t>(cw->dims[1]) != conv_out || cw->dims[0] != 4 ||
                da->dims[0] != hv || dt->dims[0] != hv ||
                static_cast<uint32_t>(wo->dims[1]) != hidden ||
                static_cast<uint32_t>(wqkv->dims[0]) != hidden ||
                static_cast<uint32_t>(wg->dims[0]) != hidden ||
                static_cast<uint32_t>(wg->dims[1]) != inner) {
                std::fprintf(stderr, "velart: layer %d: inconsistent tensor shapes\n", il);
                return 1;
            }
            if (verbose)
                std::printf("layer %d ssm conv %u inner %u ssm_s %u hk %u hv %u\n", il, conv_out,
                            inner, s, hk, hv);

            GdnDims gd;
            gd.s = s;
            gd.hk = hk;
            gd.hv = hv;

            const float* anw = reinterpret_cast<const float*>(g.data(*an));
            const float* cwf = reinterpret_cast<const float*>(g.data(*cw));
            const float* gnw = reinterpret_cast<const float*>(g.data(*gn));
            const float* daw = reinterpret_cast<const float*>(g.data(*da));
            const float* dtw = reinterpret_cast<const float*>(g.data(*dt));

            std::vector<float> norm(hidden), attn(hidden), a(hidden);
            std::vector<float> qkv(conv_out), raw(conv_out), sil(conv_out);
            std::vector<float> alpha(hv), beta_in(hv), decay(hv), beta(hv);
            std::vector<float> y(inner), ypre(inner), gatebuf(inner), final_out(inner), norm_o(inner);
            std::vector<float> z(inner), linear(hidden), res(hidden), lout(hidden);
            std::vector<float> gate(ffn), up(ffn), sw(ffn), down(hidden);
            std::vector<float> state_heap, hist_heap;
            float* state = nullptr;
            float* hist = nullptr;
            int arena_slot = -1;
            if (session) {
                if (!session_ssm_page(*session, static_cast<uint32_t>(il), d.n_layer,
                                      static_cast<uint32_t>(static_cast<size_t>(hv) * s * s *
                                                            sizeof(float)),
                                      conv_out, &state, &hist)) {
                    std::fprintf(stderr, "velart: layer %d: ssm session page failed\n", il);
                    return 1;
                }
            } else if (use_arena) {
                const uint32_t need_state = static_cast<uint32_t>(
                    static_cast<size_t>(hv) * s * s * sizeof(float));
                if (!arena) {
                    arena = std::make_unique<BudgetedArena>(d.n_layer, need_state, conv_out,
                                                            kArenaConvWindow, kArenaReplayTokens,
                                                            kArenaJournalTokenBytes);
                    if (!arena->valid()) {
                        std::fprintf(stderr, "velart: arena page does not fit layer %d dims\n", il);
                        return 1;
                    }
                    arena_state_bytes = need_state;
                    arena_conv_channels = conv_out;
                } else if (need_state != arena_state_bytes || conv_out != arena_conv_channels) {
                    std::fprintf(stderr, "velart: layer %d: arena dims differ from layer 0\n", il);
                    return 1;
                }
                arena_slot = arena->alloc(1, static_cast<uint32_t>(il), 1);
                if (arena_slot < 0) {
                    std::fprintf(stderr, "velart: layer %d: arena alloc failed\n", il);
                    return 1;
                }
                state = reinterpret_cast<float*>(arena->arena().state(arena_slot));
                hist = reinterpret_cast<float*>(arena->arena().conv_row(arena_slot, 0));
                std::memset(state, 0, need_state);
                std::memset(hist, 0, 3 * static_cast<size_t>(conv_out) * sizeof(float));
            } else {
                state_heap.assign(static_cast<size_t>(hv) * s * s, 0.0f);
                hist_heap.assign(3 * static_cast<size_t>(conv_out), 0.0f);
                state = state_heap.data();
                hist = hist_heap.data();
            }
            std::vector<float> kv_scratch(s), delta_scratch(s);
            FfnBuf fb;
            fb.norm_r.resize(hidden);
            fb.attn_post.resize(hidden);
            fb.fold.resize(std::max(hidden, ffn));
            fb.gate.resize(ffn);
            fb.up.resize(ffn);
            fb.sw.resize(ffn);
            fb.down.resize(hidden);

            for (size_t t = 0; t < tokens.size(); ++t) {
                float* x = xs.data() + t * hidden;
                const float rstd = rms_scale(x, hidden, eps);
                for (uint32_t i = 0; i < hidden; ++i) {
                    norm[i] = x[i] * rstd;
                    attn[i] = norm[i] * anw[i];
                }
                add(node_name("norm", il), norm.data(), hidden, t);
                add(node_name("attn_norm", il), attn.data(), hidden, t);
                a = attn;
                hadamard_fold(a.data(), hidden, hm);

                matvec_q8(g, *wqkv, hidden, conv_out, a.data(), qkv.data(), row, aq, ad);
                add(node_name("qkv_q8", il), qkv.data(), conv_out, t);

                // SSM_CONV: depthwise k=4, tap 3 — текущий токен, taps 0..2 — история.
                for (uint32_t c = 0; c < conv_out; ++c) {
                    const float v = cwf[4u * c] * hist[c] + cwf[4u * c + 1] * hist[conv_out + c] +
                                    cwf[4u * c + 2] * hist[2 * conv_out + c] + cwf[4u * c + 3] * qkv[c];
                    raw[c] = v;
                    sil[c] = silu(v);
                }
                add(node_name("conv_raw", il), raw.data(), conv_out, t);
                add(node_name("conv_silu", il), sil.data(), conv_out, t);
                std::memcpy(hist, hist + conv_out,
                            2 * static_cast<size_t>(conv_out) * sizeof(float));
                std::memcpy(hist + 2 * static_cast<size_t>(conv_out), qkv.data(),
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
                gdn_step(state, gd, qp, kp, vp, decay.data(), beta.data(), y.data(),
                         kv_scratch.data(), delta_scratch.data());
                if (arena_slot >= 0) arena->touch(arena_slot, static_cast<uint32_t>(t));

                matvec_q8(g, *wg, hidden, inner, a.data(), z.data(), row, aq, ad);

                // RMS+gamma+SiLU(z) в порядке голов движка (h = khead + hk*vperk), затем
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

                add(node_name("qk_l2", il), sil.data(), 2 * static_cast<size_t>(hk) * s, t);
                add(node_name("alpha", il), alpha.data(), hv, t);
                add(node_name("beta", il), beta_in.data(), hv, t);
                add(node_name("z", il), z.data(), inner, t);
                add(node_name("attn_output", il), y.data(), inner, t);
                add(node_name("norm_o", il), norm_o.data(), inner, t);
                add(node_name("gate", il), gatebuf.data(), inner, t);
                add(node_name("y", il), ypre.data(), inner, t);
                add(node_name("final_output", il), ypre.data(), inner, t);
                add(node_name("linear_attn_out", il), linear.data(), hidden, t);

                ffn_block(g, hm, il, eps, hidden, ffn, res.data(), lout.data(), fb, row, aq, ad, acc, t);
                std::memcpy(x, lout.data(), hidden * sizeof(float));
            }
            continue;
        }

        // Full attention: fused QG 5120->12288 (256 q + 256 gate на голову), K/V 5120->1024.
        const GgufTensor* an = need(g, tensor_name(il, "attn_norm.weight"), 0, 1, err);
        const GgufTensor* wq = need_any(g, tensor_name(il, "attn_q.weight"), {143, 12, 14}, 2, err);
        const GgufTensor* wk = need_any(g, tensor_name(il, "attn_k.weight"), {143, 12, 14}, 2, err);
        const GgufTensor* wv = need_any(g, tensor_name(il, "attn_v.weight"), {143, 12, 14}, 2, err);
        const GgufTensor* qn = need(g, tensor_name(il, "attn_q_norm.weight"), 0, 1, err);
        const GgufTensor* kn = need(g, tensor_name(il, "attn_k_norm.weight"), 0, 1, err);
        const GgufTensor* wo = need_any(g, tensor_name(il, "attn_output.weight"), {143, 12, 14}, 2, err);
        const GgufTensor* fg = need_any(g, tensor_name(il, "ffn_gate.weight"), {143, 12, 14}, 2, err);
        if (!an || !wq || !wk || !wv || !qn || !kn || !wo || !fg) {
            std::fprintf(stderr, "velart: layer %d: %s\n", il, err.c_str());
            return 1;
        }
        const uint32_t head = static_cast<uint32_t>(qn->dims[0]);
        const uint32_t q_out = static_cast<uint32_t>(wq->dims[1]);
        const uint32_t kv_out = static_cast<uint32_t>(wk->dims[1]);
        const uint32_t ffn = static_cast<uint32_t>(fg->dims[1]);
        // Qwen3 (plain): полный head, гейта нет; Qwen3.5: fused [q][gate] на голову.
        const bool fused_qg = g.find_kv("qwen3.attention.head_count") == nullptr;
        const uint32_t n_kv = kv_out / head;
        uint32_t n_head = 0;
        if (fused_qg) {
            if (q_out % (2 * head) != 0 || kv_out % head != 0) {
                std::fprintf(stderr, "velart: layer %d: bad head split\n", il);
                return 1;
            }
            n_head = q_out / (2 * head);
        } else {
            n_head = static_cast<uint32_t>(g.find_kv("qwen3.attention.head_count")->u);
            if (q_out != n_head * head || kv_out % head != 0) {
                std::fprintf(stderr, "velart: layer %d: bad head split\n", il);
                return 1;
            }
        }
        if (n_head % n_kv != 0) {
            std::fprintf(stderr, "velart: layer %d: n_head %u not divisible by n_kv %u\n", il, n_head,
                         n_kv);
            return 1;
        }
        uint32_t n_rot = 64;
        float rope_base = 1e7f;
        if (!fused_qg) {
            n_rot = head;  // полный head, без частичного RoPE
            if (const GgufKv* e = g.find_kv("qwen3.rope.dimension_count"))
                n_rot = static_cast<uint32_t>(e->u);
            if (const GgufKv* e = g.find_kv("qwen3.rope.freq_base"))
                rope_base = static_cast<float>(e->f);
        } else if (const GgufKv* e = g.find_kv("qwen35.rope.dimension_count")) {
            n_rot = static_cast<uint32_t>(e->u);
        } else if (const GgufKv* e = g.find_kv("qwen35.rope.dimension_sections")) {
            uint32_t sum = 0;
            for (uint64_t v : e->ints) sum += static_cast<uint32_t>(v);
            if (sum > 0) n_rot = sum;
        } else if (const GgufKv* e = g.find_kv("qwen35.rope.freq_base")) {
            rope_base = static_cast<float>(e->f);
        }
        if (n_rot > head) n_rot = head;
        if (verbose)
            std::printf("layer %d attn heads %u kv %u head %u n_rot %u base %.0e\n", il, n_head,
                        n_kv, head, n_rot, rope_base);

        const float* anw = reinterpret_cast<const float*>(g.data(*an));
        const float* qnw = reinterpret_cast<const float*>(g.data(*qn));
        const float* knw = reinterpret_cast<const float*>(g.data(*kn));
        const float scale = 1.0f / std::sqrt(static_cast<float>(head));

        std::vector<float> norm(hidden), attn(hidden), a(hidden);
        std::vector<float> qg(q_out), kbuf(kv_out), vbuf(kv_out);
        std::vector<float> qh(static_cast<size_t>(n_head) * head);
        std::vector<float> obuf(static_cast<size_t>(n_head) * head);
        std::vector<float> scores(session ? session->max_ctx : tokens.size());
        std::vector<float> res(hidden), lout(hidden);
        // KV: куча, локальная арена (--arena) или страницы сессии (M4b).
        std::vector<float> kcache, vcache;
        std::vector<int> kv_slots;
        if (session) {
            // страницы сессии создаются по мере роста позиции
        } else if (use_arena) {
            const uint64_t per_token = 2ull * n_kv * head * sizeof(float);
            if (per_token == 0) {
                std::fprintf(stderr, "velart: layer %d: kv dims are zero\n", il);
                return 1;
            }
            if (kv_cap == 0) {
                const uint64_t room = kArenaPageBytes - kArenaHeaderBytes - 4096;
                kv_cap = static_cast<uint32_t>(room / per_token);
                if (kv_cap == 0) {
                    std::fprintf(stderr, "velart: layer %d: kv page cannot hold a token\n", il);
                    return 1;
                }
                kv_plane = kv_cap * n_kv * head;
                const uint32_t state_bytes = static_cast<uint32_t>(
                    static_cast<uint64_t>(kv_plane) * 2 * sizeof(float));
                const uint32_t pages = static_cast<uint32_t>((tokens.size() + kv_cap - 1) / kv_cap);
                kv_arena = std::make_unique<BudgetedArena>(pages, state_bytes, 1, 1, 1, 4, pages);
                if (!kv_arena->valid()) {
                    std::fprintf(stderr, "velart: layer %d: kv page does not fit\n", il);
                    return 1;
                }
                kv_n_kv = n_kv;
                kv_head_dim = head;
            } else if (n_kv != kv_n_kv || head != kv_head_dim) {
                std::fprintf(stderr, "velart: layer %d: kv dims differ from layer 0\n", il);
                return 1;
            }
            const uint32_t pages = static_cast<uint32_t>((tokens.size() + kv_cap - 1) / kv_cap);
            if (pages > kv_arena->slots()) {
                std::fprintf(stderr, "velart: layer %d: kv pages %u > arena slots %u\n", il, pages,
                             kv_arena->slots());
                return 1;
            }
            kv_slots.assign(pages, -1);
            for (uint32_t p = 0; p < pages; ++p) {
                const int slot = kv_arena->alloc(1, p, 1);
                if (slot < 0) {
                    std::fprintf(stderr, "velart: layer %d: kv alloc failed\n", il);
                    return 1;
                }
                kv_slots[p] = slot;
                std::memset(kv_arena->arena().state(slot), 0,
                            static_cast<uint64_t>(kv_plane) * 2 * sizeof(float));
            }
            kv_pages_total += pages;
            if (pages > kv_pages_max) kv_pages_max = pages;
        } else {
            kcache.assign(static_cast<size_t>(n_kv) * tokens.size() * head, 0.0f);
            vcache.assign(static_cast<size_t>(n_kv) * tokens.size() * head, 0.0f);
        }
        auto kv_ptr = [&](uint32_t h, size_t p, bool want_v) -> float* {
            if (session) return session_kv_ptr(*session, static_cast<uint32_t>(il), h, p, want_v);
            if (use_arena) {
                const size_t pg = p / kv_cap;
                const size_t off = p % kv_cap;
                float* base = reinterpret_cast<float*>(kv_arena->arena().state(kv_slots[pg]));
                if (want_v) base += kv_plane;
                return base + (static_cast<size_t>(h) * kv_cap + off) * head;
            }
            return (want_v ? vcache.data() : kcache.data()) +
                   (static_cast<size_t>(h) * tokens.size() + p) * head;
        };
        FfnBuf fb;
        fb.norm_r.resize(hidden);
        fb.attn_post.resize(hidden);
        fb.fold.resize(std::max(hidden, ffn));
        fb.gate.resize(ffn);
        fb.up.resize(ffn);
        fb.sw.resize(ffn);
        fb.down.resize(hidden);

        for (size_t t = 0; t < tokens.size(); ++t) {
            float* x = xs.data() + t * hidden;
            const size_t p = (session ? session->pos : 0) + t;
            if (session && !session_kv_touch(*session, static_cast<uint32_t>(il), d.n_layer, n_kv,
                                             head, p)) {
                std::fprintf(stderr, "velart: layer %d: kv session page failed\n", il);
                return 1;
            }
            const float rstd = rms_scale(x, hidden, eps);
            for (uint32_t i = 0; i < hidden; ++i) {
                norm[i] = x[i] * rstd;
                attn[i] = norm[i] * anw[i];
            }
            add(node_name("norm", il), norm.data(), hidden, t);
            add(node_name("attn_norm", il), attn.data(), hidden, t);
            a = attn;
            hadamard_fold(a.data(), hidden, hm);

            proj_matvec(g, *wq, hidden, q_out, a.data(), qg.data(), row, aq, ad);
            proj_matvec(g, *wk, hidden, kv_out, a.data(), kbuf.data(), row, aq, ad);
            proj_matvec(g, *wv, hidden, kv_out, a.data(), vbuf.data(), row, aq, ad);
            add(node_name("qg", il), qg.data(), q_out, t);
            add(node_name("k_proj", il), kbuf.data(), kv_out, t);
            add(node_name("v_proj", il), vbuf.data(), kv_out, t);

            if (fused_qg) {
                // q и гейт чередуются по головам: [q 256][gate 256] на голову.
                for (uint32_t h = 0; h < n_head; ++h) {
                    std::memcpy(qh.data() + static_cast<size_t>(h) * head,
                                qg.data() + static_cast<size_t>(h) * 2 * head,
                                head * sizeof(float));
                }
            } else {
                std::memcpy(qh.data(), qg.data(),
                            static_cast<size_t>(n_head) * head * sizeof(float));
            }
            for (uint32_t h = 0; h < n_head; ++h) {
                float* p = qh.data() + static_cast<size_t>(h) * head;
                const float r = rms_scale(p, head, eps);
                for (uint32_t i = 0; i < head; ++i) p[i] *= r * qnw[i];
            }
            add(node_name("q_normed", il), qh.data(), static_cast<size_t>(n_head) * head, t);
            for (uint32_t h = 0; h < n_kv; ++h) {
                float* p = kbuf.data() + static_cast<size_t>(h) * head;
                const float r = rms_scale(p, head, eps);
                for (uint32_t i = 0; i < head; ++i) p[i] *= r * knw[i];
            }
            add(node_name("k_normed", il), kbuf.data(), kv_out, t);

            for (uint32_t h = 0; h < n_head; ++h)
                apply_rope(qh.data() + static_cast<size_t>(h) * head, n_rot,
                           static_cast<uint32_t>(p), rope_base);
            for (uint32_t h = 0; h < n_kv; ++h)
                apply_rope(kbuf.data() + static_cast<size_t>(h) * head, n_rot,
                           static_cast<uint32_t>(p), rope_base);
            add(node_name("q_rope", il), qh.data(), static_cast<size_t>(n_head) * head, t);
            add(node_name("k_rope", il), kbuf.data(), kv_out, t);

            // KV-кэш движка f16: паритет считает по округлённым k/v.
            for (uint32_t h = 0; h < n_kv; ++h) {
                float* kd = kv_ptr(h, p, false);
                float* vd = kv_ptr(h, p, true);
                for (uint32_t i = 0; i < head; ++i) {
                    kd[i] = round_f16(kbuf[static_cast<size_t>(h) * head + i]);
                    vd[i] = round_f16(vbuf[static_cast<size_t>(h) * head + i]);
                }
            }

            const uint32_t group = n_head / n_kv;
            for (uint32_t h = 0; h < n_head; ++h) {
                const uint32_t kh = h / group;
                const float* qp = qh.data() + static_cast<size_t>(h) * head;
                float maxs = -INFINITY;
                // Оракул llama.cpp: Q — f32, k/v — f16-кэш. Округление q в счёте
                // давало дрейф ~0.4 в logprob-хвосте (срез 2b), убрано.
                for (size_t j = 0; j <= p; ++j) {
                    const float* kp = kv_ptr(kh, j, false);
                    float s = 0.0f;
                    for (uint32_t i = 0; i < head; ++i) s += qp[i] * kp[i];
                    s *= scale;
                    scores[j] = s;
                    maxs = std::max(maxs, s);
                }
                float sum = 0.0f;
                for (size_t j = 0; j <= p; ++j) {
                    scores[j] = std::exp(scores[j] - maxs);
                    sum += scores[j];
                }
                float* op = obuf.data() + static_cast<size_t>(h) * head;
                std::memset(op, 0, head * sizeof(float));
                for (size_t j = 0; j <= p; ++j) {
                    const float pj = scores[j] / sum;
                    const float* vp = kv_ptr(kh, j, true);
                    for (uint32_t i = 0; i < head; ++i) op[i] += pj * vp[i];
                }
            }
            add(node_name("attn_pregate", il), obuf.data(), static_cast<size_t>(n_head) * head, t);

            // Гейт выхода — sigmoid (в SSM-слоях SiLU); у Qwen3 гейта нет.
            if (fused_qg) {
                for (uint32_t h = 0; h < n_head; ++h) {
                    float* op = obuf.data() + static_cast<size_t>(h) * head;
                    const float* gp = qg.data() + static_cast<size_t>(h) * 2 * head + head;
                    for (uint32_t i = 0; i < head; ++i) op[i] *= sigmoid(gp[i]);
                }
            }
            add(node_name("attn_gated", il), obuf.data(), static_cast<size_t>(n_head) * head, t);

            hadamard_fold(obuf.data(), n_head * head, hm);
            std::vector<float> lin(hidden);
            proj_matvec(g, *wo, n_head * head, hidden, obuf.data(), lin.data(), row, aq, ad);
            for (uint32_t i = 0; i < hidden; ++i) res[i] = x[i] + lin[i];
            add(node_name("attn_output", il), lin.data(), hidden, t);

            ffn_block(g, hm, il, eps, hidden, ffn, res.data(), lout.data(), fb, row, aq, ad, acc, t);
            std::memcpy(x, lout.data(), hidden * sizeof(float));
        }
        if (use_arena && !session) {
            for (int slot : kv_slots) kv_arena->free(slot);
            kv_slots.clear();
        }
    }

    if (session) session->pos += tokens.size();
    if (kv_arena) {
        std::fprintf(stderr, "kv pages=%u max_per_layer=%u bytes=%llu cap=%u\n", kv_pages_total,
                     kv_pages_max,
                     static_cast<unsigned long long>(kv_pages_total) * kArenaPageBytes, kv_cap);
    }
    if (arena) {
        std::fprintf(stderr, "arena pages=%u bytes=%llu evicts=%u\n", arena->used(),
                     static_cast<unsigned long long>(arena->arena_bytes()), arena->evicts());
    }
    return 0;
}

int layers_forward(const char* path, const std::vector<int>& tokens, int last_layer,
                   bool use_arena) {
    GgufFile g;
    HadamardMeta hm;
    ModelDims d;
    std::string err;
    if (!open_model(path, g, hm, d, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    Acc acc;
    std::vector<float> xs;
    if (stack_forward(g, hm, d, tokens, last_layer, xs, &acc, use_arena, true, nullptr) != 0) return 1;
    std::printf("tokens %zu hidden %u layers 0..%d eps %.1e\n", tokens.size(), d.hidden,
                std::min<int>(last_layer < 0 ? d.n_layer - 1 : last_layer, d.n_layer - 1), d.eps);
    print_acc(acc);
    g.close();
    return 0;
}

static bool head_logits(GgufFile& g, const HadamardMeta& hm, const ModelDims& d,
                        const std::vector<float>& xs, size_t t, std::vector<float>& logits,
                        std::vector<float>* norm_out, std::string& err) {
    const GgufTensor* on = need(g, "output_norm.weight", 0, 1, err);
    const GgufTensor* ow = need_any(g, "output.weight", {143, 12, 14}, 2, err);
    if (!ow) ow = need_any(g, "token_embd.weight", {143, 12, 14}, 2, err);  // tied head
    if (!on || !ow) return false;
    const uint32_t vocab = static_cast<uint32_t>(ow->dims[1]);
    if (vocab != d.vocab || static_cast<uint32_t>(ow->dims[0]) != d.hidden) {
        err = "output shape does not match embedding";
        return false;
    }
    const float* onw = reinterpret_cast<const float*>(g.data(*on));
    const float* x = xs.data() + t * d.hidden;
    std::vector<float> a(d.hidden), norm(d.hidden);
    const float r = rms_scale(x, d.hidden, d.eps);
    for (uint32_t i = 0; i < d.hidden; ++i) norm[i] = x[i] * r * onw[i];
    a = norm;
    hadamard_fold(a.data(), d.hidden, hm);
    if (norm_out) *norm_out = norm;
    logits.assign(vocab, 0.0f);
    std::vector<float> row, ad;
    std::vector<int8_t> aq;
    proj_matvec(g, *ow, d.hidden, vocab, a.data(), logits.data(), row, aq, ad);
    return true;
}

int logits_forward(const char* path, const std::vector<int>& tokens, int last_layer,
                   bool use_arena, const char* dump_logits, const char* dump_hidden) {
    GgufFile g;
    HadamardMeta hm;
    ModelDims d;
    std::string err;
    if (!open_model(path, g, hm, d, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> xs;
    if (stack_forward(g, hm, d, tokens, last_layer, xs, nullptr, use_arena, true, nullptr) != 0) return 1;
    if (dump_hidden) {
        if (std::FILE* f = std::fopen(dump_hidden, "wb")) {
            const float* last = xs.data() + (tokens.size() - 1) * d.hidden;
            std::fwrite(last, sizeof(float), d.hidden, f);
            std::fclose(f);
        } else {
            std::fprintf(stderr, "velart: cannot write %s\n", dump_hidden);
            return 1;
        }
    }

    const GgufKv* tk = g.find_kv("tokenizer.ggml.tokens");
    std::vector<float> logits;

    for (size_t t = 0; t < tokens.size(); ++t) {
        std::vector<float> norm;
        if (!head_logits(g, hm, d, xs, t, logits, &norm, err)) {
            std::fprintf(stderr, "velart: %s\n", err.c_str());
            return 1;
        }
        const uint32_t vocab = static_cast<uint32_t>(logits.size());
        if (dump_logits && t + 1 == tokens.size()) {
            if (std::FILE* f = std::fopen(dump_logits, "wb")) {
                std::fwrite(logits.data(), sizeof(float), vocab, f);
                std::fclose(f);
            } else {
                std::fprintf(stderr, "velart: cannot write %s\n", dump_logits);
                return 1;
            }
        }
        double ns = 0.0, na = 0.0;
        for (uint32_t i = 0; i < d.hidden; ++i) {
            ns += norm[i];
            na += std::fabs(norm[i]);
        }
        std::printf("final_norm t%zu sum %.4f abs %.4f s0 %.4f %.4f %.4f %.4f %.4f %.4f\n", t, ns, na,
                    norm[0], norm[1], norm[2], norm[d.hidden - 3], norm[d.hidden - 2],
                    norm[d.hidden - 1]);
        double sum = 0.0, sa = 0.0;
        for (uint32_t i = 0; i < vocab; ++i) {
            sum += logits[i];
            sa += std::fabs(logits[i]);
        }
        std::printf("logits t%zu sum %.4f abs %.4f s0 %.4f %.4f %.4f %.4f %.4f %.4f\n", t, sum, sa,
                    logits[0], logits[1], logits[2], logits[vocab - 3], logits[vocab - 2],
                    logits[vocab - 1]);
        std::vector<uint32_t> idx(vocab);
        for (uint32_t i = 0; i < vocab; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](uint32_t x1, uint32_t x2) { return logits[x1] > logits[x2]; });
        std::printf("top5 t%zu", t);
        for (int k = 0; k < 5; ++k) {
            const uint32_t id = idx[k];
            std::string text;
            if (tk && id < tk->strs.size()) text = tk->strs[id];
            std::printf(" %u %.4f \"%s\"", id, logits[id], text.c_str());
        }
        std::printf("\n");
    }
    g.close();
    return 0;
}


static uint64_t rng_next(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ull;
}

static uint32_t sample_token(const std::vector<float>& logits, float temp, int top_k, float top_p,
                             uint64_t& rng) {
    const uint32_t n = static_cast<uint32_t>(logits.size());
    if (n == 0) return 0;
    if (temp <= 0.0f) {
        return static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    const float mx = *std::max_element(logits.begin(), logits.end());
    std::vector<float> p(n);
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        p[i] = std::exp((logits[i] - mx) / temp);
        sum += p[i];
    }
    const uint32_t k =
        (top_k > 0 && static_cast<uint32_t>(top_k) < n) ? static_cast<uint32_t>(top_k) : n;
    std::vector<uint32_t> idx(n);
    for (uint32_t i = 0; i < n; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](uint32_t a, uint32_t b) { return p[a] > p[b]; });
    const double target = (top_p <= 0.0f || top_p > 1.0f) ? 1.0 : static_cast<double>(top_p);
    double cum = 0.0;
    uint32_t keep = 0;
    for (; keep < k; ++keep) {
        cum += p[idx[keep]] / sum;
        if (cum >= target) {
            ++keep;
            break;
        }
    }
    if (keep == 0) keep = 1;
    double renorm = 0.0;
    for (uint32_t i = 0; i < keep; ++i) renorm += p[idx[i]];
    const double u = static_cast<double>(rng_next(rng) >> 11) / 9007199254740992.0;
    double acc = 0.0;
    for (uint32_t i = 0; i < keep; ++i) {
        acc += p[idx[i]] / renorm;
        if (u < acc) return idx[i];
    }
    return idx[keep - 1];
}

int generate_forward(const char* path, const GenerateParams& p, std::FILE* out) {
    GgufFile g;
    HadamardMeta hm;
    ModelDims d;
    std::string err;
    if (!open_model(path, g, hm, d, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    if (p.prompt.empty() || p.max_new < 0) {
        std::fprintf(stderr, "velart: generate needs a prompt and max_new >= 0\n");
        return 1;
    }
    const GgufKv* tk = g.find_kv("tokenizer.ggml.tokens");
    int eos = -1;
    if (const GgufKv* e = g.find_kv("tokenizer.ggml.eos_token_id");
        e && e->kind == GgufKv::Kind::Int) {
        eos = static_cast<int>(e->u);
    }
    // Стоп-множество: eos плюс control-токены, закрывающие ответ
    std::vector<int> stop_ids;
    if (eos >= 0) stop_ids.push_back(eos);
    if (tk) {
        for (const char* name : {"<|im_end|>", "<|endoftext|>"}) {
            for (size_t i = 0; i < tk->strs.size(); ++i) {
                if (tk->strs[i] == name) {
                    stop_ids.push_back(static_cast<int>(i));
                    break;
                }
            }
        }
    }
    stop_ids.erase(std::unique(stop_ids.begin(), stop_ids.end()), stop_ids.end());
    Session session;
    session.max_ctx = p.prompt.size() + static_cast<size_t>(p.max_new) + 1;
    std::vector<int> tokens = p.prompt;
    uint64_t rng = p.seed ? p.seed : 1u;
    std::vector<float> xs, logits;
    if (stack_forward(g, hm, d, tokens, p.last_layer, xs, nullptr, false, false, &session) != 0)
        return 1;
    if (!head_logits(g, hm, d, xs, tokens.size() - 1, logits, nullptr, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    for (int step = 0; step < p.max_new; ++step) {
        const uint32_t id = sample_token(logits, p.temp, p.top_k, p.top_p, rng);
        std::string text;
        if (tk && id < tk->strs.size()) text = tk->strs[id];
        std::fprintf(out, "token %u \"%s\"\n", id, text.c_str());
        std::fflush(out);
        if (std::find(stop_ids.begin(), stop_ids.end(), static_cast<int>(id))
            != stop_ids.end())
            break;
        tokens.assign(1, static_cast<int>(id));
        if (stack_forward(g, hm, d, tokens, p.last_layer, xs, nullptr, false, false, &session) != 0)
            return 1;
        if (!head_logits(g, hm, d, xs, 0, logits, nullptr, err)) {
            std::fprintf(stderr, "velart: %s\n", err.c_str());
            return 1;
        }
    }
    std::fprintf(stderr, "session pages=%u budget=%u kv_cap=%u pages_per_layer=%u ctx=%zu\n",
                 session.pages, session.budget_pages, session.kv_cap,
                 session.kv_pages_per_layer, session.max_ctx);
    g.close();
    return 0;
}

}  // namespace vela::rt

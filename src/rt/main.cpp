// velart — свой рантайм Vela: инспекция весов и проверка декванта на реальных байтах.
#include <rt/dequant.hpp>
#include <rt/gguf.hpp>
#include <rt/hadamard.hpp>
#include <rt/ptq1.hpp>
#include <rt/safetensors.hpp>

#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace vela::rt;

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage:\n"
                 "  velart inspect FILE\n"
                 "  velart verify  FILE [--layer N] [--expert E]\n"
                 "  velart dump    FILE --layer N --expert E [--row R] [--n K]\n"
                 "  velart gguf-inspect FILE\n"
                 "  velart gguf-verify  FILE [--tensor NAME] [--blocks N]\n"
                 "  velart hadamard     FILE\n"
                 "  velart gguf-dump    FILE --tensor NAME --blocks N --out PATH\n"
                 "  velart embd         FILE --token N [--out PATH]\n"
                 "  velart layer0       FILE --token N\n");
}

std::string human(uint64_t bytes) {
    char buf[32];
    const double mb = static_cast<double>(bytes) / (1024.0 * 1024.0);
    if (mb >= 1024.0) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", mb / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f MiB", mb);
    }
    return buf;
}

struct ExpertView {
    const TensorInfo* codes = nullptr;
    const TensorInfo* scales = nullptr;
    const TensorInfo* amax = nullptr;
    const TensorInfo* denom = nullptr;
    bool nvfp4 = false;  // иначе MXFP8
    uint32_t experts = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
};

// Разбор "w13" / "w2" в одном слое.
bool expert_view(const SafeTensors& st, int layer, const char* part, ExpertView& v) {
    const std::string prefix = "model.llm.layers." + std::to_string(layer) + ".mlp.experts." + part +
                               "_weight";
    v = ExpertView{};
    v.codes = st.find(prefix);
    if (!v.codes || v.codes->shape.size() != 3) return false;
    v.experts = static_cast<uint32_t>(v.codes->shape[0]);
    v.rows = static_cast<uint32_t>(v.codes->shape[1]);
    const std::string sfx = "_weight";
    std::string sc = prefix;
    sc.replace(sc.size() - sfx.size(), sfx.size(), "_weight_scale");
    v.scales = st.find(sc);
    if (!v.scales || v.scales->shape.size() != 3) return false;
    std::string am = prefix;
    am.replace(am.size() - sfx.size(), sfx.size(), "_weight_amax");
    v.amax = st.find(am);
    std::string dn = prefix;
    dn.replace(dn.size() - sfx.size(), sfx.size(), "_weight_outer_scale_denominator");
    v.denom = st.find(dn);
    v.nvfp4 = v.codes->dtype == DType::U8;
    if (v.nvfp4) {
        if (!v.amax || !v.denom || v.denom->count() != 1) return false;
        v.cols = static_cast<uint32_t>(v.codes->shape[2] * 2);
        if (v.scales->shape[2] != v.cols / 16) return false;
    } else {
        if (v.codes->dtype != DType::F8_E4M3) return false;
        v.cols = static_cast<uint32_t>(v.codes->shape[2]);
        if (v.scales->dtype != DType::U8 || v.scales->shape[2] != v.cols / 32) return false;
    }
    return true;
}

float denom_value(const SafeTensors& st, const TensorInfo* t) {
    float d = 0.0f;
    std::memcpy(&d, st.data(*t), sizeof(d));
    return d;
}

int cmd_inspect(const char* path) {
    SafeTensors st;
    std::string err;
    if (!st.open(path, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    std::printf("file   %s\n", path);
    std::printf("bytes  %" PRIu64 " (%s), header %" PRIu64 ", tensors %zu\n", st.file_size,
                human(st.file_size).c_str(), st.header_bytes, st.tensors.size());
    std::map<std::string, uint64_t> by_dtype;
    for (const auto& t : st.tensors) by_dtype[dtype_name(t.dtype)] += t.nbytes();
    for (const auto& kv : by_dtype) {
        std::printf("dtype  %-8s %" PRIu64 " bytes (%s)\n", kv.first.c_str(), kv.second,
                    human(kv.second).c_str());
    }
    uint64_t expert_bytes = 0;
    std::printf("\nlayer  fmt    w13/expert  w2/expert  expert total  pages/expert\n");
    for (int layer = 0; layer < 1024; ++layer) {
        ExpertView a, b;
        if (!expert_view(st, layer, "w13", a)) continue;
        if (!expert_view(st, layer, "w2", b)) {
            std::printf("layer %d: w2 not found\n", layer);
            return 1;
        }
        const uint64_t per_expert_a = a.codes->nbytes() / a.experts + a.scales->nbytes() / a.experts +
                                      (a.amax ? a.amax->nbytes() / a.experts : 0);
        const uint64_t per_expert_b = b.codes->nbytes() / b.experts + b.scales->nbytes() / b.experts +
                                      (b.amax ? b.amax->nbytes() / b.experts : 0);
        uint64_t per_expert = per_expert_a + per_expert_b;
        expert_bytes += per_expert * a.experts;
        const double pages = static_cast<double>(per_expert) / (4.0 * 1024 * 1024);
        std::printf("%5d  %-6s %10s  %10s  %10s  %.2f\n", layer, a.nvfp4 ? "nvfp4" : "mxfp8",
                    human(per_expert_a).c_str(), human(per_expert_b).c_str(), human(per_expert).c_str(),
                    pages);
    }
    std::printf("\nexpert weights total %s (%.1f%% of file)\n", human(expert_bytes).c_str(),
                100.0 * static_cast<double>(expert_bytes) / static_cast<double>(st.file_size));
    st.close();
    return 0;
}

struct Args {
    const char* file = nullptr;
    int layer = 0;
    int expert = 0;
    int row = 0;
    int n = 8;
};

bool parse_args(int argc, char** argv, Args& a) {
    for (int k = 2; k < argc; ++k) {
        const std::string f = argv[k];
        auto next = [&](int& out) {
            if (k + 1 >= argc) return false;
            out = std::atoi(argv[++k]);
            return true;
        };
        if (f == "--layer") {
            if (!next(a.layer)) return false;
        } else if (f == "--expert") {
            if (!next(a.expert)) return false;
        } else if (f == "--row") {
            if (!next(a.row)) return false;
        } else if (f == "--n") {
            if (!next(a.n)) return false;
        } else if (f.rfind("--", 0) == 0) {
            return false;
        } else if (!a.file) {
            a.file = argv[k];
        } else {
            return false;
        }
    }
    return a.file != nullptr;
}

// Деквант одного эксперта целиком в float, плюс проверка против amax из файла.
int cmd_verify(const Args& args) {
    SafeTensors st;
    std::string err;
    if (!st.open(args.file, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    ExpertView a, b;
    if (!expert_view(st, args.layer, "w13", a) || !expert_view(st, args.layer, "w2", b)) {
        std::fprintf(stderr, "velart: layer %d has no expert refs\n", args.layer);
        return 1;
    }
    if (args.expert < 0 || static_cast<uint32_t>(args.expert) >= a.experts) {
        std::fprintf(stderr, "velart: expert %d out of %u\n", args.expert, a.experts);
        return 1;
    }
    std::vector<float> buf(static_cast<size_t>(a.rows) * a.cols);
    struct Part {
        const char* name;
        ExpertView* v;
        float amax;
        float measured;
    };
    Part parts[2] = {{"w13", &a, 0.0f, 0.0f}, {"w2", &b, 0.0f, 0.0f}};
    for (Part& p : parts) {
        ExpertView& v = *p.v;
        const uint8_t* codes = st.data(*v.codes);
        const uint8_t* scales = st.data(*v.scales);
        const size_t code_stride = v.nvfp4 ? static_cast<size_t>(v.cols) / 2 : v.cols;
        const size_t scale_stride = v.nvfp4 ? static_cast<size_t>(v.cols) / 16 : v.cols / 32;
        const uint8_t* c = codes + static_cast<size_t>(args.expert) * v.rows * code_stride;
        const uint8_t* s = scales + static_cast<size_t>(args.expert) * v.rows * scale_stride;
        float outer = 1.0f;
        if (v.nvfp4) {
            float amax = 0.0f;
            std::memcpy(&amax, st.data(*v.amax) + 4 * static_cast<size_t>(args.expert), sizeof(amax));
            outer = amax / denom_value(st, v.denom);
            p.amax = amax;
        }
        if (v.nvfp4) {
            dequant_nvfp4_expert(c, s, v.rows, v.cols, outer, buf.data());
        } else {
            dequant_mxfp8_expert(c, s, v.rows, v.cols, buf.data());
        }
        p.measured = row_amax(buf.data(), buf.size());
        if (v.nvfp4) {
            std::printf("%s layer %d expert %d: amax %.6f, max|dequant| %.6f, ratio %.4f\n", p.name,
                        args.layer, args.expert, p.amax, p.measured, p.measured / p.amax);
        } else {
            std::printf("%s layer %d expert %d: max|dequant| %.6f (mxfp8, amax не хранится)\n", p.name,
                        args.layer, args.expert, p.measured);
        }
    }
    bool ok = true;
    for (const Part& p : parts) {
        if (p.v->nvfp4) {
            const double r = static_cast<double>(p.measured) / static_cast<double>(p.amax);
            // FP4 не попадает в amax точно: проверяем порядок и сходимость сверху.
            if (!(r > 0.9 && r < 1.001)) ok = false;
        }
        if (!std::isfinite(p.measured) || p.measured == 0.0f) ok = false;
    }
    st.close();
    if (!ok) {
        std::fprintf(stderr, "velart: verify failed\n");
        return 1;
    }
    return 0;
}

int cmd_dump(const Args& args) {
    SafeTensors st;
    std::string err;
    if (!st.open(args.file, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    ExpertView v;
    if (!expert_view(st, args.layer, "w13", v)) {
        std::fprintf(stderr, "velart: no w13 at layer %d\n", args.layer);
        return 1;
    }
    if (args.expert < 0 || static_cast<uint32_t>(args.expert) >= v.experts || args.row < 0 ||
        static_cast<uint32_t>(args.row) >= v.rows) {
        std::fprintf(stderr, "velart: expert/row out of range\n");
        return 1;
    }
    const size_t code_stride = v.nvfp4 ? static_cast<size_t>(v.cols) / 2 : v.cols;
    const size_t scale_stride = v.nvfp4 ? static_cast<size_t>(v.cols) / 16 : v.cols / 32;
    const uint8_t* c = st.data(*v.codes) +
                       (static_cast<size_t>(args.expert) * v.rows + static_cast<size_t>(args.row)) *
                           code_stride;
    const uint8_t* s = st.data(*v.scales) +
                       (static_cast<size_t>(args.expert) * v.rows + static_cast<size_t>(args.row)) *
                           scale_stride;
    float outer = 1.0f;
    if (v.nvfp4) {
        float amax = 0.0f;
        std::memcpy(&amax, st.data(*v.amax) + 4 * static_cast<size_t>(args.expert), sizeof(amax));
        outer = amax / denom_value(st, v.denom);
    }
    std::vector<float> row(v.cols);
    if (v.nvfp4) {
        dequant_nvfp4_row(c, s, v.cols, outer, row.data());
    } else {
        dequant_mxfp8_row(c, s, v.cols, row.data());
    }
    int n = args.n < 0 ? 0 : args.n;
    if (n > static_cast<int>(v.cols)) n = static_cast<int>(v.cols);
    std::printf("layer %d expert %d row %d (%s, %u values), first %d:\n", args.layer, args.expert,
                args.row, v.nvfp4 ? "nvfp4" : "mxfp8", v.cols, n);
    for (int k = 0; k < n; ++k) std::printf("  [%d] %.8f\n", k, row[static_cast<size_t>(k)]);
    st.close();
    return 0;
}


// ---- Bonsai: GGUF + PTQ1_0 ---------------------------------------------------

int cmd_gguf_inspect(const char* path) {
    GgufFile g;
    std::string err;
    if (!g.open(path, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    std::printf("file    %s\n", path);
    std::printf("bytes   %" PRIu64 " (%s), gguf v%u, alignment %u\n", g.size, human(g.size).c_str(),
                g.version, g.alignment);
    std::printf("header  %" PRIu64 ", data %" PRIu64 ", tensors %zu, kv %zu\n", g.header_end,
                g.data_start, g.tensors.size(), g.kv.size());
    std::map<std::string, std::pair<uint64_t, uint64_t>> by_type;  // name -> {count, bytes}
    uint64_t total = 0;
    for (const auto& t : g.tensors) {
        const GgufTypeInfo ti = gguf_type_info(t.type);
        by_type[ti.name].first += 1;
        by_type[ti.name].second += t.nbytes();
        total += t.nbytes();
    }
    for (const auto& kv : by_type) {
        std::printf("type    %-8s %4" PRIu64 " tensors %" PRIu64 " bytes (%s)\n", kv.first.c_str(),
                    kv.second.first, kv.second.second, human(kv.second.second).c_str());
    }
    std::printf("payload %s of %s\n", human(total).c_str(), human(g.size - g.data_start).c_str());
    if (total != g.size - g.data_start) {
        std::printf("WARN: payload %" PRIu64 " != file data %" PRIu64 "\n", total,
                    g.size - g.data_start);
    }
    if (const GgufKv* bs = g.find_kv("prism.hadamard.block_size")) {
        std::printf("hadamard block_size %" PRIu64 "\n", bs->u);
    }
    if (const GgufKv* wn = g.find_kv("prism.hadamard.weight_names")) {
        std::printf("hadamard folded weights %zu\n", wn->strs.size());
    }
    if (const GgufKv* sw = g.find_kv("prism.hadamard.sign_widths")) {
        std::printf("hadamard sign widths");
        for (uint64_t v : sw->ints) std::printf(" %" PRIu64, v);
        std::printf("\n");
    }
    if (const GgufKv* sv = g.find_kv("prism.hadamard.sign_values")) {
        std::printf("hadamard sign values %zu\n", sv->ints.size());
    }
    if (const GgufKv* iw = g.find_kv("prism.hadamard.inverse_weight_names")) {
        std::printf("hadamard inverse tables");
        for (const auto& n : iw->strs) std::printf(" %s", n.c_str());
        std::printf("\n");
    }
    g.close();
    return 0;
}

// Структурная проверка блоков PTQ1_0: скейл = amax блока, значения строго {0, +-d}.
int cmd_gguf_verify(const char* path, const char* tensor_name, int want_blocks) {
    GgufFile g;
    std::string err;
    if (!g.open(path, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    const GgufTensor* t = nullptr;
    if (tensor_name) {
        t = g.find(tensor_name);
        if (!t) {
            std::fprintf(stderr, "velart: tensor not found: %s\n", tensor_name);
            return 1;
        }
    } else {
        t = g.find("blk.0.attn_gate.weight");
        if (!t) {
            for (const auto& x : g.tensors) {
                if (x.type == 143) {
                    t = &x;
                    break;
                }
            }
        }
    }
    if (!t || t->type != 143) {
        std::fprintf(stderr, "velart: no PTQ1_0 tensor to verify\n");
        return 1;
    }
    const uint64_t nblocks_total = t->nbytes() / kPtq1BlockBytes;
    uint64_t nblocks = nblocks_total;
    if (want_blocks > 0 && static_cast<uint64_t>(want_blocks) < nblocks) {
        nblocks = static_cast<uint64_t>(want_blocks);
    }
    std::vector<float> out(kPtq1Group);
    uint64_t bad_scale = 0, bad_max = 0, all_zero = 0, trits[3] = {0, 0, 0};
    double sum_abs = 0.0;
    const uint8_t* p = g.data(*t);
    for (uint64_t b = 0; b < nblocks; ++b) {
        ptq1_dequant_block(p + b * kPtq1BlockBytes, out.data());
        const float d = f16_to_f32(static_cast<uint16_t>(p[b * kPtq1BlockBytes + 26] |
                                                        (p[b * kPtq1BlockBytes + 27] << 8)));
        if (!(std::isfinite(d) && d > 0.0f)) ++bad_scale;
        uint32_t nonzero = 0;
        for (uint32_t k = 0; k < kPtq1Group; ++k) {
            const float v = out[k];
            const float r = d != 0.0f ? v / d : 0.0f;
            if (r == 1.0f) {
                ++trits[2];
                ++nonzero;
            } else if (r == -1.0f) {
                ++trits[0];
                ++nonzero;
            } else if (r == 0.0f) {
                ++trits[1];
            } else {
                ++bad_max;
            }
            sum_abs += std::fabs(v);
        }
        if (nonzero == 0) ++all_zero;
    }
    const uint64_t ntot = trits[0] + trits[1] + trits[2];
    std::printf("tensor %s dims", t->name.c_str());
    for (uint64_t d : t->dims) std::printf(" %" PRIu64, d);
    std::printf("\nblocks %" PRIu64 " из %" PRIu64 ", значений %" PRIu64 "\n", nblocks, nblocks_total,
                ntot);
    std::printf("доли: -1 %.4f, 0 %.4f, +1 %.4f; mean|w| %.6g\n",
                ntot ? static_cast<double>(trits[0]) / ntot : 0.0,
                ntot ? static_cast<double>(trits[1]) / ntot : 0.0,
                ntot ? static_cast<double>(trits[2]) / ntot : 0.0,
                ntot ? sum_abs / ntot : 0.0);
    g.close();
    if (bad_scale || bad_max || all_zero) {
        std::fprintf(stderr, "velart: verify failed: bad_scale %" PRIu64 ", not ternary %" PRIu64
                             ", all-zero blocks %" PRIu64 "\n",
                     bad_scale, bad_max, all_zero);
        return 1;
    }
    return 0;
}

// Hadamard-метаданные Bonsai и самопроверка свёртки на каждой ширине входа.
int cmd_hadamard(const char* path) {
    GgufFile g;
    std::string err;
    if (!g.open(path, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    HadamardMeta m;
    if (!parse_hadamard(g, m, err)) {
        std::fprintf(stderr, "velart: hadamard: %s\n", err.c_str());
        return 1;
    }
    std::printf("block_size %u, ширин %zu, знаков %" PRIu64 "\n", m.block_size, m.widths.size(),
                m.total_signs());
    double worst = 0.0;
    for (size_t k = 0; k < m.widths.size(); ++k) {
        const uint32_t w = m.widths[k];
        std::vector<float> x(w), orig(w);
        uint32_t seed = 0x9E3779B9u ^ w;
        for (uint32_t i = 0; i < w; ++i) {
            seed = seed * 1664525u + 1013904223u;
            x[i] = static_cast<float>(seed >> 8) / 16777216.0f - 1.0f;
        }
        orig = x;
        hadamard_fold(x.data(), w, m);
        hadamard_unfold(x.data(), w, m);
        double e = 0.0;
        for (uint32_t i = 0; i < w; ++i) e = std::max(e, static_cast<double>(std::fabs(x[i] - orig[i])));
        std::printf("width %5u: блоков %2u, round-trip max|err| %.3g\n", w, w / m.block_size, e);
        worst = std::max(worst, e);
    }
    g.close();
    if (worst > 1e-3) {
        std::fprintf(stderr, "velart: hadamard round-trip failed: %.3g\n", worst);
        return 1;
    }
    std::printf("fold->unfold точен: max|err| %.3g\n", worst);
    return 0;
}

// Дамп деквантованных блоков в сырой float32: нужен для сверки с внешним оракулом.
int cmd_gguf_dump(const char* path, const char* tensor_name, int want_blocks, const char* out_path) {
    GgufFile g;
    std::string err;
    if (!g.open(path, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    const GgufTensor* t = g.find(tensor_name);
    if (!t || t->type != 143) {
        std::fprintf(stderr, "velart: no PTQ1_0 tensor: %s\n", tensor_name);
        return 1;
    }
    const uint64_t total = t->nbytes() / kPtq1BlockBytes;
    uint64_t n = total;
    if (want_blocks > 0 && static_cast<uint64_t>(want_blocks) < n) n = static_cast<uint64_t>(want_blocks);
    std::vector<float> out(static_cast<size_t>(n) * kPtq1Group);
    ptq1_dequant(g.data(*t), n, out.data());
    std::FILE* f = std::fopen(out_path, "wb");
    if (!f) {
        std::fprintf(stderr, "velart: cannot write %s\n", out_path);
        return 1;
    }
    const size_t wrote = std::fwrite(out.data(), sizeof(float), out.size(), f);
    std::fclose(f);
    g.close();
    if (wrote != out.size()) {
        std::fprintf(stderr, "velart: short write\n");
        return 1;
    }
    std::printf("dump %" PRIu64 " blocks -> %s\n", n, out_path);
    return 0;
}

// Один ряд token_embd: декод, H по блокам, знаки. Печатает те же срезы, что llama-eval-callback.
int cmd_embd(const char* path, int token, const char* out_path) {
    GgufFile g;
    std::string err;
    if (!g.open(path, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    const GgufTensor* t = g.find("token_embd.weight");
    if (!t || t->type != 143 || t->dims.size() != 2) {
        std::fprintf(stderr, "velart: token_embd.weight is not PTQ1_0 [hidden, vocab]\n");
        return 1;
    }
    const uint32_t hidden = static_cast<uint32_t>(t->dims[0]);
    const uint64_t vocab = t->dims[1];
    if (token < 0 || static_cast<uint64_t>(token) >= vocab) {
        std::fprintf(stderr, "velart: token %d out of %llu\n", token, static_cast<unsigned long long>(vocab));
        return 1;
    }
    HadamardMeta m;
    if (!parse_hadamard(g, m, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    const std::vector<float>* signs = m.signs_for(hidden);
    if (!signs) {
        std::fprintf(stderr, "velart: no sign vector for width %u\n", hidden);
        return 1;
    }
    const uint64_t row_bytes = static_cast<uint64_t>(hidden) / kPtq1Group * kPtq1BlockBytes;
    std::vector<float> z(hidden), hz(hidden), hs(hidden);
    ptq1_dequant(g.data(*t) + static_cast<uint64_t>(token) * row_bytes, hidden / kPtq1Group, z.data());
    hz = z;
    fwht_blocks_inplace(hz.data(), hidden, m.block_size);
    hs = hz;
    for (uint32_t i = 0; i < hidden; ++i) hs[i] *= (*signs)[i];

    auto flat = [&](const char* name, const std::vector<float>& v) {
        std::printf("%s flat %.4f %.4f %.4f %.4f %.4f %.4f\n", name, v[0], v[1], v[2], v[hidden - 3],
                    v[hidden - 2], v[hidden - 1]);
    };
    auto blocks = [&](const char* name, const std::vector<float>& v) {
        const uint32_t b = m.block_size;
        for (uint32_t off = 0, i = 0; off + b <= hidden; off += b, ++i) {
            std::printf("%s b%u %.4f %.4f %.4f %.4f %.4f %.4f\n", name, i, v[off], v[off + 1],
                        v[off + 2], v[off + b - 3], v[off + b - 2], v[off + b - 1]);
        }
    };
    auto sums = [&](const char* name, const std::vector<float>& v) {
        double s64 = 0.0;
        float s32 = 0.0f;
        for (float x : v) {
            s64 += x;
            s32 += x;
        }
        std::printf("sum %s %.6f %.6f\n", name, s32, s64);
    };
    std::printf("token %d hidden %u block %u\n", token, hidden, m.block_size);
    blocks("z", z);
    blocks("hz", hz);
    blocks("hs", hs);
    flat("z", z);
    flat("hz", hz);
    flat("hs", hs);
    sums("z", z);
    sums("hz", hz);
    sums("hs", hs);
    if (out_path) {
        std::FILE* f = std::fopen(out_path, "wb");
        if (!f || std::fwrite(hs.data(), sizeof(float), hs.size(), f) != hs.size()) {
            std::fprintf(stderr, "velart: cannot write %s\n", out_path);
            if (f) std::fclose(f);
            return 1;
        }
        std::fclose(f);
    }
    g.close();
    return 0;
}

// S5, шаг 1: token_embd -> unfold -> RMSNorm -> attn_norm -> fold -> attn_qkv.
// Повторяет узлы графа Prism для слоя 0 и печатает те же срезы, что llama-eval-callback.
int cmd_layer0(const char* path, int token) {
    GgufFile g;
    std::string err;
    if (!g.open(path, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    HadamardMeta m;
    if (!parse_hadamard(g, m, err)) {
        std::fprintf(stderr, "velart: %s\n", err.c_str());
        return 1;
    }
    const GgufTensor* emb = g.find("token_embd.weight");
    const GgufTensor* nw = g.find("blk.0.attn_norm.weight");
    const GgufTensor* wq = g.find("blk.0.attn_qkv.weight");
    if (!emb || !nw || !wq || emb->type != 143 || wq->type != 143 || nw->type != 0) {
        std::fprintf(stderr, "velart: layer0 tensors missing\n");
        return 1;
    }
    const uint32_t hidden = static_cast<uint32_t>(emb->dims[0]);
    if (static_cast<uint64_t>(token) >= emb->dims[1]) {
        std::fprintf(stderr, "velart: token out of range\n");
        return 1;
    }
    float eps = 1e-6f;
    if (const GgufKv* e = g.find_kv("qwen35.attention.layer_norm_rms_epsilon")) {
        if (e->kind == GgufKv::Kind::Float) eps = static_cast<float>(e->f);
    }
    std::vector<float> z(hidden), x(hidden), norm(hidden), attn(hidden), a(hidden);
    const uint64_t row_bytes = static_cast<uint64_t>(hidden) / kPtq1Group * kPtq1BlockBytes;
    ptq1_dequant(g.data(*emb) + static_cast<uint64_t>(token) * row_bytes, hidden / kPtq1Group, z.data());
    hadamard_unfold(z.data(), hidden, m);  // x = s * H(z), как model.input_embed
    x = z;

    double msq = 0.0;
    for (float v : x) msq += static_cast<double>(v) * v;
    const float rstd = 1.0f / std::sqrt(static_cast<float>(msq / hidden) + eps);
    const float* w = reinterpret_cast<const float*>(g.data(*nw));
    for (uint32_t i = 0; i < hidden; ++i) {
        norm[i] = x[i] * rstd;
        attn[i] = norm[i] * w[i];
    }
    a = attn;
    hadamard_fold(a.data(), hidden, m);  // H(s * attn)

    const uint32_t out_dim = static_cast<uint32_t>(wq->dims[1]);
    const uint32_t cols = static_cast<uint32_t>(wq->dims[0]);
    if (cols != hidden) {
        std::fprintf(stderr, "velart: qkv input %u != hidden %u\n", cols, hidden);
        return 1;
    }
    // Движок считает PTQ1_0 x Q8_0: активация квантуется блоками 32 (d = f16 amax/127).
    // Считаем оба варианта, чтобы расхождение было видно числом, а не на глаз.
    std::vector<int8_t> aq(cols);
    std::vector<float> ad(cols / 32);
    for (uint32_t b = 0; b < cols / 32; ++b) {
        float amax = 0.0f;
        for (uint32_t k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(a[b * 32 + k]));
        const float d = amax / 127.0f;  // движок считает скейл в f32; f16-вариант проверен и хуже
        ad[b] = d;
        for (uint32_t k = 0; k < 32; ++k) {
            const int v = static_cast<int>(std::lround(a[b * 32 + k] / (d != 0.0f ? d : 1.0f)));
            aq[b * 32 + k] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
    }
    std::vector<float> qkv(out_dim), qkv_q8(out_dim), row(cols);
    const uint64_t w_row = static_cast<uint64_t>(cols) / kPtq1Group * kPtq1BlockBytes;
    const uint8_t* wbase = g.data(*wq);
    for (uint32_t r = 0; r < out_dim; ++r) {
        ptq1_dequant(wbase + static_cast<uint64_t>(r) * w_row, cols / kPtq1Group, row.data());
        float acc = 0.0f;
        for (uint32_t i = 0; i < cols; ++i) acc += row[i] * a[i];
        qkv[r] = acc;
        float acc8 = 0.0f;  // блок: сначала точная сумма q*w, затем умножение на d
        for (uint32_t b = 0; b < cols / 32; ++b) {
            float part = 0.0f;
            for (uint32_t k = 0; k < 32; ++k) {
                part += row[b * 32 + k] * static_cast<float>(aq[b * 32 + k]);
            }
            acc8 += part * ad[b];
        }
        qkv_q8[r] = acc8;
    }

    auto report = [&](const char* name, const std::vector<float>& v) {
        double s64 = 0.0;
        float s32 = 0.0f;
        for (float t : v) {
            s64 += t;
            s32 += t;
        }
        const size_t n = v.size();
        std::printf("%s %.4f %.4f %.4f %.4f %.4f %.4f sum32 %.6f sum64 %.6f\n", name, v[0], v[1],
                    v[2], v[n - 3], v[n - 2], v[n - 1], s32, s64);
    };
    // SSM_CONV: depthwise conv по 4 шагам, у первого токена история нулевая,
    // значит out[i] = qkv[i] * w[3][i]; затем SiLU.
    const GgufTensor* cw = g.find("blk.0.ssm_conv1d.weight");
    std::vector<float> raw(out_dim), sil(out_dim);
    if (cw && cw->type == 0 && cw->count() == static_cast<uint64_t>(out_dim) * 4) {
        const float* cwf = reinterpret_cast<const float*>(g.data(*cw));
        for (uint32_t i = 0; i < out_dim; ++i) {
            raw[i] = qkv_q8[i] * cwf[3 + 4u * i];
            sil[i] = raw[i] / (1.0f + std::exp(-raw[i]));
        }
    } else {
        std::fprintf(stderr, "velart: ssm_conv1d missing or wrong shape\n");
        return 1;
    }

    std::printf("token %d hidden %u out %u eps %.1e\n", token, hidden, out_dim, eps);
    report("norm-0", norm);
    report("attn_norm-0", attn);
    report("qkv-0", qkv);
    report("qkv-0q8", qkv_q8);
    report("conv_raw-0", raw);
    report("conv_silu-0", sil);
    g.close();
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        usage();
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "inspect") {
        if (argc != 3) {
            usage();
            return 2;
        }
        return cmd_inspect(argv[2]);
    }
    if (cmd == "layer0") {
        const char* file = nullptr;
        int token = -1;
        for (int k = 2; k < argc; ++k) {
            const std::string f = argv[k];
            if (f == "--token" && k + 1 < argc) {
                token = std::atoi(argv[++k]);
            } else if (!file) {
                file = argv[k];
            } else {
                usage();
                return 2;
            }
        }
        if (!file || token < 0) {
            usage();
            return 2;
        }
        return cmd_layer0(file, token);
    }
    if (cmd == "embd") {
        const char* file = nullptr;
        const char* out = nullptr;
        int token = -1;
        for (int k = 2; k < argc; ++k) {
            const std::string f = argv[k];
            if (f == "--token" && k + 1 < argc) {
                token = std::atoi(argv[++k]);
            } else if (f == "--out" && k + 1 < argc) {
                out = argv[++k];
            } else if (!file) {
                file = argv[k];
            } else {
                usage();
                return 2;
            }
        }
        if (!file || token < 0) {
            usage();
            return 2;
        }
        return cmd_embd(file, token, out);
    }
    if (cmd == "gguf-dump") {
        const char* file = nullptr;
        const char* tensor = nullptr;
        const char* out = nullptr;
        int blocks = 0;
        for (int k = 2; k < argc; ++k) {
            const std::string f = argv[k];
            if (f == "--tensor" && k + 1 < argc) {
                tensor = argv[++k];
            } else if (f == "--blocks" && k + 1 < argc) {
                blocks = std::atoi(argv[++k]);
            } else if (f == "--out" && k + 1 < argc) {
                out = argv[++k];
            } else if (!file) {
                file = argv[k];
            } else {
                usage();
                return 2;
            }
        }
        if (!file || !tensor || !out) {
            usage();
            return 2;
        }
        return cmd_gguf_dump(file, tensor, blocks, out);
    }
    if (cmd == "hadamard") {
        if (argc != 3) {
            usage();
            return 2;
        }
        return cmd_hadamard(argv[2]);
    }
    if (cmd == "gguf-inspect") {
        if (argc != 3) {
            usage();
            return 2;
        }
        return cmd_gguf_inspect(argv[2]);
    }
    if (cmd == "gguf-verify") {
        const char* file = nullptr;
        const char* tensor = nullptr;
        int blocks = 0;
        for (int k = 2; k < argc; ++k) {
            const std::string f = argv[k];
            if (f == "--tensor" && k + 1 < argc) {
                tensor = argv[++k];
            } else if (f == "--blocks" && k + 1 < argc) {
                blocks = std::atoi(argv[++k]);
            } else if (!file) {
                file = argv[k];
            } else {
                usage();
                return 2;
            }
        }
        if (!file) {
            usage();
            return 2;
        }
        return cmd_gguf_verify(file, tensor, blocks);
    }
    if (cmd == "verify" || cmd == "dump") {
        Args a;
        if (!parse_args(argc, argv, a)) {
            usage();
            return 2;
        }
        return cmd == "verify" ? cmd_verify(a) : cmd_dump(a);
    }
    usage();
    return 2;
}

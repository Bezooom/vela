// velart_gpu: резидентная GPU-сессия (M4c). CLI для замера TTFT и tok/s на реальных весах.
#include <rt/gpu_session.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace vela::rt;

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage:\n"
                 "  velart_gpu generate FILE --tokens N,M [--max-new K] [--last L] [--ctx C] [--spec K]\n"
                 "                    [--chunk N] [--arena] [--arena-mib M] [--kv f16|k8v4]\n"
                 "  velart_gpu replay FILE --tokens N,M [--steps 1,3,7] [--ctx C] [--last L]\n"
                 "  velart_gpu batch FILE --prompts \"N,M|N,M\" --max-new K [--last L] [--ctx C]\n"
                 "                    [--arena] [--arena-mib M] [--kv f16|k8v4] [--pp2]\n"
                 "                    [--prefix-cache [--ckpt-stride N]] [--prompts-file PATH]\n"
                 "  tokens: prompt token ids; sampling: argmax (temp=0)\n");
}

bool parse_tokens(const char* list, std::vector<int>& out) {
    while (*list) {
        char* endp = nullptr;
        const long v = std::strtol(list, &endp, 10);
        if (endp == list || v < 0) return false;
        out.push_back(static_cast<int>(v));
        list = *endp == ',' ? endp + 1 : endp;
    }
    return !out.empty();
}

// "1,2|3,4,5" -> два промпта.
bool parse_prompts(const char* text, std::vector<std::vector<int>>& out) {
    std::string all = text;
    size_t at = 0;
    while (at <= all.size()) {
        const size_t bar = all.find('|', at);
        const std::string part = all.substr(at, bar == std::string::npos ? std::string::npos
                                                                         : bar - at);
        std::vector<int> pr;
        if (!parse_tokens(part.c_str(), pr)) return false;
        out.push_back(std::move(pr));
        if (bar == std::string::npos) break;
        at = bar + 1;
    }
    return !out.empty();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        usage();
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd != "generate" && cmd != "batch" && cmd != "replay") {
        usage();
        return 2;
    }
    const bool batch = cmd == "batch";
    const bool replay = cmd == "replay";
    std::vector<uint32_t> steps{1, 3, 7};
    const char* file = nullptr;
    GpuGenerateParams gp;
    GpuBatchParams bp;
    for (int k = 2; k < argc; ++k) {
        const std::string f = argv[k];
        if ((f == "--token" || f == "--tokens") && k + 1 < argc) {
            if (!parse_tokens(argv[++k], gp.prompt)) {
                usage();
                return 2;
            }
        } else if (f == "--prompts" && k + 1 < argc) {
            if (!parse_prompts(argv[++k], bp.prompts)) {
                usage();
                return 2;
            }
        } else if (f == "--max-new" && k + 1 < argc) {
            const char* v = argv[++k];
            gp.max_new = std::atoi(v);
            bp.max_new = gp.max_new;
            bp.max_new_per.clear();
            // batch: "16,32,128" - свои длины слотов, для смешанной нагрузки.
            if (batch && std::strchr(v, ',')) {
                const char* q = v;
                int mx = 0;
                while (*q) {
                    char* end = nullptr;
                    const long n = std::strtol(q, &end, 10);
                    if (end == q || n < 1) {
                        usage();
                        return 2;
                    }
                    bp.max_new_per.push_back(static_cast<int>(n));
                    mx = std::max(mx, static_cast<int>(n));
                    q = end;
                    if (*q == ',') ++q;
                }
                bp.max_new = mx;
            }
        } else if (f == "--last" && k + 1 < argc) {
            gp.last_layer = std::atoi(argv[++k]);
            bp.last_layer = gp.last_layer;
        } else if (f == "--max-batch" && k + 1 < argc) {
            if (!batch) {
                usage();
                return 2;
            }
            bp.max_batch = static_cast<uint32_t>(std::strtoul(argv[++k], nullptr, 10));
        } else if (f == "--ctx" && k + 1 < argc) {
            gp.ctx = static_cast<uint32_t>(std::strtoul(argv[++k], nullptr, 10));
            bp.ctx = gp.ctx;
        } else if (f == "--chunk" && k + 1 < argc) {
            gp.chunk = static_cast<uint32_t>(std::strtoul(argv[++k], nullptr, 10));
        } else if (f == "--arena") {
            gp.arena = true;
            bp.arena = true;
        } else if (f == "--arena-mib" && k + 1 < argc) {
            gp.arena = true;
            gp.arena_mib = static_cast<uint32_t>(std::strtoul(argv[++k], nullptr, 10));
            bp.arena = true;
            bp.arena_mib = gp.arena_mib;
        } else if (f == "--spec" && k + 1 < argc) {
            gp.spec_k = static_cast<uint32_t>(std::strtoul(argv[++k], nullptr, 10));
        } else if (f == "--steps" && k + 1 < argc) {
            steps.clear();
            const char* list = argv[++k];
            while (*list) {
                char* end = nullptr;
                const unsigned long v = std::strtoul(list, &end, 10);
                if (end == list) break;
                if (v > 0 && v <= 4096) steps.push_back(static_cast<uint32_t>(v));
                list = end;
                if (*list == ',') ++list;
            }
        } else if (f == "--prompts-file" && k + 1 < argc) {
            if (!batch) {
                usage();
                return 2;
            }
            const char* path = argv[++k];
            std::FILE* pf = std::fopen(path, "rb");
            if (!pf) {
                std::fprintf(stderr, "velart_gpu: cannot read prompts file %s\n", path);
                return 2;
            }
            std::string text;
            char buf[1 << 16];
            size_t got = 0;
            while ((got = std::fread(buf, 1, sizeof buf, pf)) > 0) text.append(buf, got);
            std::fclose(pf);
            for (char& c : text) {
                if (c == '\n' || c == '\r') c = '|';
            }
            while (!text.empty() && text.back() == '|') text.pop_back();
            if (!parse_prompts(text.c_str(), bp.prompts)) {
                std::fprintf(stderr, "velart_gpu: bad prompts file %s\n", path);
                return 2;
            }
        } else if (f == "--prefix-cache") {
            if (!batch) {
                usage();
                return 2;
            }
            bp.prefix_cache = true;
            if (bp.ckpt_stride == 0) bp.ckpt_stride = 1024;
        } else if (f == "--ckpt-stride" && k + 1 < argc) {
            if (!batch) {
                usage();
                return 2;
            }
            bp.prefix_cache = true;
            bp.ckpt_stride = static_cast<uint32_t>(std::strtoul(argv[++k], nullptr, 10));
        } else if (f == "--pp2") {
            if (!batch) {
                usage();
                return 2;
            }
            bp.pp2 = true;
        } else if (f == "--kv" && k + 1 < argc) {
            const std::string v = argv[++k];
            if (v == "k8v4") {
                gp.kv_q = true;
                bp.kv_q = true;
            } else if (v != "f16") {
                usage();
                return 2;
            }
        } else if (!file && !f.empty() && f[0] != '-') {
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
    if (batch) return gpu_generate_batch(file, bp, stdout);
    if (replay) {
        if (gp.prompt.empty() || steps.empty()) {
            usage();
            return 2;
        }
        return gpu_replay(file, gp, steps, stdout);
    }
    if (gp.prompt.empty()) {
        usage();
        return 2;
    }
    return gpu_generate(file, gp, stdout);
}

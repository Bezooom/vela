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
                 "  velart_gpu generate FILE --tokens N,M [--max-new K] [--last L] [--ctx C]\n"
                 "                    [--chunk N] [--arena] [--arena-mib M] [--kv f16|k8v4]\n"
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        usage();
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd != "generate") {
        usage();
        return 2;
    }
    const char* file = nullptr;
    GpuGenerateParams gp;
    for (int k = 2; k < argc; ++k) {
        const std::string f = argv[k];
        if ((f == "--token" || f == "--tokens") && k + 1 < argc) {
            if (!parse_tokens(argv[++k], gp.prompt)) {
                usage();
                return 2;
            }
        } else if (f == "--max-new" && k + 1 < argc) {
            gp.max_new = std::atoi(argv[++k]);
        } else if (f == "--last" && k + 1 < argc) {
            gp.last_layer = std::atoi(argv[++k]);
        } else if (f == "--ctx" && k + 1 < argc) {
            gp.ctx = static_cast<uint32_t>(std::strtoul(argv[++k], nullptr, 10));
        } else if (f == "--chunk" && k + 1 < argc) {
            gp.chunk = static_cast<uint32_t>(std::strtoul(argv[++k], nullptr, 10));
        } else if (f == "--arena") {
            gp.arena = true;
        } else if (f == "--arena-mib" && k + 1 < argc) {
            gp.arena = true;
            gp.arena_mib = static_cast<uint32_t>(std::strtoul(argv[++k], nullptr, 10));
        } else if (f == "--kv" && k + 1 < argc) {
            const std::string v = argv[++k];
            if (v == "k8v4") {
                gp.kv_q = true;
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
    if (!file || gp.prompt.empty()) {
        usage();
        return 2;
    }
    return gpu_generate(file, gp, stdout);
}

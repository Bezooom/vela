// M4c: резидентная GPU-сессия Bonsai. Оркестрация слоёв повторяет проверенный
// tests/test_stack_gpu.cpp, но веса и состояние выделяются один раз на сессию.
#include <rt/gpu_session.hpp>

#include <rt/attn_cuda.hpp>
#include <rt/ffn_cuda.hpp>
#include <rt/gpu_arena.hpp>
#include <rt/gguf.hpp>
#include <rt/hadamard.hpp>
#include <rt/matvec_ptq1_cuda.hpp>
#include <rt/ptq1.hpp>
#include <rt/ssm_cuda.hpp>
#include <rt/stream.hpp>
#include <vela/uring.hpp>

#include <cuda.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vela::rt {
namespace {

// Срез 2b: чанк prefill. Размер выбран по регистрам аккумуляторов GEMM-ядра (8 токенов).
constexpr uint32_t kChunk = 32;
constexpr uint32_t kTileWidth = 16;
// Срез 7: split-K decode. До порога одноблочное ядро дешевле; дальше полосы.
constexpr uint32_t kSplitWays = 64;
// Prefill tile: 16 полос быстрее 8 на длинном контексте (3,35 против 3,93 мс).
constexpr uint32_t kTileSplits = 32;
constexpr uint32_t kSplitMinPos = 1024;

std::string tn(int il, const char* s) {
    char b[96];
    std::snprintf(b, sizeof b, "blk.%d.%s", il, s);
    return b;
}

class DevPool {
public:
    ~DevPool() {
        for (void* p : ptrs_) {
            if (p) cudaFree(p);
        }
    }
    template <class T>
    T* alloc(size_t n) {
        if (n == 0) n = 1;  // префикс без attention-слоёв не должен падать на пустом буфере
        T* p = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)) != cudaSuccess) return nullptr;
        ptrs_.push_back(p);
        return p;
    }

private:
    std::vector<void*> ptrs_;
};

struct Layer {
    bool attn = false;
    uint32_t hidden = 0;
    uint32_t ffn = 0;

    uint8_t* fgt = nullptr;
    uint8_t* fup = nullptr;
    uint8_t* fdn = nullptr;
    float* an = nullptr;
    float* pn = nullptr;
    float* sh = nullptr;
    float* sf = nullptr;

    // SSM-слой.
    uint8_t* wqkv = nullptr;
    uint8_t* wg = nullptr;
    uint8_t* wo_ssm = nullptr;
    float* cw = nullptr;
    float* wa = nullptr;
    float* wb = nullptr;
    float* da = nullptr;
    float* dt = nullptr;
    float* gn = nullptr;
    float* si = nullptr;
    uint32_t conv_out = 0;
    uint32_t inner = 0;
    uint32_t s = 0;
    uint32_t hv = 0;
    uint32_t hk = 0;

    // Attention-слой.
    uint8_t* wq = nullptr;
    uint8_t* wk = nullptr;
    uint8_t* wv = nullptr;
    uint8_t* wo_attn = nullptr;
    float* qn = nullptr;
    float* kn = nullptr;
    float* so = nullptr;
    uint32_t q_out = 0;
    uint32_t kv_out = 0;
    uint32_t head = 0;
    uint32_t n_head = 0;
    uint32_t n_kv = 0;
    uint32_t n_rot = 64;

    // Состояние.
    float* state = nullptr;
    float* hist = nullptr;
    uint16_t* kc = nullptr;
    uint16_t* vc = nullptr;
    uint8_t* kvq = nullptr;      // K8/V4: int8-ключи + int4-значения
    uint32_t kv_stride = 0;

    // Срез 5: геометрия состояния на одну последовательность. Батч лежит подряд:
    // f16 [b][kc][vc], q [b][cache], SSM [b][state][hist].
    size_t kv_elems = 0;      // f16: элементов kc на последовательность
    size_t kvq_bytes = 0;     // K8/V4: байт кэша на последовательность
    size_t state_floats = 0;  // SSM: float состояния на последовательность
    size_t hist_floats = 0;   // SSM: float истории свёртки на последовательность
};

struct KvShare {
    CUmemGenericAllocationHandle handle{};
    size_t offset = 0;
    size_t bytes = 0;
};

// Срез 6, шаг 2: KV одного attention-слоя на VMM. VA последовательности -
// [общий префикс][свой суффикс]. Длина префикса - длина найденного чекпойнта,
// поэтому пара KV одного агента может быть разной длины в разных прогонах;
// физика префикса - отдельная аллокация чекпойнта, созданная при его снятии.
struct KvSeg {
    CUmemGenericAllocationHandle hk{};
    CUmemGenericAllocationHandle hv{};
    size_t bytes = 0;      // размер mapping для каждого из k/v
    bool mapped = false;
    bool foreign = false;  // физика чекпойнта: не освобождать
};
struct KvVmm {
    CUdeviceptr va_k = 0;
    CUdeviceptr va_v = 0;
    size_t stride = 0;  // байт на последовательность (ctx * row)
    std::vector<KvSeg> pre;   // префикс по последовательностям
    std::vector<KvSeg> post;  // свой суффикс по последовательностям
};

struct Session {
    int prof_cat = 0;
    bool prof_pool_ready = false;
    bool prof_failed = false;
    uint32_t prof_n = 0;
    double prof_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double prof_total = 0.0;
    std::vector<cudaEvent_t> prof_pool;
    std::vector<int> prof_ev_cat;
    uint32_t active_mask = ~0u;
    ~Session() {
        cudaSetDevice(device);  // PP=2: два сеанса на разных картах, освобождать на своей
        if (graph) cudaGraphExecDestroy(graph);
        if (graph_split) cudaGraphExecDestroy(graph_split);
        if (batch_graph) cudaGraphExecDestroy(batch_graph);
        for (cudaGraphExec_t& g : group_graph) {
            if (g) cudaGraphExecDestroy(g);
        }
        for (cudaGraphExec_t& g : chunk_graph) {
            if (g) cudaGraphExecDestroy(g);
        }
        for (KvVmm& m : kv_vmm) {
            const uint32_t n = static_cast<uint32_t>(m.post.size());
            for (uint32_t b = 0; b < n; ++b) {
                const bool two = m.va_v != 0;
                const CUdeviceptr b_k = m.va_k + static_cast<size_t>(b) * m.stride;
                const CUdeviceptr b_v = m.va_v + static_cast<size_t>(b) * m.stride;
                if (m.pre[b].mapped) {
                    cuMemUnmap(b_k, m.pre[b].bytes);
                    if (two) cuMemUnmap(b_v, m.pre[b].bytes);
                    if (!m.pre[b].foreign) {
                        if (m.pre[b].hk) cuMemRelease(m.pre[b].hk);
                        if (two && m.pre[b].hv) cuMemRelease(m.pre[b].hv);
                    }
                }
                if (m.post[b].mapped) {
                    cuMemUnmap(b_k + m.pre[b].bytes, m.post[b].bytes);
                    if (two) cuMemUnmap(b_v + m.pre[b].bytes, m.post[b].bytes);
                    if (m.post[b].hk) cuMemRelease(m.post[b].hk);
                    if (two && m.post[b].hv) cuMemRelease(m.post[b].hv);
                }
            }
            if (m.va_k) cuMemAddressFree(m.va_k, m.stride * n);
            if (m.va_v) cuMemAddressFree(m.va_v, m.stride * n);
        }
        if (ev_ready) cudaEventDestroy(ev_ready);
        if (ev_done) cudaEventDestroy(ev_done);
        if (aux) cudaStreamDestroy(aux);
        if (stream) cudaStreamDestroy(stream);
        if (arena_host) cudaFreeHost(arena_host);
    }
    GgufFile g;
    HadamardMeta hm;
    std::string err;
    DevPool dev;
    int device = 0;        // карта сеанса; dtor выставляет её до cudaFree
    uint32_t n_layer = 0;  // всего слоёв в файле

    // Единый поток шага: ядра, копии и захваченный граф живут в нём.
    cudaStream_t stream = nullptr;
    cudaStream_t aux = nullptr;      // Срез 5: независимые GEMM слоя параллельно
    cudaEvent_t ev_ready = nullptr;  // main -> aux
    cudaEvent_t ev_done = nullptr;   // aux -> main
    uint32_t* d_pos = nullptr;
    cudaGraphExec_t graph = nullptr;
    // Срез 7: второй граф шага для длинного контекста (split-K attention).
    cudaGraphExec_t graph_split = nullptr;
    cudaGraphExec_t batch_graph = nullptr;  // Срез 5: слой-стек батча, replay на шаг
    cudaGraphExec_t group_graph[2] = {nullptr, nullptr};  // PP=2: половина стека на группу
    // Срез 7: чанк-проверка спекуляции в графе, по длине 1..kChunk.
    cudaGraphExec_t chunk_graph[kChunk + 1] = {};
    float* chunk_hidden[kChunk + 1] = {};
    uint32_t* d_chunk_pos = nullptr;
    uint32_t host_chunk_pos[kChunk] = {};

    uint32_t hidden = 0;
    uint32_t vocab = 0;
    uint32_t context = 0;
    float eps = 1e-6f;
    float rope_base = 1e7f;
    const GgufTensor* emb = nullptr;
    std::vector<Layer> layers;
    std::vector<float> host_emb;

    // Голова модели.
    float* d_on = nullptr;
    uint8_t* d_ow = nullptr;
    float* d_sh = nullptr;
    float* d_logits = nullptr;
    std::vector<float> host_logits;

    // Общие буферы шага.
    float* d_x = nullptr;
    float* d_out = nullptr;
    float* d_attn = nullptr;
    float* d_res = nullptr;
    float* d_linear = nullptr;
    float* d_post = nullptr;
    float* d_qg = nullptr;
    float* d_kbuf = nullptr;
    float* d_vbuf = nullptr;
    float* d_qh = nullptr;
    float* d_gate = nullptr;
    float* d_obuf = nullptr;
    float* d_qkv = nullptr;
    float* d_sil = nullptr;
    float* d_decay = nullptr;
    float* d_beta = nullptr;
    float* d_y = nullptr;
    float* d_z = nullptr;
    float* d_fout = nullptr;
    float* d_g = nullptr;
    float* d_u = nullptr;
    float* d_sw = nullptr;
    float* d_down = nullptr;
    float* d_scores = nullptr;
    // Срез 7: частичные буферы split-K (только f16 KV); scores общий с decode.
    float* d_split_num = nullptr;
    float* d_split_max = nullptr;
    float* d_split_sum = nullptr;
    uint32_t host_pos = 0;        // позиция шага на хосте: выбор сплита до запуска
    bool split_force = false;     // захват split-графа
    bool split_enabled = true;    // VELA_SPLIT=0 выключает для A/B
    bool tile_enabled = true;     // VELA_TILE=0 выключает tiled prefill для A/B
    float* d_tile_num = nullptr;  // [8 split][8 query][head][head_dim]
    float* d_tile_max = nullptr;
    float* d_tile_sum = nullptr;
    float* d_tile_sc = nullptr;
    bool prefill_tile = false;    // true только на prefill-чанках, не на проверке спеков
    int8_t* d_aq = nullptr;
    float* d_ad = nullptr;

    // Чанк prefill: активации и выходы token-major, до kChunk токенов.
    uint32_t act_pad = 0;  // max_act, округлённый до 32
    float* d_x8 = nullptr;
    float* d_o8 = nullptr;
    float* d_post8 = nullptr;  // нормализованные активации токенов батча
    float* d_inv8 = nullptr;   // инverse RMS на токен для fused norm+fold
    float* d_p8 = nullptr;
    float* d_r8 = nullptr;
    float* d_s8 = nullptr;
    float* d_g8 = nullptr;
    float* d_u8 = nullptr;
    float* d_dn8 = nullptr;
    float* d_dec8 = nullptr;
    float* d_bet8 = nullptr;
    int8_t* d_aq8 = nullptr;
    float* d_ad8 = nullptr;
    float* d_gpk = nullptr;
    float* d_q8 = nullptr;
    float* d_gate8 = nullptr;
    float* d_obuf8 = nullptr;
    float* d_scores8 = nullptr;

    // Срез 6, шаг 2: KV на VMM. Префикс агента может отображать физические
    // страницы продюсера, суффикс остаётся в собственной физической памяти.
    bool shared_kv = false;
    uint32_t kv_cap_gran = 0;         // позиций на 2-МиБ гранулу
    std::vector<KvVmm> kv_vmm;        // по локальным слоям, заполнены attn
    size_t kv_shared_bytes = 0;  // сколько KV-байт отображено на чужую физику

    // Срез 3: пул 4-МиБ страниц для состояния SSM и KV.
    bool use_arena = false;
    uint32_t arena_mib = 0;
    bool kv_q = false;
    bool streaming = false;  // арена меньше demand: состояния слоёв ездят в pinned RAM
    std::unique_ptr<GpuArena> arena;
    std::vector<int> arena_ssm;
    std::vector<int> arena_kv;
    std::vector<uint32_t> arena_kv_pages;
    std::vector<int> ssm_run;        // id run в арене (streaming)
    std::vector<int> kv_run;         // id run в арене (streaming)
    void* arena_host = nullptr;      // pinned host-зеркало всех run
    size_t arena_host_bytes = 0;

    // Срез 5: батч независимых последовательностей (1..kChunk).
    uint32_t batch = 1;
    uint32_t* d_pos_b = nullptr;   // позиции всех последовательностей шага
    float* d_logits8 = nullptr;    // голова: kChunk строк по vocab
    uint32_t* d_arg8 = nullptr;    // argmax на строку
    std::vector<uint32_t> host_arg;

    std::vector<float> qg, qh, gate;

    uint32_t max_act = 0;
    uint32_t max_q = 0;
    uint32_t max_kv = 0;
    uint32_t max_inner = 0;
    uint32_t max_hv = 0;
    uint32_t max_heads = 0;
    uint32_t max_ffn = 0;
    uint32_t n_head_max = 0;
};

bool up_ptq1(Session& s, const GgufTensor& t, uint8_t** out) {
    const uint32_t cols = static_cast<uint32_t>(t.dims[0]);
    const uint32_t rows = static_cast<uint32_t>(t.dims[1]);
    const size_t bytes = static_cast<size_t>(rows) * (cols / kPtq1Group) * kPtq1BlockBytes;
    uint8_t* d = s.dev.alloc<uint8_t>(bytes);
    if (!d || cudaMemcpy(d, s.g.data(t), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    *out = d;
    return true;
}

bool up_f32(Session& s, const GgufTensor& t, size_t n, float** out) {
    float* d = s.dev.alloc<float>(n);
    if (!d || cudaMemcpy(d, s.g.data(t), n * sizeof(float), cudaMemcpyHostToDevice) !=
                  cudaSuccess) {
        return false;
    }
    *out = d;
    return true;
}

bool up_vec(Session& s, const std::vector<float>& v, float** out) {
    float* d = s.dev.alloc<float>(v.size());
    if (!d || cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice) !=
                  cudaSuccess) {
        return false;
    }
    *out = d;
    return true;
}

bool signs(Session& s, uint32_t width, float** out, const char* what) {
    const std::vector<float>* v = s.hm.signs_for(width);
    if (!v) {
        s.err = std::string("signs missing for ") + what;
        return false;
    }
    if (!up_vec(s, *v, out)) {
        s.err = "signs upload failed";
        return false;
    }
    return true;
}

bool load_layer(Session& s, size_t local, int il) {
    Layer& L = s.layers[local];
    L.hidden = s.hidden;
    const GgufTensor* an = s.g.find(tn(il, "attn_norm.weight"));
    const GgufTensor* pn = s.g.find(tn(il, "post_attention_norm.weight"));
    const GgufTensor* fgt = s.g.find(tn(il, "ffn_gate.weight"));
    const GgufTensor* fup = s.g.find(tn(il, "ffn_up.weight"));
    const GgufTensor* fdn = s.g.find(tn(il, "ffn_down.weight"));
    const GgufTensor* wq = s.g.find(tn(il, "attn_q.weight"));
    if (!an || !pn || !fgt || !fup || !fdn) {
        s.err = "common tensors missing at layer " + std::to_string(il);
        return false;
    }
    L.ffn = static_cast<uint32_t>(fgt->dims[1]);
    if (!up_f32(s, *an, s.hidden, &L.an) || !up_f32(s, *pn, s.hidden, &L.pn) ||
        !up_ptq1(s, *fgt, &L.fgt) || !up_ptq1(s, *fup, &L.fup) ||
        !up_ptq1(s, *fdn, &L.fdn) || !signs(s, s.hidden, &L.sh, "hidden") ||
        !signs(s, L.ffn, &L.sf, "ffn")) {
        return false;
    }
    if (wq) {
        L.attn = true;
        const GgufTensor* wk = s.g.find(tn(il, "attn_k.weight"));
        const GgufTensor* wv = s.g.find(tn(il, "attn_v.weight"));
        const GgufTensor* wo = s.g.find(tn(il, "attn_output.weight"));
        const GgufTensor* qn = s.g.find(tn(il, "attn_q_norm.weight"));
        const GgufTensor* kn = s.g.find(tn(il, "attn_k_norm.weight"));
        if (!wk || !wv || !wo || !qn || !kn) {
            s.err = "attention tensors missing at layer " + std::to_string(il);
            return false;
        }
        L.head = static_cast<uint32_t>(qn->dims[0]);
        L.q_out = static_cast<uint32_t>(wq->dims[1]);
        L.kv_out = static_cast<uint32_t>(wk->dims[1]);
        if (L.head == 0 || L.q_out % (2 * L.head) != 0 || L.kv_out % L.head != 0) {
            s.err = "bad head split at layer " + std::to_string(il);
            return false;
        }
        L.n_head = L.q_out / (2 * L.head);
        L.n_kv = L.kv_out / L.head;
        if (const GgufKv* e = s.g.find_kv("qwen35.rope.dimension_count")) {
            L.n_rot = static_cast<uint32_t>(e->u);
        }
        if (L.n_rot > L.head) L.n_rot = L.head;
        if (!up_ptq1(s, *wq, &L.wq) || !up_ptq1(s, *wk, &L.wk) ||
            !up_ptq1(s, *wv, &L.wv) || !up_ptq1(s, *wo, &L.wo_attn) ||
            !up_f32(s, *qn, L.head, &L.qn) || !up_f32(s, *kn, L.head, &L.kn) ||
            !signs(s, L.n_head * L.head, &L.so, "q heads")) {
            return false;
        }
        s.max_q = std::max(s.max_q, L.q_out);
        s.max_kv = std::max(s.max_kv, L.kv_out);
        s.max_heads = std::max(s.max_heads, L.n_head * L.head);
        s.n_head_max = std::max(s.n_head_max, L.n_head);
    } else {
        const GgufTensor* wqkv = s.g.find(tn(il, "attn_qkv.weight"));
        const GgufTensor* cw = s.g.find(tn(il, "ssm_conv1d.weight"));
        const GgufTensor* wa = s.g.find(tn(il, "ssm_alpha.weight"));
        const GgufTensor* wb = s.g.find(tn(il, "ssm_beta.weight"));
        const GgufTensor* da = s.g.find(tn(il, "ssm_a"));
        const GgufTensor* dt = s.g.find(tn(il, "ssm_dt.bias"));
        const GgufTensor* gn = s.g.find(tn(il, "ssm_norm.weight"));
        const GgufTensor* wg = s.g.find(tn(il, "attn_gate.weight"));
        const GgufTensor* wo = s.g.find(tn(il, "ssm_out.weight"));
        if (!wqkv || !cw || !wa || !wb || !da || !dt || !gn || !wg || !wo) {
            s.err = "ssm tensors missing at layer " + std::to_string(il);
            return false;
        }
        L.conv_out = static_cast<uint32_t>(wqkv->dims[1]);
        L.inner = static_cast<uint32_t>(wo->dims[0]);
        L.s = static_cast<uint32_t>(gn->dims[0]);
        L.hv = static_cast<uint32_t>(wa->dims[1]);
        L.hk = (L.conv_out - L.inner) / (2 * L.s);
        if (!up_ptq1(s, *wqkv, &L.wqkv) || !up_ptq1(s, *wg, &L.wg) ||
            !up_ptq1(s, *wo, &L.wo_ssm) || !up_f32(s, *cw, 4ull * L.conv_out, &L.cw) ||
            !up_f32(s, *wa, static_cast<size_t>(L.hv) * s.hidden, &L.wa) ||
            !up_f32(s, *wb, static_cast<size_t>(L.hv) * s.hidden, &L.wb) ||
            !up_f32(s, *da, L.hv, &L.da) || !up_f32(s, *dt, L.hv, &L.dt) ||
            !up_f32(s, *gn, L.s, &L.gn) ||
            !signs(s, L.inner, &L.si, "ssm inner")) {
            return false;
        }
        s.max_q = std::max(s.max_q, L.conv_out);
        s.max_inner = std::max(s.max_inner, L.inner);
        s.max_hv = std::max(s.max_hv, L.hv);
    }
    s.max_ffn = std::max(s.max_ffn, L.ffn);
    s.max_act = std::max({s.max_act, s.hidden, L.ffn, L.conv_out, L.inner, L.q_out, L.kv_out,
                          L.n_head * L.head});
    return true;
}

bool load_model(Session& s, const char* path, int first_layer, int last_layer, bool need_head) {
    if (cudaSetDevice(s.device) != cudaSuccess) {
        s.err = "device select failed";
        return false;
    }
    if (!s.g.open(path, s.err) || !parse_hadamard(s.g, s.hm, s.err)) return false;
    const GgufTensor* emb = s.g.find("token_embd.weight");
    const GgufTensor* on = s.g.find("output_norm.weight");
    const GgufTensor* ow = s.g.find("output.weight");
    if (!emb || !on || !ow) {
        s.err = "model tensors missing";
        return false;
    }
    s.hidden = static_cast<uint32_t>(emb->dims[0]);
    s.vocab = static_cast<uint32_t>(ow->dims[1]);
    s.emb = emb;
    uint32_t n_layer = 64;
    if (const GgufKv* e = s.g.find_kv("qwen35.block_count")) {
        n_layer = static_cast<uint32_t>(e->u);
    }
    s.n_layer = n_layer;
    if (const GgufKv* e = s.g.find_kv("qwen35.attention.layer_norm_rms_epsilon")) {
        if (e->kind == GgufKv::Kind::Float) s.eps = static_cast<float>(e->f);
    }
    if (const GgufKv* e = s.g.find_kv("qwen35.rope.freq_base")) {
        s.rope_base = static_cast<float>(e->f);
    }
    const int nl = static_cast<int>(n_layer);
    const int first = std::max(0, std::min(first_layer, nl - 1));
    const int last = last_layer < 0 ? nl - 1 : std::min(last_layer, nl - 1);
    if (last < 0 || first > last) {
        s.err = "empty layer stack";
        return false;
    }
    s.layers.clear();
    s.layers.reserve(static_cast<size_t>(last - first + 1));
    for (int il = first; il <= last; ++il) {
        s.layers.emplace_back();
        if (!load_layer(s, s.layers.size() - 1, il)) return false;
    }
    if (need_head &&
        (!up_f32(s, *on, s.hidden, &s.d_on) || !up_ptq1(s, *ow, &s.d_ow) ||
         !signs(s, s.hidden, &s.d_sh, "head hidden") ||
         !(s.d_logits = s.dev.alloc<float>(s.vocab)))) {
        if (s.err.empty()) s.err = "head upload failed";
        return false;
    }
    s.host_emb.assign(s.hidden, 0.0f);
    s.host_logits.assign(s.vocab, 0.0f);
    s.qg.assign(s.max_q, 0.0f);
    s.qh.assign(s.max_heads, 0.0f);
    s.gate.assign(s.max_heads, 0.0f);
    return true;
}

// --- Срез 6, шаг 2: VMM. ------------------------------------------------
bool vmm_probe(size_t* gran) {
    static size_t cached = 0;
    if (cached) {
        *gran = cached;
        return true;
    }
    if (cuInit(0) != CUDA_SUCCESS) return false;
    cudaFree(nullptr);  // инициализировать runtime-контекст
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    if (cuMemGetAllocationGranularity(gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
        CUDA_SUCCESS) {
        return false;
    }
    cached = *gran;
    return true;
}

bool vmm_reserve(size_t bytes, CUdeviceptr* va) {
    size_t gran = 0;
    if (!vmm_probe(&gran) || bytes == 0 || bytes % gran != 0) return false;
    return cuMemAddressReserve(va, bytes, 0, 0, 0) == CUDA_SUCCESS;
}

void vmm_access(CUdeviceptr va, size_t bytes, int device) {
    CUmemAccessDesc desc{};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device;
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cuMemSetAccess(va, bytes, &desc, 1);
}

// Каждая mapping ровно по размеру физической аллокации: драйвер не разрешает
// ни частичный unmap, ни map куска handle. Поэтому префикс страйда и суффикс -
// отдельные аллокации на каждую последовательность.
bool vmm_map_new(CUdeviceptr at, size_t bytes, CUmemGenericAllocationHandle* h, int device) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    if (cuMemCreate(h, bytes, &prop, 0) != CUDA_SUCCESS) return false;
    if (cuMemMap(at, bytes, 0, *h, 0) != CUDA_SUCCESS) {
        cuMemRelease(*h);
        *h = {};
        return false;
    }
    vmm_access(at, bytes, device);
    return true;
}

// K8/V4 упаковка на токен 8 + head + (head+1)/2 байт; чтобы префикс страницы был
// непрерывен, stride округляется вверх до степени двойки, делящей гранулу.
bool kvq_pad_stride(const Layer& L, size_t gran, uint32_t* out) {
    const uint32_t need = 8u + L.head + (L.head + 1u) / 2u;
    uint32_t st = 1u;
    while (st < need) st <<= 1;
    while (st <= 4096u) {
        if (gran % (static_cast<size_t>(L.n_kv) * st) == 0) {
            *out = st;
            return true;
        }
        st <<= 1;
    }
    return false;
}

bool vmm_map_handle(CUdeviceptr at, size_t bytes, CUmemGenericAllocationHandle h, int device) {
    if (cuMemMap(at, bytes, 0, h, 0) != CUDA_SUCCESS) return false;
    vmm_access(at, bytes, device);
    return true;
}

// Текущая карта и поток сеанса: после переключения на другую половину PP=2
// все rt_* обёртки должны писать в поток этой половины.
bool activate(Session& s) {
    if (cudaSetDevice(s.device) != cudaSuccess) {
        s.err = "cudaSetDevice failed";
        return false;
    }
    if (s.stream) rt_set_stream(s.stream);
    return true;
}

// Слоёв в файле без загрузки весов: PP=2 режет стек до load_model.
bool model_layer_count(const char* path, uint32_t* n_layer, std::string* err) {
    GgufFile g;
    if (!g.open(path, *err)) return false;
    uint32_t n = 64;
    if (const GgufKv* e = g.find_kv("qwen35.block_count")) n = static_cast<uint32_t>(e->u);
    *n_layer = n;
    return true;
}
bool alloc_state(Session& s, uint32_t ctx) {
    if (!activate(s)) return false;
    if (s.use_arena) {
        size_t free_mem = 0, total_mem = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess) {
            s.err = "arena: cudaMemGetInfo failed";
            return false;
        }
        const uint64_t reserve = 1ull << 30;
        const uint64_t headroom = 1ull << 30;  // запас авто-режима поверх demand
        const uint32_t B = s.batch ? s.batch : 1;
        uint64_t demand = 0;
        uint64_t max_run = 0;
        for (const Layer& L : s.layers) {
            uint64_t need = 0;
            if (L.attn) {
                if (s.shared_kv) continue;  // KV на VMM, вне арены
                if (s.kv_q) {
                    const uint32_t stride = 8 + L.head + (L.head + 1) / 2;
                    need = static_cast<uint64_t>(L.n_kv) * ctx * stride;
                } else {
                    need = 2ull * L.n_kv * ctx * L.head * sizeof(uint16_t);
                }
            } else {
                need = static_cast<uint64_t>(L.hv) * L.s * L.s * sizeof(float) +
                       3ull * L.conv_out * sizeof(float);
            }
            const uint64_t rounded =
                (need + GpuArena::kPageBytes - 1) / GpuArena::kPageBytes * GpuArena::kPageBytes;
            demand += rounded * B;
            const uint64_t run_bytes = rounded * B;
            if (run_bytes > max_run) max_run = run_bytes;
        }
        if (free_mem <= reserve || free_mem - reserve < max_run) {
            s.err = "arena: free VRAM below one layer run + 1 GiB reserve";
            return false;
        }
        const uint64_t avail = free_mem - reserve;
        // Без --arena-mib режим резидентный: demand + 1 ГиБ, но не больше free − 1 ГиБ.
        // С --arena-mib меньше demand включается вытеснение: run слоёв ездят в pinned RAM.
        const uint64_t want =
            s.arena_mib ? static_cast<uint64_t>(s.arena_mib) << 20 : demand + headroom;
        uint64_t bytes = avail < want ? avail : want;
        bytes &= ~static_cast<uint64_t>(GpuArena::kPageBytes - 1);
        s.streaming = bytes < demand;
        if (s.streaming && bytes < max_run) {
            s.err = "arena: budget " + std::to_string(bytes >> 20) +
                    " MiB below one layer run " + std::to_string(max_run >> 20) + " MiB";
            return false;
        }
        s.arena = std::make_unique<GpuArena>();
        if (!s.arena->init(bytes)) {
            s.err = "arena: cudaMalloc failed";
            return false;
        }
        if (s.streaming) {
            const uint64_t host_cap = 8ull << 30;  // не пиновать десятки ГиБ (PITFALLS)
            if (demand > host_cap) {
                s.err = "arena: state " + std::to_string(demand >> 20) +
                        " MiB above pinned mirror cap 8192 MiB";
                return false;
            }
            void* h = nullptr;
            if (cudaMallocHost(&h, static_cast<size_t>(demand)) != cudaSuccess) {
                s.err = "arena: cudaMallocHost for pinned mirror failed";
                return false;
            }
            std::memset(h, 0, static_cast<size_t>(demand));
            s.arena_host = h;
            s.arena_host_bytes = static_cast<size_t>(demand);
            if (!s.arena->enable_eviction(h, demand)) {
                s.err = "arena: eviction mirror setup failed";
                return false;
            }
        }
        std::fprintf(stderr,
                     "velart_gpu arena mode=%s dev=%d free_mib=%zu demand_mib=%llu reserve_mib=1024 "
                     "arena_mib=%llu pages=%u\n",
                     s.streaming ? "streaming" : "resident", s.device, free_mem >> 20,
                     static_cast<unsigned long long>(demand >> 20),
                     static_cast<unsigned long long>(s.arena->bytes() >> 20),
                     s.arena->pages());
        s.arena_ssm.assign(s.layers.size(), -1);
        s.arena_kv.assign(s.layers.size(), -1);
        s.arena_kv_pages.assign(s.layers.size(), 0);
        s.ssm_run.assign(s.layers.size(), -1);
        s.kv_run.assign(s.layers.size(), -1);
    }
    uint32_t host_cursor = 0;  // страница зеркала для следующего run
    const uint32_t B = s.batch ? s.batch : 1;
    if (s.shared_kv) s.kv_vmm.assign(s.layers.size(), KvVmm{});
    for (size_t i = 0; i < s.layers.size(); ++i) {
        Layer& L = s.layers[i];
        if (L.attn) {
            if (s.shared_kv) {
                size_t gran = 0;
                if (!vmm_probe(&gran)) {
                    s.err = "shared kv: vmm probe failed";
                    return false;
                }
                if (s.kv_q) {
                    uint32_t st = 0;
                    if (!kvq_pad_stride(L, gran, &st)) {
                        s.err = "shared kv: kvq stride is not granule-friendly";
                        return false;
                    }
                    L.kv_stride = st;
                    L.kvq_bytes = static_cast<size_t>(ctx) * L.n_kv * st;
                }
                const size_t row = s.kv_q ? static_cast<size_t>(L.n_kv) * L.kv_stride
                                          : static_cast<size_t>(L.n_kv) * L.head * sizeof(uint16_t);
                KvVmm m;
                m.stride = static_cast<size_t>(ctx) * row;
                const size_t va_bytes = static_cast<size_t>(B) * m.stride;
                if (!vmm_reserve(va_bytes, &m.va_k) ||
                    (!s.kv_q && !vmm_reserve(va_bytes, &m.va_v))) {
                    s.err = "shared kv: vmm reserve failed";
                    return false;
                }
                // Физика не выделяется: промах даёт свою whole-аллокацию,
                // попадание - чужой префикс и маленький суффикс.
                m.pre.resize(B);
                m.post.resize(B);
                if (s.kv_q) {
                    L.kvq = reinterpret_cast<uint8_t*>(m.va_k);
                } else {
                    L.kc = reinterpret_cast<uint16_t*>(m.va_k);
                    L.vc = reinterpret_cast<uint16_t*>(m.va_v);
                    L.kv_elems = static_cast<size_t>(ctx) * L.n_kv * L.head;
                }
                s.kv_vmm[i] = m;
                continue;
            }
            size_t n = 0;          // элементов kc на одну последовательность
            uint64_t per_seq = 0;  // байт состояния на одну последовательность
            if (s.kv_q) {
                L.kv_stride = 8 + L.head + (L.head + 1) / 2;
                per_seq = static_cast<uint64_t>(L.n_kv) * ctx * L.kv_stride;
                L.kvq_bytes = static_cast<size_t>(per_seq);
            } else {
                n = static_cast<size_t>(L.n_kv) * ctx * L.head;
                per_seq = 2ull * n * sizeof(uint16_t);
                L.kv_elems = n;
            }
            const uint64_t bytes = per_seq * B;
            const uint32_t pages = static_cast<uint32_t>(
                (bytes + GpuArena::kPageBytes - 1) / GpuArena::kPageBytes);
            if (s.streaming) {
                const int run = s.arena->add_run(static_cast<uint32_t>(2 * i), pages, host_cursor);
                if (run < 0) {
                    s.err = "arena: kv run registration failed";
                    return false;
                }
                s.kv_run[i] = run;
                s.arena_kv_pages[i] = pages;
                host_cursor += pages;
            } else {
                if (s.use_arena) {
                    const int p = s.arena->alloc(pages);
                    if (p < 0) {
                        s.err = "arena: kv pages exhausted";
                        return false;
                    }
                    uint8_t* base = s.arena->page(static_cast<uint32_t>(p));
                    s.arena_kv[i] = p;
                    s.arena_kv_pages[i] = pages;
                    if (s.kv_q) {
                        L.kvq = base;
                    } else {
                        L.kc = reinterpret_cast<uint16_t*>(base);
                        L.vc = reinterpret_cast<uint16_t*>(base + n * B * sizeof(uint16_t));
                    }
                } else if (s.kv_q) {
                    L.kvq = s.dev.alloc<uint8_t>(bytes);
                } else {
                    L.kc = s.dev.alloc<uint16_t>(n * B);
                    L.vc = s.dev.alloc<uint16_t>(n * B);
                }
                if (s.kv_q) {
                    if (!L.kvq || cudaMemset(L.kvq, 0, bytes) != cudaSuccess) {
                        s.err = "kv q allocation failed";
                        return false;
                    }
                } else if (!L.kc || !L.vc || cudaMemset(L.kc, 0, n * 2 * B) != cudaSuccess ||
                           cudaMemset(L.vc, 0, n * 2 * B) != cudaSuccess) {
                    s.err = "kv state allocation failed";
                    return false;
                }
            }
        } else {
            const size_t ns = static_cast<size_t>(L.hv) * L.s * L.s;
            const size_t nh = 3ull * L.conv_out;
            L.state_floats = ns;
            L.hist_floats = nh;
            const uint64_t per_seq = (ns + nh) * sizeof(float);
            const uint64_t bytes = per_seq * B;
            const uint32_t pages = static_cast<uint32_t>(
                (bytes + GpuArena::kPageBytes - 1) / GpuArena::kPageBytes);
            if (s.streaming) {
                const int run =
                    s.arena->add_run(static_cast<uint32_t>(2 * i + 1), pages, host_cursor);
                if (run < 0) {
                    s.err = "arena: ssm run registration failed";
                    return false;
                }
                s.ssm_run[i] = run;
                host_cursor += pages;
            } else {
                if (s.use_arena) {
                    const int p = s.arena->alloc(pages);
                    if (p < 0) {
                        s.err = "arena: ssm pages exhausted";
                        return false;
                    }
                    uint8_t* base = s.arena->page(static_cast<uint32_t>(p));
                    L.state = reinterpret_cast<float*>(base);
                    L.hist = reinterpret_cast<float*>(base + ns * 4);
                    s.arena_ssm[i] = p;
                } else {
                    L.state = s.dev.alloc<float>((ns + nh) * B);
                    L.hist = L.state + ns;
                }
                if (!L.state || !L.hist ||
                    cudaMemset(L.state, 0, (ns + nh) * 4 * B) != cudaSuccess) {
                    s.err = "ssm state allocation failed";
                    return false;
                }
            }
        }
    }
    s.context = ctx;
    const uint32_t act = s.max_act;
    s.d_x = s.dev.alloc<float>(s.hidden);
    s.d_out = s.dev.alloc<float>(s.hidden);
    s.d_attn = s.dev.alloc<float>(s.hidden);
    s.d_res = s.dev.alloc<float>(s.hidden);
    s.d_linear = s.dev.alloc<float>(s.hidden);
    s.d_post = s.dev.alloc<float>(s.hidden);
    s.d_qg = s.dev.alloc<float>(s.max_q);
    s.d_kbuf = s.dev.alloc<float>(s.max_kv);
    s.d_vbuf = s.dev.alloc<float>(s.max_kv);
    s.d_qh = s.dev.alloc<float>(s.max_heads);
    s.d_gate = s.dev.alloc<float>(s.max_heads);
    s.d_obuf = s.dev.alloc<float>(s.max_heads);
    s.d_qkv = s.dev.alloc<float>(s.max_q);
    s.d_sil = s.dev.alloc<float>(s.max_q);
    s.d_decay = s.dev.alloc<float>(s.max_hv);
    s.d_beta = s.dev.alloc<float>(s.max_hv);
    s.d_y = s.dev.alloc<float>(s.max_inner);
    s.d_z = s.dev.alloc<float>(s.max_inner);
    s.d_fout = s.dev.alloc<float>(s.max_inner);
    s.d_g = s.dev.alloc<float>(s.max_ffn);
    s.d_u = s.dev.alloc<float>(s.max_ffn);
    s.d_sw = s.dev.alloc<float>(s.max_ffn);
    s.d_down = s.dev.alloc<float>(s.hidden);
    s.d_scores = s.dev.alloc<float>(static_cast<size_t>(s.n_head_max) * ctx);
    s.d_split_num =
        s.dev.alloc<float>(static_cast<size_t>(kSplitWays) * s.n_head_max * 256);
    s.d_split_max = s.dev.alloc<float>(static_cast<size_t>(kSplitWays) * s.n_head_max);
    s.d_split_sum = s.dev.alloc<float>(static_cast<size_t>(kSplitWays) * s.n_head_max);
    s.d_tile_num = s.dev.alloc<float>(
        static_cast<size_t>(kTileSplits) * kTileWidth * s.n_head_max * 256);
    s.d_tile_max = s.dev.alloc<float>(static_cast<size_t>(kTileSplits) * kTileWidth * s.n_head_max);
    s.d_tile_sum = s.dev.alloc<float>(static_cast<size_t>(kTileSplits) * kTileWidth * s.n_head_max);
    s.d_tile_sc = s.dev.alloc<float>(static_cast<size_t>(kTileSplits) * kTileWidth * s.n_head_max *
                                     (ctx / kTileSplits + 2));
    if (!s.d_split_num || !s.d_split_max || !s.d_split_sum) {
        // Split - ускоряющий путь, не условие корректности; без буферов идём старым ядром.
        s.d_split_num = nullptr;
        s.d_split_max = nullptr;
        s.d_split_sum = nullptr;
        s.split_enabled = false;
    }
    if (!s.d_tile_num || !s.d_tile_max || !s.d_tile_sum || !s.d_tile_sc) {
        s.d_tile_num = nullptr;
        s.d_tile_max = nullptr;
        s.d_tile_sum = nullptr;
        s.d_tile_sc = nullptr;
        s.tile_enabled = false;
    }
    {
        const char* e = std::getenv("VELA_SPLIT");
        if (e && *e == '0') s.split_enabled = false;
        const char* t = std::getenv("VELA_TILE");
        if (t && *t == '0') s.tile_enabled = false;
    }
    s.d_aq = s.dev.alloc<int8_t>(act);
    s.d_ad = s.dev.alloc<float>(act / 32);
    s.act_pad = (act + 31u) & ~31u;
    s.d_x8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.hidden);
    s.d_o8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.hidden);
    s.d_post8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.hidden);
    s.d_inv8 = s.dev.alloc<float>(kChunk);
    s.d_p8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.act_pad);
    s.d_r8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.act_pad);
    s.d_s8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.act_pad);
    s.d_g8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.max_ffn);
    s.d_u8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.max_ffn);
    s.d_dn8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.hidden);
    s.d_dec8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.max_hv);
    s.d_bet8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.max_hv);
    s.d_aq8 = s.dev.alloc<int8_t>(static_cast<size_t>(kChunk) * s.act_pad);
    s.d_ad8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * (s.act_pad / 32));
    s.d_gpk = s.dev.alloc<float>(2ull * 16ull * 8ull * s.act_pad);
    s.d_q8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.max_heads);
    s.d_gate8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.max_heads);
    s.d_obuf8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * std::max(s.max_heads, s.act_pad));
    s.d_scores8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.n_head_max * ctx);
    if (!s.d_x || !s.d_out || !s.d_attn || !s.d_res || !s.d_linear || !s.d_post ||
        !s.d_qg || !s.d_kbuf || !s.d_vbuf || !s.d_qh || !s.d_gate || !s.d_obuf || !s.d_qkv ||
        !s.d_sil || !s.d_decay || !s.d_beta || !s.d_y || !s.d_z ||
        !s.d_fout || !s.d_g || !s.d_u || !s.d_sw || !s.d_down || !s.d_scores || !s.d_aq ||
        !s.d_ad) {
        s.err = "scratch allocation failed";
        return false;
    }
    if (!s.d_x8 || !s.d_o8 || !s.d_post8 || !s.d_inv8 || !s.d_p8 || !s.d_r8 || !s.d_s8 || !s.d_g8 || !s.d_u8 ||
        !s.d_dn8 || !s.d_dec8 || !s.d_bet8 || !s.d_aq8 || !s.d_ad8 || !s.d_q8 ||
        !s.d_gate8 || !s.d_obuf8 || !s.d_scores8) {
        s.err = "chunk scratch allocation failed";
        return false;
    }
    if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess) {
        s.err = "stream creation failed";
        return false;
    }
    if (cudaStreamCreateWithFlags(&s.aux, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&s.ev_ready, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&s.ev_done, cudaEventDisableTiming) != cudaSuccess) {
        s.aux = nullptr;  // без второго потока батч работает, просто медленнее
    }
    rt_set_stream(s.stream);
    if (s.arena) s.arena->set_stream(s.stream);
    if (!(s.d_pos = s.dev.alloc<uint32_t>(1))) {
        s.err = "pos allocation failed";
        return false;
    }
    if (cudaMemcpyAsync(s.d_pos, &s.context, sizeof(uint32_t), cudaMemcpyHostToDevice,
                        s.stream) != cudaSuccess) {
        s.err = "pos init failed";
        return false;
    }
    s.d_pos_b = s.dev.alloc<uint32_t>(kChunk);
    s.d_chunk_pos = s.dev.alloc<uint32_t>(kChunk);
    if (!s.d_chunk_pos) {
        s.err = "chunk pos allocation failed";
        return false;
    }
    s.d_logits8 = s.dev.alloc<float>(static_cast<size_t>(kChunk) * s.vocab);
    s.d_arg8 = s.dev.alloc<uint32_t>(kChunk);
    s.host_arg.assign(kChunk, 0);
    if (!s.d_pos_b || !s.d_logits8 || !s.d_arg8) {
        s.err = "batch scratch allocation failed";
        return false;
    }
    return true;
}

// matvec по уже квантованной активации: одна активация идёт в q/k/v и gate/up.
bool mvq(Session& s, const uint8_t* d_w, uint32_t cols, uint32_t rows, float* d_out) {
    return matvec_ptq1_split4_cuda(d_w, cols, rows, s.d_aq, s.d_ad, d_out);
}

bool copy_dev(float* dst, const float* src, size_t n) {
    return rt_copy_async(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice);
}

// Streaming-арена: перед слоем его run поднимается из pinned RAM, после слоя
// страницы помечаются грязными. Указатели L.* переезжают вместе с run.
bool layer_acquire(Session& s, size_t i) {
    if (!s.streaming) return true;
    Layer& L = s.layers[i];
    if (L.attn) {
        const int run = s.arena->acquire(static_cast<uint32_t>(2 * i));
        if (run < 0) {
            s.err = "arena: kv acquire failed at layer " + std::to_string(i);
            return false;
        }
        s.kv_run[i] = run;
        uint8_t* base = s.arena->run_ptr(run);
        if (s.kv_q) {
            L.kvq = base;
        } else {
            const size_t elems = L.kv_elems * (s.batch ? s.batch : 1);
            L.kc = reinterpret_cast<uint16_t*>(base);
            L.vc = reinterpret_cast<uint16_t*>(base + elems * sizeof(uint16_t));
        }
    } else {
        const int run = s.arena->acquire(static_cast<uint32_t>(2 * i + 1));
        if (run < 0) {
            s.err = "arena: ssm acquire failed at layer " + std::to_string(i);
            return false;
        }
        s.ssm_run[i] = run;
        uint8_t* base = s.arena->run_ptr(run);
        L.state = reinterpret_cast<float*>(base);
        L.hist = reinterpret_cast<float*>(base + L.state_floats * 4);
    }
    return true;
}

// Раскладка KV последовательности: [префикс][суффикс]. При попадании в кэш
// префикс - чужая физика длины чекпойнта, суффикс - своя ровно с этой длины.
void kv_unmap_seq(Session& s, size_t i, uint32_t b) {
    KvVmm& m = s.kv_vmm[i];
    const bool two = m.va_v != 0;
    const CUdeviceptr b_k = m.va_k + static_cast<size_t>(b) * m.stride;
    const CUdeviceptr b_v = m.va_v + static_cast<size_t>(b) * m.stride;
    KvSeg& pr = m.pre[b];
    if (pr.mapped) {
        cuMemUnmap(b_k, pr.bytes);
        if (two) cuMemUnmap(b_v, pr.bytes);
        if (!pr.foreign) {
            if (pr.hk) cuMemRelease(pr.hk);
            if (two && pr.hv) cuMemRelease(pr.hv);
        }
        pr = KvSeg{};
    }
    KvSeg& po = m.post[b];
    if (po.mapped) {
        cuMemUnmap(b_k + pr.bytes, po.bytes);
        if (two) cuMemUnmap(b_v + pr.bytes, po.bytes);
        if (po.hk) cuMemRelease(po.hk);
        if (two && po.hv) cuMemRelease(po.hv);
        po = KvSeg{};
    }
}

// Промах или байтовое восстановление: вся последовательность - своя физика.
bool kv_layout_own(Session& s, size_t i, uint32_t b) {
    KvVmm& m = s.kv_vmm[i];
    kv_unmap_seq(s, i, b);
    const bool two = m.va_v != 0;
    const CUdeviceptr b_k = m.va_k + static_cast<size_t>(b) * m.stride;
    const CUdeviceptr b_v = m.va_v + static_cast<size_t>(b) * m.stride;
    if (!vmm_map_new(b_k, m.stride, &m.post[b].hk, s.device) ||
        (two && !vmm_map_new(b_v, m.stride, &m.post[b].hv, s.device))) {
        s.err = "shared kv: own mapping failed";
        return false;
    }
    m.post[b].bytes = m.stride;
    m.post[b].mapped = true;
    return true;
}

// Попадание: префикс чекпойнта любой выровненной длины + свой суффикс.
bool kv_layout_shared(Session& s, size_t i, uint32_t b, const KvShare& sk, const KvShare& sv,
                      size_t prefix_bytes) {
    KvVmm& m = s.kv_vmm[i];
    kv_unmap_seq(s, i, b);
    const size_t post_bytes = m.stride - prefix_bytes;
    if (post_bytes == 0) return false;
    const bool two = m.va_v != 0;
    const CUdeviceptr b_k = m.va_k + static_cast<size_t>(b) * m.stride;
    const CUdeviceptr b_v = m.va_v + static_cast<size_t>(b) * m.stride;
    if (!vmm_map_handle(b_k, prefix_bytes, sk.handle, s.device) ||
        (two && !vmm_map_handle(b_v, prefix_bytes, sv.handle, s.device))) {
        s.err = "shared kv: prefix mapping failed";
        return false;
    }
    m.pre[b].bytes = prefix_bytes;
    m.pre[b].mapped = true;
    m.pre[b].foreign = true;
    if (!vmm_map_new(b_k + prefix_bytes, post_bytes, &m.post[b].hk, s.device) ||
        (two && !vmm_map_new(b_v + prefix_bytes, post_bytes, &m.post[b].hv, s.device))) {
        s.err = "shared kv: suffix mapping failed";
        return false;
    }
    m.post[b].bytes = post_bytes;
    m.post[b].mapped = true;
    return true;
}

// Чекпойнт: отдельная физика префикса длины pos, чтобы её могли мапить агенты
// с любой выровненной длиной общего префикса.
bool export_prefix(Session& s, size_t i, uint32_t b, uint32_t pos, KvShare* sk, KvShare* sv) {
    Layer& L = s.layers[i];
    KvVmm& m = s.kv_vmm[i];
    const bool two = !s.kv_q;
    const size_t bytes = two
                             ? static_cast<size_t>(pos) * L.n_kv * L.head * sizeof(uint16_t)
                             : static_cast<size_t>(pos) * L.n_kv * L.kv_stride;
    CUdeviceptr scratch_k = 0, scratch_v = 0;
    if (!vmm_reserve(bytes, &scratch_k) || (two && !vmm_reserve(bytes, &scratch_v))) {
        s.err = "ckpt: prefix scratch reserve failed";
        return false;
    }
    CUmemGenericAllocationHandle hk{}, hv{};
    bool ok = vmm_map_new(scratch_k, bytes, &hk, s.device) &&
              (!two || vmm_map_new(scratch_v, bytes, &hv, s.device));
    if (ok) {
        const CUdeviceptr src_k = m.va_k + static_cast<size_t>(b) * m.stride;
        ok = cudaMemcpyAsync(reinterpret_cast<void*>(scratch_k),
                             reinterpret_cast<const void*>(src_k), bytes,
                             cudaMemcpyDeviceToDevice, s.stream) == cudaSuccess;
        if (ok && two) {
            const CUdeviceptr src_v = m.va_v + static_cast<size_t>(b) * m.stride;
            ok = cudaMemcpyAsync(reinterpret_cast<void*>(scratch_v),
                                 reinterpret_cast<const void*>(src_v), bytes,
                                 cudaMemcpyDeviceToDevice, s.stream) == cudaSuccess;
        }
        if (ok && cudaStreamSynchronize(s.stream) != cudaSuccess) ok = false;
        if (!ok) s.err = std::string("ckpt: prefix copy: ") + cudaGetErrorString(cudaGetLastError());
    }
    cuMemUnmap(scratch_k, bytes);
    if (two) cuMemUnmap(scratch_v, bytes);
    cuMemAddressFree(scratch_k, bytes);
    if (two) cuMemAddressFree(scratch_v, bytes);
    if (!ok) {
        if (hk) cuMemRelease(hk);
        if (hv) cuMemRelease(hv);
        s.err = "ckpt: prefix export failed";
        return false;
    }
    *sk = KvShare{hk, 0, bytes};
    *sv = two ? KvShare{hv, 0, bytes} : *sk;
    return true;
}

void layer_dirty(Session& s, size_t i) {
    if (!s.streaming) return;
    s.arena->mark_dirty(s.layers[i].attn ? s.kv_run[i] : s.ssm_run[i]);
}

// Срез 5: адреса состояния последовательности b в общем run слоя.
float* state_of(Layer& L, uint32_t b) {
    return L.state + static_cast<size_t>(b) * (L.state_floats + L.hist_floats);
}
float* hist_of(Layer& L, uint32_t b) {
    return state_of(L, b) + L.state_floats;
}
uint16_t* kc_of(Layer& L, uint32_t b) {
    return L.kc + static_cast<size_t>(b) * L.kv_elems;
}
uint16_t* vc_of(Layer& L, uint32_t b) {
    return L.vc + static_cast<size_t>(b) * L.kv_elems;
}
uint8_t* kvq_of(Layer& L, uint32_t b) {
    return L.kvq + static_cast<size_t>(b) * L.kvq_bytes;
}
// --- Срез 6: prefix cache и чекпойнты GDN-состояния. -------------------------
// Снапшот - точные байты состояния последовательности на границе страйда:
// KV used-позиций на слой внимания + state/hist на SSM-слой. Восстановление
// копирует их в слот агента, поэтому арифметика продолжения совпадает с
// холодным prefill бит-в-бит.
// L2: снапшот лежит в pinned RAM; при переполнении квоты блоб уезжает в файл
// (L3 NVMe) и при попадании читается обратно через pread.
struct CkptBuf {
    uint8_t* p = nullptr;
    size_t n = 0;
    std::string file;  // непустой - данные на NVMe
    CkptBuf() = default;
    CkptBuf(const CkptBuf&) = delete;
    CkptBuf& operator=(const CkptBuf&) = delete;
    CkptBuf(CkptBuf&& o) noexcept : p(o.p), n(o.n), file(std::move(o.file)) {
        o.p = nullptr;
        o.n = 0;
        o.file.clear();
    }
    CkptBuf& operator=(CkptBuf&& o) noexcept {
        if (this != &o) {
            drop();
            p = o.p;
            n = o.n;
            file = std::move(o.file);
            o.p = nullptr;
            o.n = 0;
            o.file.clear();
        }
        return *this;
    }
    ~CkptBuf() { drop(); }
    bool pinned() const { return p != nullptr; }
    uint8_t* data() { return p; }
    const uint8_t* data() const { return p; }
    size_t size() const { return n; }
    void drop() {
        if (p) {
            cudaFreeHost(p);
            p = nullptr;
        }
        if (!file.empty()) {
            ::unlink(file.c_str());
            file.clear();
        }
        n = 0;
    }
};

struct PrefixCkpt {
    uint32_t pos = 0;
    uint32_t hidden = 0;
    bool kv_q = false;
    bool shares = false;  // KV не копируется: префикс агента мапится на физику продюсера
    size_t layers = 0;
    std::vector<KvShare> kv_k;
    std::vector<KvShare> kv_v;
    CkptBuf data;  // SSM (shares) или KV+SSM (копия)
};

bool ckpt_layer_bytes(const Layer& L, uint32_t pos, bool kv_q, size_t* out) {
    if (L.attn) {
        *out = kv_q ? static_cast<size_t>(pos) * L.n_kv * L.kv_stride
                    : 2ull * static_cast<size_t>(pos) * L.n_kv * L.head * sizeof(uint16_t);
    } else {
        *out = (L.state_floats + L.hist_floats) * sizeof(float);
    }
    return true;
}

size_t ckpt_bytes(const Session& s, uint32_t pos) {
    size_t n = 0;
    for (const Layer& L : s.layers) {
        size_t b = 0;
        ckpt_layer_bytes(L, pos, s.kv_q, &b);
        n += b;
    }
    return n;
}

bool copy_to_host(void* dst, const void* src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}
bool copy_to_dev(void* dst, const void* src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}
// KV лежит token-major: (pos * n_kv + h) * head, поэтому первые pos позиций
// последовательности - непрерывный префикс, пригодный и для плоской копии,
// и для страничного шаринга через CUDA VMM.

bool capture_state_bytes(Session& s, uint32_t b, uint32_t pos, PrefixCkpt& c,
                         std::string& err) {
    if (!activate(s)) {
        err = s.err;
        return false;
    }
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) {
        err = "ckpt: stream sync failed";
        return false;
    }
    c.pos = pos;
    c.hidden = s.hidden;
    c.kv_q = s.kv_q;
    c.layers = s.layers.size();
    c.shares = false;
    c.kv_k.clear();
    c.kv_v.clear();
    const size_t total = ckpt_bytes(s, pos);
    if (!c.data.pinned() || c.data.size() != total) {
        c.data.drop();
        if (total && cudaMallocHost(reinterpret_cast<void**>(&c.data.p), total) != cudaSuccess) {
            c.data.p = nullptr;
            err = "ckpt: pinned allocation failed";
            return false;
        }
        c.data.n = total;
    }
    size_t off = 0;
    for (Layer& L : s.layers) {
        size_t n = 0;
        ckpt_layer_bytes(L, pos, s.kv_q, &n);
        if (L.attn) {
            if (s.kv_q) {
                if (!copy_to_host(c.data.data() + off, kvq_of(L, b), n)) {
                    err = "ckpt: kvq download failed";
                    return false;
                }
            } else {
                const size_t k = static_cast<size_t>(pos) * L.n_kv * L.head * sizeof(uint16_t);
                if (!copy_to_host(c.data.data() + off, kc_of(L, b), k) ||
                    !copy_to_host(c.data.data() + off + k, vc_of(L, b), k)) {
                    err = "ckpt: kv download failed";
                    return false;
                }
            }
        } else if (!copy_to_host(c.data.data() + off, state_of(L, b), n)) {
            err = std::string("ckpt: ssm download failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
        off += n;
    }
    return true;
}

bool checkpoint_state(Session& s, uint32_t b, uint32_t pos, PrefixCkpt& c, std::string& err) {
    const bool share = s.shared_kv && s.kv_cap_gran != 0 && pos > 0 && pos < s.context &&
                       pos % s.kv_cap_gran == 0;
    if (!share) return capture_state_bytes(s, b, pos, c, err);
    if (!activate(s)) {
        err = s.err;
        return false;
    }
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) {
        err = "ckpt: stream sync failed";
        return false;
    }
    c.pos = pos;
    c.hidden = s.hidden;
    c.kv_q = s.kv_q;
    c.layers = s.layers.size();
    c.shares = true;
    size_t ssm_bytes = 0;
    for (const Layer& L : s.layers) {
        if (!L.attn) ssm_bytes += (L.state_floats + L.hist_floats) * sizeof(float);
    }
    if (!c.data.pinned() || c.data.size() != ssm_bytes) {
        c.data.drop();
        if (ssm_bytes && cudaMallocHost(reinterpret_cast<void**>(&c.data.p), ssm_bytes) !=
                             cudaSuccess) {
            c.data.p = nullptr;
            err = "ckpt: ssm pinned allocation failed";
            return false;
        }
        c.data.n = ssm_bytes;
    }
    size_t off = 0;
    for (size_t i = 0; i < s.layers.size(); ++i) {
        Layer& L = s.layers[i];
        if (L.attn) {
            KvShare sk, sv;
            if (!export_prefix(s, i, b, pos, &sk, &sv)) {
                err = s.err;
                return false;
            }
            c.kv_k.push_back(sk);
            c.kv_v.push_back(sv);
            continue;
        }
        const size_t n = (L.state_floats + L.hist_floats) * sizeof(float);
        if (!copy_to_host(c.data.data() + off, state_of(L, b), n)) {
            err = std::string("ckpt: ssm download failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
        off += n;
    }
    return true;
}

bool restore_state(Session& s, uint32_t b, const PrefixCkpt& c, std::string& err) {
    if (!activate(s)) {
        err = s.err;
        return false;
    }
    if (c.hidden != s.hidden || c.kv_q != s.kv_q || c.layers != s.layers.size()) {
        err = "ckpt: geometry mismatch";
        return false;
    }
    if (!c.shares && c.data.size() != ckpt_bytes(s, c.pos)) {
        err = "ckpt: size mismatch";
        return false;
    }
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) {
        err = "ckpt: stream sync failed";
        return false;
    }
    if (!c.shares && s.shared_kv) {
        for (size_t i = 0; i < s.layers.size(); ++i) {
            if (!s.layers[i].attn) continue;
            if (!kv_layout_own(s, i, b)) {
                err = s.err;
                return false;
            }
        }
    }
    if (c.shares) {
        if (!s.shared_kv || c.kv_k.size() != c.kv_v.size()) {
            err = "ckpt: shared kv unavailable";
            return false;
        }
        size_t ssm_bytes = 0;
        for (const Layer& L : s.layers) {
            if (!L.attn) ssm_bytes += (L.state_floats + L.hist_floats) * sizeof(float);
        }
        if (c.data.size() != ssm_bytes) {
            err = "ckpt: ssm size mismatch";
            return false;
        }
        size_t off = 0;
        size_t j = 0;
        for (size_t i = 0; i < s.layers.size(); ++i) {
            Layer& L = s.layers[i];
            if (L.attn) {
                const KvShare& sk = c.kv_k[j];
                const KvShare& sv = c.kv_v[j];
                size_t gran = 0;
                const size_t prefix_bytes =
                    s.kv_q ? static_cast<size_t>(c.pos) * L.n_kv * L.kv_stride
                           : static_cast<size_t>(c.pos) * L.n_kv * L.head * 2;
                if (sk.bytes != sv.bytes || sk.bytes != prefix_bytes || !vmm_probe(&gran) ||
                    sk.bytes % gran != 0 || sk.offset % gran != 0) {
                    err = "ckpt: shared kv misaligned";
                    return false;
                }
                if (!kv_layout_shared(s, i, b, sk, sv, prefix_bytes)) {
                    err = s.err;
                    return false;
                }
                s.kv_shared_bytes += (s.kv_q ? 1u : 2u) * prefix_bytes;
                ++j;
                continue;
            }
            const size_t n = (L.state_floats + L.hist_floats) * sizeof(float);
            if (!copy_to_dev(state_of(L, b), c.data.data() + off, n)) {
                err = "ckpt: ssm upload failed";
                return false;
            }
            off += n;
        }
        return true;
    }
    size_t off = 0;
    for (Layer& L : s.layers) {
        size_t n = 0;
        ckpt_layer_bytes(L, c.pos, s.kv_q, &n);
        if (L.attn) {
            if (s.kv_q) {
                if (!copy_to_dev(kvq_of(L, b), c.data.data() + off, n)) {
                    err = "ckpt: kvq upload failed";
                    return false;
                }
            } else {
                const size_t k =
                    static_cast<size_t>(c.pos) * L.n_kv * L.head * sizeof(uint16_t);
                if (!copy_to_dev(kc_of(L, b), c.data.data() + off, k) ||
                    !copy_to_dev(vc_of(L, b), c.data.data() + off + k, k)) {
                    err = "ckpt: kv upload failed";
                    return false;
                }
            }
        } else if (!copy_to_dev(state_of(L, b), c.data.data() + off, n)) {
            err = "ckpt: ssm upload failed";
            return false;
        }
        off += n;
    }
    return true;
}

// Сжатое префиксное дерево: узел хранит сегмент токенов, чекпойнт - в конце
// сегмента. Расхождение внутри узла делит его, чекпойнт остаётся на длинном пути.
struct PrefixNode {
    std::vector<int> tok;
    std::vector<std::unique_ptr<PrefixNode>> kids;
    std::unique_ptr<PrefixCkpt> ck;
};

class PrefixCache {
public:
    static constexpr size_t kCapBytes = 4ull << 30;  // потолок логического объёма

    // Двухфазный контракт L3: submit не ждёт диск, завершение забирает poll;
    // счётчики pinned-запросов - под alignas(64), чтобы не делить кэш-линии.
    struct alignas(64) IoStatus {
        std::atomic<uint64_t> submitted{0};
        std::atomic<uint64_t> completed{0};
        std::atomic<uint64_t> bytes{0};
        std::atomic<uint64_t> errors{0};
        std::atomic<uint32_t> inflight{0};
    };

    PrefixCache() {
        if (const char* d = std::getenv("VELA_CACHE_DIR")) dir_ = d;
        else dir_ = "/tmp/vela-prefix-cache";
        ::mkdir(dir_.c_str(), 0770);  // родитель для L3 и xproc
        size_t mib = 512;  // L2 по умолчанию
        if (const char* m = std::getenv("VELA_CACHE_RAM_MIB")) {
            const long v = std::atol(m);
            if (v > 0) mib = static_cast<size_t>(v);
        }
        ram_cap_ = mib << 20;
        const char* sync = std::getenv("VELA_IO_SYNC");
        io_sync_ = sync && *sync == '1';
        const char* xp = std::getenv("VELA_XPROC");
        xproc_ = !(xp && *xp == '0');
        if (const char* q = std::getenv("VELA_XPROC_MIB")) {
            const long v = std::atol(q);
            if (v >= 0) xproc_quota_ = static_cast<size_t>(v) << 20;
        }
    }

    ~PrefixCache() { drain(true); }

    // Перед восстановлением блоб должен быть в pinned RAM: иначе pread с NVMe.
    bool ensure(PrefixCkpt& c) {
        if (c.data.pinned()) return true;
        if (c.data.file.empty()) return false;
        (void)drain(true);  // файл должен быть дописан до конца
        uint8_t* p = nullptr;
        if (cudaMallocHost(reinterpret_cast<void**>(&p), c.data.size()) != cudaSuccess) return false;
        if (!io_sync_ && ring_ready()) {
            const int rfd = ::open(c.data.file.c_str(), O_RDONLY);
            char err[128] = {0};
            const bool ok = rfd >= 0 && ring_.read(rfd, p, c.data.size(), 0, err, sizeof err);
            if (rfd >= 0) ::close(rfd);
            if (ok) {
                io_.submitted.fetch_add(1);
                io_.completed.fetch_add(1);
                io_.bytes.fetch_add(c.data.size());
                ::unlink(c.data.file.c_str());
                c.data.file.clear();
                c.data.p = p;
                ram_bytes_ += c.data.size();
                l3_bytes_ -= c.data.size();
                ++loads_;
                return true;
            }
            std::fprintf(stderr, "prefix_cache L3 read failed (%s), fallback pread\n", err);
        }
        const int fd = ::open(c.data.file.c_str(), O_RDONLY);
        if (fd < 0) {
            cudaFreeHost(p);
            return false;
        }
        size_t off = 0;
        while (off < c.data.size()) {
            const ssize_t r = ::pread(fd, p + off, c.data.size() - off,
                                      static_cast<off_t>(off));
            if (r <= 0) {
                ::close(fd);
                cudaFreeHost(p);
                return false;
            }
            off += static_cast<size_t>(r);
        }
        ::close(fd);
        ::unlink(c.data.file.c_str());
        c.data.file.clear();
        c.data.p = p;
        ram_bytes_ += c.data.size();
        l3_bytes_ -= c.data.size();
        ++loads_;
        return true;
    }

    PrefixCkpt* get(const std::vector<int>& prompt, uint32_t* matched) {
        PrefixNode* node = &root_;
        size_t i = 0;
        PrefixCkpt* best = nullptr;
        uint32_t best_len = 0;
        while (i < prompt.size()) {
            PrefixNode* next = nullptr;
            for (auto& k : node->kids) {
                if (!k->tok.empty() && k->tok[0] == prompt[i]) {
                    next = k.get();
                    break;
                }
            }
            if (!next) break;
            const size_t n = std::min(next->tok.size(), prompt.size() - i);
            if (!std::equal(next->tok.begin(), next->tok.begin() + static_cast<std::ptrdiff_t>(n),
                            prompt.begin() + static_cast<std::ptrdiff_t>(i))) {
                break;
            }
            node = next;
            i += n;
            if (n < next->tok.size()) break;  // промпт кончился внутри узла
            if (node->ck && i < prompt.size()) {
                best = node->ck.get();
                best_len = static_cast<uint32_t>(i);
            }
        }
        if (best) {
            if (hits_ == SIZE_MAX) hits_ = 0;
            ++hits_;
            hit_tokens_ += best_len;
        }
        *matched = best_len;
        return best;
    }

    bool put(const std::vector<int>& tokens, PrefixCkpt&& ck) {
        if (bytes_ + ck.data.size() > kCapBytes) {
            ++overflowed_;
            return false;
        }
        if (ck.data.pinned() && ram_bytes_ + ck.data.size() > ram_cap_ && !spill(ck)) {
            return false;
        }
        insert(&root_, tokens.data(), tokens.size(), std::move(ck));
        if (++count_ == 1) hits_ = 0;  // счётчик попаданий оживает после первого входа
        return true;
    }

    size_t bytes() const { return bytes_; }
    size_t count() const { return count_; }
    size_t hits() const { return hits_ == SIZE_MAX ? 0 : hits_; }
    size_t hit_tokens() const { return hit_tokens_; }
    size_t overflowed() const { return overflowed_; }
    size_t ram_bytes() const { return ram_bytes_; }
    size_t l3_bytes() const { return l3_bytes_; }
    size_t spills() const { return spills_; }
    size_t loads() const { return loads_; }
    size_t ram_cap() const { return ram_cap_; }
    bool ring_ok() const { return ring_ok_; }
    bool xproc_enabled() const { return xproc_; }
    const std::string& dir() const { return dir_; }
    size_t xproc_hits() const { return xproc_hits_; }
    size_t xproc_pubs() const { return xproc_pubs_; }
    size_t xproc_quota() const { return xproc_quota_; }
    void trim_disk(const std::string& keep) { enforce_xproc_quota(keep); }
    void note_xproc_hit() { ++xproc_hits_; }
    void note_xproc_pub() { ++xproc_pubs_; }
    bool io_sync() const { return io_sync_; }
    uint64_t io_submitted() const { return io_.submitted.load(); }
    uint64_t io_completed() const { return io_.completed.load(); }
    uint64_t io_bytes() const { return io_.bytes.load(); }
    uint64_t io_errors() const { return io_.errors.load(); }
    size_t io_inflight() const { return pending_.size(); }

private:
    struct PendingWrite {
        int fd = -1;
        uint8_t* p = nullptr;
        size_t n = 0;
    };

    bool ring_ready() {
        if (ring_tried_) return ring_ok_;
        ring_tried_ = true;
        char err[128] = {0};
        ring_ok_ = ring_.init(8, err, sizeof err);
        if (!ring_ok_) {
            std::fprintf(stderr, "prefix_cache L3: io_uring init failed (%s), pread/pwrite\n", err);
        }
        return ring_ok_;
    }

    bool drain(bool wait) {
        if (pending_.empty()) return true;
        while (!pending_.empty()) {
            int res = 0;
            const int r = ring_.poll_read(&res);
            if (r == 1) {
                PendingWrite w = pending_.front();
                pending_.erase(pending_.begin());
                if (w.fd >= 0) ::close(w.fd);
                if (w.p) cudaFreeHost(w.p);
                io_.inflight.fetch_sub(1);
                if (res < 0) {
                    io_.errors.fetch_add(1);
                } else {
                    io_.completed.fetch_add(1);
                    io_.bytes.fetch_add(w.n);
                }
                continue;
            }
            if (r < 0) {
                for (const PendingWrite& w : pending_) {
                    if (w.fd >= 0) ::close(w.fd);
                    if (w.p) cudaFreeHost(w.p);
                    io_.inflight.fetch_sub(1);
                    io_.errors.fetch_add(1);
                }
                pending_.clear();
                return false;
            }
            if (!wait) return false;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        return true;
    }

    // Квота диска: держим не больше xproc_quota_, вытесняем самые старые записи;
    // только что опубликованную не трогаем, пока она не единственная.
    void enforce_xproc_quota(const std::string& keep) {
        const std::string root = dir_ + "/xproc";
        struct Ent {
            std::string path;
            time_t mtime = 0;
            size_t bytes = 0;
        };
        std::vector<Ent> ents;
        if (DIR* d = ::opendir(root.c_str())) {
            while (const dirent* e = ::readdir(d)) {
                if (e->d_name[0] == '.') continue;
                const std::string dir = root + "/" + e->d_name;
                struct stat st {};
                if (::stat((dir + "/payload").c_str(), &st) != 0) continue;
                ents.push_back(Ent{dir, st.st_mtime, static_cast<size_t>(st.st_size)});
            }
            ::closedir(d);
        }
        size_t total = 0;
        for (const Ent& e : ents) total += e.bytes;
        std::sort(ents.begin(), ents.end(),
                  [](const Ent& a, const Ent& b) { return a.mtime < b.mtime; });
        size_t count = ents.size();
        for (const Ent& e : ents) {
            if (total <= xproc_quota_ || count <= 1) break;
            if (e.path == keep) continue;
            ::unlink((e.path + "/meta").c_str());
            ::unlink((e.path + "/payload").c_str());
            ::rmdir(e.path.c_str());
            std::fprintf(stderr, "prefix_cache xproc evict %s bytes=%zu\n", e.path.c_str(),
                         e.bytes);
            total -= e.bytes;
            --count;
        }
    }

    bool spill(PrefixCkpt& c) {
        if (!c.data.pinned()) return true;
        const size_t n = c.data.size();
        ::mkdir(dir_.c_str(), 0770);
        std::string path = dir_ + "/ckpt-" + std::to_string(++file_seq_) + ".bin";
        if (!io_sync_ && ring_ready()) {
            (void)drain(true);  // кольцо держит один запрос
            const int afd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0660);
            char err[128] = {0};
            if (afd >= 0 && ring_.submit_write(afd, c.data.p, n, 0, err, sizeof err)) {
                io_.submitted.fetch_add(1);
                io_.inflight.fetch_add(1);
                pending_.push_back(PendingWrite{afd, c.data.p, n});
                c.data.p = nullptr;
                c.data.file = path;
                ram_bytes_ -= n;
                l3_bytes_ += n;
                ++spills_;
                std::fprintf(stderr, "prefix_cache L3 submit %s bytes=%zu\n", path.c_str(), n);
                return true;
            }
            if (afd >= 0) {
                ::close(afd);
                ::unlink(path.c_str());
            }
            std::fprintf(stderr, "prefix_cache L3 submit failed (%s), fallback pwrite\n", err);
        }
        const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0660);
        if (fd < 0) return false;
        size_t off = 0;
        while (off < n) {
            const ssize_t w = ::pwrite(fd, c.data.data() + off, n - off, static_cast<off_t>(off));
            if (w <= 0) {
                ::close(fd);
                ::unlink(path.c_str());
                return false;
            }
            off += static_cast<size_t>(w);
        }
        ::close(fd);
        std::fprintf(stderr, "prefix_cache L3 spill %s bytes=%zu\n", path.c_str(), n);
        cudaFreeHost(c.data.p);
        c.data.p = nullptr;
        c.data.file = path;
        ram_bytes_ -= n;
        l3_bytes_ += n;
        ++spills_;
        return true;
    }

    void insert(PrefixNode* node, const int* tok, size_t n, PrefixCkpt&& ck) {
        if (n == 0) {
            node->ck = std::make_unique<PrefixCkpt>(std::move(ck));
            bytes_ += node->ck->data.size();
            return;
        }
        for (auto& k : node->kids) {
            if (k->tok[0] != tok[0]) continue;
            size_t common = 0;
            const size_t cap = std::min(k->tok.size(), n);
            while (common < cap && k->tok[common] == tok[common]) ++common;
            if (common == k->tok.size()) {
                insert(k.get(), tok + common, n - common, std::move(ck));
                return;
            }
            // расхождение внутри ребра: делим узел
            auto mid = std::make_unique<PrefixNode>();
            mid->tok.assign(k->tok.begin() + static_cast<std::ptrdiff_t>(common), k->tok.end());
            mid->kids = std::move(k->kids);
            mid->ck = std::move(k->ck);
            k->tok.resize(common);
            k->ck.reset();
            k->kids.clear();
            k->kids.push_back(std::move(mid));
            if (n > common) {
                auto leaf = std::make_unique<PrefixNode>();
                leaf->tok.assign(tok + common, tok + n);
                leaf->ck = std::make_unique<PrefixCkpt>(std::move(ck));
                bytes_ += leaf->ck->data.size();
                k->kids.push_back(std::move(leaf));
            } else {
                k->ck = std::make_unique<PrefixCkpt>(std::move(ck));
                bytes_ += k->ck->data.size();
            }
            return;
        }
        auto leaf = std::make_unique<PrefixNode>();
        leaf->tok.assign(tok, tok + n);
        leaf->ck = std::make_unique<PrefixCkpt>(std::move(ck));
        bytes_ += leaf->ck->data.size();
        node->kids.push_back(std::move(leaf));
    }

    PrefixNode root_;
    std::string dir_;
    vela::UringReader ring_;
    bool ring_tried_ = false;
    bool ring_ok_ = false;
    bool io_sync_ = false;
    bool xproc_ = true;
    size_t xproc_quota_ = 4096ull << 20;
    size_t xproc_hits_ = 0;
    size_t xproc_pubs_ = 0;
    IoStatus io_;
    std::vector<PendingWrite> pending_;
    size_t ram_cap_ = 512ull << 20;
    size_t ram_bytes_ = 0;
    size_t l3_bytes_ = 0;
    size_t spills_ = 0;
    size_t loads_ = 0;
    size_t file_seq_ = 0;
    size_t bytes_ = 0;
    size_t count_ = 0;
    size_t hits_ = SIZE_MAX;  // до первого входа попаданий ещё нет
    size_t hit_tokens_ = 0;
    size_t overflowed_ = 0;
};

// --- Срез 6: межпроцессный кэш. ----------------------------------------
// Физика VMM другому процессу не видна, поэтому на диск кладутся байты KV
// префикса и SSM в том же порядке, что и байтовый снапшот. Каталог:
// <dir>/xproc/<geom>-<pos>-<pid>-<seq>/{meta,payload}; публикация через rename.
struct XMeta {
    char magic[8];
    uint32_t version;
    uint32_t hidden;
    uint32_t pos;
    uint32_t kv_q;
    uint32_t layers;
    uint32_t tokens;
    uint64_t geom;
    uint64_t payload;
};
static_assert(sizeof(XMeta) == 48, "XMeta layout");

uint64_t xproc_geom(const Session& s) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(2);  // версия формата xproc-кэша: старые артефакты не подмешиваются
    mix(s.hidden);
    mix(s.kv_q ? 1 : 0);
    mix(s.layers.size());
    for (const Layer& L : s.layers) {
        mix(L.attn ? 1 : 0);
        if (L.attn) {
            mix(L.n_kv);
            mix(L.head);
            mix(L.kv_stride);
        } else {
            mix(L.state_floats);
            mix(L.hist_floats);
        }
    }
    return h;
}

bool io_write_all(int fd, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::write(fd, b + off, n - off);
        if (w <= 0) return false;
        off += static_cast<size_t>(w);
    }
    return true;
}

bool io_read_all(int fd, void* p, size_t n) {
    uint8_t* b = static_cast<uint8_t*>(p);
    size_t off = 0;
    while (off < n) {
        const ssize_t r = ::read(fd, b + off, n - off);
        if (r <= 0) return false;
        off += static_cast<size_t>(r);
    }
    return true;
}

std::string xproc_root(const PrefixCache& cache) { return cache.dir() + "/xproc"; }

bool xproc_read_meta(const std::string& dir, XMeta* m, std::vector<int>* tokens) {
    const int fd = ::open((dir + "/meta").c_str(), O_RDONLY);
    if (fd < 0) return false;
    bool ok = io_read_all(fd, m, sizeof *m);
    if (ok && (m->tokens > (1u << 20) || m->payload > (8ull << 30))) ok = false;  // чужой каталог
    if (ok && std::memcmp(m->magic, "VELAXC01", 8) == 0 && m->version == 1 && tokens) {
        tokens->assign(m->tokens, 0);
        ok = io_read_all(fd, tokens->data(), tokens->size() * sizeof(int));
    }
    ::close(fd);
    return ok;
}

bool xproc_publish(PrefixCache& cache, Session& s, uint32_t b, uint32_t pos,
                   const std::vector<int>& tokens, std::string& err) {
    if (!cache.xproc_enabled() || pos == 0 || tokens.size() != pos || pos > s.context) return true;
    PrefixCkpt ck;
    if (!capture_state_bytes(s, b, pos, ck, err)) return false;

    const std::string root = xproc_root(cache);
    ::mkdir(root.c_str(), 0770);
    const uint64_t geom = xproc_geom(s);
    // дубль того же префикса не пишем
    if (DIR* d = ::opendir(root.c_str())) {
        while (const dirent* e = ::readdir(d)) {
            if (e->d_name[0] == '.') continue;
            XMeta m{};
            std::vector<int> toks;
            if (xproc_read_meta(root + "/" + e->d_name, &m, &toks) && m.geom == geom &&
                m.pos == pos && toks == tokens) {
                ::closedir(d);
                return true;
            }
        }
        ::closedir(d);
    }

    XMeta m{};
    std::memcpy(m.magic, "VELAXC01", 8);
    m.version = 1;
    m.hidden = s.hidden;
    m.pos = pos;
    m.kv_q = s.kv_q ? 1 : 0;
    m.layers = static_cast<uint32_t>(s.layers.size());
    m.tokens = pos;
    m.geom = geom;
    m.payload = ck.data.size();

    static std::atomic<uint32_t> seq{0};
    const std::string stem = std::to_string(geom) + "-" + std::to_string(pos) + "-" +
                             std::to_string(::getpid()) + "-" + std::to_string(seq.fetch_add(1));
    const std::string tmp = root + "/tmp-" + stem;
    const std::string dst = root + "/" + stem;
    ::mkdir(tmp.c_str(), 0770);
    bool ok = true;
    const int mfd = ::open((tmp + "/meta").c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0660);
    ok = mfd >= 0 && io_write_all(mfd, &m, sizeof m) &&
         io_write_all(mfd, tokens.data(), tokens.size() * sizeof(int));
    if (mfd >= 0) ::close(mfd);
    if (ok) {
        const int pfd = ::open((tmp + "/payload").c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0660);
        ok = pfd >= 0 && io_write_all(pfd, ck.data.data(), ck.data.size());
        if (pfd >= 0) ::close(pfd);
    }
    if (ok) ok = ::rename(tmp.c_str(), dst.c_str()) == 0;
    if (!ok) {
        ::unlink((tmp + "/meta").c_str());
        ::unlink((tmp + "/payload").c_str());
        ::rmdir(tmp.c_str());
        err = "xproc: publish failed";
        return false;
    }
    cache.note_xproc_pub();
    cache.trim_disk(dst);
    return true;
}

bool xproc_find(PrefixCache& cache, Session& s, const std::vector<int>& prompt, PrefixCkpt& out,
                uint32_t* matched, uint32_t min_pos, std::string& err) {
    if (!cache.xproc_enabled()) return false;
    const std::string root = xproc_root(cache);
    const uint64_t geom = xproc_geom(s);
    uint32_t best_pos = 0;
    std::string best_dir;
    if (DIR* d = ::opendir(root.c_str())) {
        while (const dirent* e = ::readdir(d)) {
            if (e->d_name[0] == '.') continue;
            const std::string dir = root + "/" + e->d_name;
            XMeta m{};
            std::vector<int> toks;
            if (!xproc_read_meta(dir, &m, &toks)) continue;
            if (m.geom != geom || m.pos == 0 || m.pos >= prompt.size() || m.pos <= min_pos ||
                m.pos > s.context ||
                static_cast<uint32_t>(m.hidden) != s.hidden ||
                (m.kv_q != 0) != s.kv_q ||
                m.layers != s.layers.size() || toks.size() != m.pos ||
                m.payload != ckpt_bytes(s, m.pos)) {
                continue;
            }
            if (!std::equal(toks.begin(), toks.end(), prompt.begin())) continue;
            if (m.pos > best_pos) {
                best_pos = m.pos;
                best_dir = dir;
            }
        }
        ::closedir(d);
    }
    if (best_pos == 0) return false;

    XMeta m{};
    std::vector<int> toks;
    if (!xproc_read_meta(best_dir, &m, &toks)) return false;
    out = PrefixCkpt{};
    out.pos = m.pos;
    out.hidden = m.hidden;
    out.kv_q = m.kv_q != 0;
    out.layers = m.layers;
    out.shares = false;
    const size_t total = ckpt_bytes(s, m.pos);
    if (total && cudaMallocHost(reinterpret_cast<void**>(&out.data.p), total) != cudaSuccess) {
        out.data.p = nullptr;
        err = "xproc: pinned allocation failed";
        return false;
    }
    out.data.n = total;
    const int fd = ::open((best_dir + "/payload").c_str(), O_RDONLY);
    const bool ok = fd >= 0 && io_read_all(fd, out.data.data(), total);
    if (fd >= 0) ::close(fd);
    if (!ok) {
        err = "xproc: payload read failed";
        return false;
    }
    cache.note_xproc_hit();
    *matched = m.pos;
    return true;
}




bool run_ffn(Session& s, Layer& L, const float* in, float* out) {
    if (!copy_dev(s.d_post, in, s.hidden)) return false;
    if (!rms_norm_heads_cuda(s.d_post, 1, s.hidden, L.pn, s.eps)) return false;
    if (!hadamard_fold_q8_cuda(s.d_post, s.hidden, L.sh, s.hm.block_size, s.d_aq, s.d_ad))
        return false;
    if (!mvq(s, L.fgt, s.hidden, L.ffn, s.d_g)) return false;
    if (!mvq(s, L.fup, s.hidden, L.ffn, s.d_u)) return false;
    if (!swiglu_cuda(s.d_g, s.d_u, s.d_sw, L.ffn)) return false;
    if (!hadamard_fold_q8_cuda(s.d_sw, L.ffn, L.sf, s.hm.block_size, s.d_aq, s.d_ad))
        return false;
    if (!mvq(s, L.fdn, L.ffn, s.hidden, s.d_down)) return false;
    return add_cuda(in, s.d_down, out, s.hidden);
}

bool run_ssm(Session& s, Layer& L, const float* in, float* out) {
    if (!copy_dev(s.d_attn, in, s.hidden)) return false;
    if (!rms_norm_heads_cuda(s.d_attn, 1, s.hidden, L.an, s.eps)) return false;
    // alpha/beta читают нормализованную активацию, затем она же сворачивается и квантуется.
    if (!matvec_alpha_beta_decay_cuda(L.wa, L.wb, s.hidden, L.hv, s.d_attn, L.dt, L.da,
                                      s.d_decay, s.d_beta))
        return false;
    if (!hadamard_fold_q8_cuda(s.d_attn, s.hidden, L.sh, s.hm.block_size, s.d_aq, s.d_ad))
        return false;
    if (!mvq(s, L.wqkv, s.hidden, L.conv_out, s.d_qkv)) return false;
    if (!conv_silu_cuda(s.d_qkv, L.cw, L.hist, s.d_pos, s.d_sil, L.conv_out)) return false;
    if (!l2_norm_cuda(s.d_sil, 2 * L.hk, L.s)) return false;
    if (!gdn_step_cuda(L.state, L.s, L.hk, L.hv, s.d_sil, s.d_sil + L.hk * L.s,
                       s.d_sil + 2ull * L.hk * L.s, s.d_decay, s.d_beta, s.d_y))
        return false;
    if (!mvq(s, L.wg, s.hidden, L.inner, s.d_z)) return false;
    if (!gdn_gate_cuda(s.d_y, s.d_z, L.gn, s.d_fout, L.hv, L.hk, L.s, s.eps)) return false;
    if (!hadamard_fold_q8_cuda(s.d_fout, L.inner, L.si, s.hm.block_size, s.d_aq, s.d_ad))
        return false;
    if (!mvq(s, L.wo_ssm, L.inner, s.hidden, s.d_linear)) return false;
    if (!add_cuda(in, s.d_linear, s.d_res, s.hidden)) return false;
    return run_ffn(s, L, s.d_res, out);
}

bool run_attn(Session& s, Layer& L, const float* in, float* out) {
    if (!copy_dev(s.d_attn, in, s.hidden)) return false;
    if (!rms_norm_heads_cuda(s.d_attn, 1, s.hidden, L.an, s.eps)) return false;
    if (!hadamard_fold_q8_cuda(s.d_attn, s.hidden, L.sh, s.hm.block_size, s.d_aq, s.d_ad))
        return false;
    if (!mvq(s, L.wq, s.hidden, L.q_out, s.d_qg)) return false;
    if (!mvq(s, L.wk, s.hidden, L.kv_out, s.d_kbuf)) return false;
    if (!mvq(s, L.wv, s.hidden, L.kv_out, s.d_vbuf)) return false;
    if (!split_qgate_cuda(s.d_qg, L.n_head, L.head, s.d_qh, s.d_gate)) return false;
    if (!rms_norm_heads_cuda(s.d_qh, L.n_head, L.head, L.qn, s.eps)) return false;
    if (!rope_cuda(s.d_qh, L.n_head, L.head, L.n_rot, s.d_pos, s.rope_base)) return false;
    if (!rms_norm_heads_cuda(s.d_kbuf, L.n_kv, L.head, L.kn, s.eps)) return false;
    if (!rope_cuda(s.d_kbuf, L.n_kv, L.head, L.n_rot, s.d_pos, s.rope_base)) return false;
    if (s.kv_q) {
        if (!kv_store_q_cuda(s.d_kbuf, s.d_vbuf, L.n_kv, L.head, L.kvq, L.kv_stride, s.d_pos,
                             s.context)) {
            return false;
        }
        const bool splitq = s.split_enabled && s.d_split_num &&
                            (s.split_force || s.host_pos >= kSplitMinPos);
        if (splitq) {
            if (!attention_split_q_cuda(s.d_qh, L.kvq, L.n_head, L.n_kv, L.head, L.kv_stride,
                                        s.d_pos, s.context, s.context, kSplitWays, s.d_scores,
                                        s.d_split_num, s.d_split_max, s.d_split_sum, s.d_gate,
                                        s.d_obuf))
                return false;
        } else if (!attention_q_cuda(s.d_qh, L.kvq, L.n_head, L.n_kv, L.head, L.kv_stride, s.d_pos,
                                     s.context, s.context, s.d_gate, s.d_obuf, s.d_scores)) {
            return false;
        }
    } else {
        if (!kv_store_cuda(s.d_kbuf, s.d_vbuf, L.n_kv, L.head, L.kc, L.vc, s.d_pos, s.context))
            return false;
        const bool split = s.split_enabled && s.d_split_num &&
                           (s.split_force || s.host_pos >= kSplitMinPos);
        if (split) {
            if (!attention_split_cuda(s.d_qh, L.kc, L.vc, L.n_head, L.n_kv, L.head, s.d_pos,
                                      s.context, s.context, kSplitWays, s.d_scores,
                                      s.d_split_num, s.d_split_max, s.d_split_sum, s.d_gate,
                                      s.d_obuf))
                return false;
        } else if (!attention_cuda(s.d_qh, L.kc, L.vc, L.n_head, L.n_kv, L.head, s.d_pos,
                                   s.context, s.context, s.d_gate, s.d_obuf, s.d_scores))
            return false;
    }
    if (!hadamard_fold_q8_cuda(s.d_obuf, L.n_head * L.head, L.so, s.hm.block_size, s.d_aq,
                               s.d_ad))
        return false;
    if (!mvq(s, L.wo_attn, L.n_head * L.head, s.hidden, s.d_linear)) return false;
    if (!add_cuda(in, s.d_linear, s.d_res, s.hidden)) return false;
    return run_ffn(s, L, s.d_res, out);
}

bool embed(Session& s, int token, float* dst) {
    if (token < 0) return false;
    const uint64_t row = static_cast<uint64_t>(s.hidden) / kPtq1Group * kPtq1BlockBytes;
    const uint64_t vocab = s.emb->dims[1];
    const uint64_t off = static_cast<uint64_t>(token) * row;
    if (static_cast<uint64_t>(token) >= vocab || off + row > s.emb->nbytes()) return false;
    s.host_emb.assign(s.hidden, 0.0f);
    ptq1_dequant(s.g.data(*s.emb) + off, s.hidden / kPtq1Group, s.host_emb.data());
    hadamard_unfold(s.host_emb.data(), s.hidden, s.hm);
    return rt_copy_async(dst, s.host_emb.data(), s.hidden * sizeof(float),
                         cudaMemcpyHostToDevice);
}

// Устройственная часть головы: входит в захваченный граф.
bool head_gpu(Session& s, const float* d_hidden) {
    if (!copy_dev(s.d_attn, d_hidden, s.hidden)) return false;
    if (!rms_norm_heads_cuda(s.d_attn, 1, s.hidden, s.d_on, s.eps)) return false;
    if (!hadamard_fold_q8_cuda(s.d_attn, s.hidden, s.d_sh, s.hm.block_size, s.d_aq, s.d_ad))
        return false;
    return mvq(s, s.d_ow, s.hidden, s.vocab, s.d_logits);
}

bool head_read(Session& s) {
    if (!rt_copy_async(s.host_logits.data(), s.d_logits, s.vocab * sizeof(float),
                       cudaMemcpyDeviceToHost)) {
        return false;
    }
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}

uint32_t argmax(const std::vector<float>& v) {
    return static_cast<uint32_t>(
        std::max_element(v.begin(), v.end()) - v.begin());
}

// --- Срез 2b: prefill чанком. Слой считает matvec сразу для n ≤ 8 токенов, ---
// --- рекуррентные ядра (conv/GDN/attention/KV) идут по токенам чанка.     ---


bool aux_fork(Session& s);
bool aux_join(Session& s);

// GEMM чанка: до 8 токенов - один gemm8; 9..16 - две половины на двух потоках.
// Вес читается дважды, но полоса одного gemm8 не насыщается: 16 токенов идут
// 0,116 мс против 0,179 последовательно.
// Мелкая сетка row2 (fdn 80 блоков на 82 SM) не добирает войн: split-K
// одной сеткой (rows/64, splits) и редукция; порог - 3 блока на SM.
uint32_t gemm_split_count(uint32_t cols, uint32_t rows) {
    if (rows % 64 != 0 || cols % 512 != 0 || rows / 64 >= 246) return 1;
    const uint32_t need = (246u + rows / 64 - 1) / (rows / 64);
    uint32_t best = 1;
    for (uint32_t sp = 2; sp <= 16; ++sp) {
        if ((cols / 512) % sp != 0) continue;
        if (sp >= need) return sp;
        best = sp;
    }
    return best;
}

// Суммарный размер device-буферов, зависящих от kChunk (tile-буферы постоянны по kTileWidth).
static double chunk_buf_bytes_at(const Session& s, uint32_t kch) {
    const double tile = static_cast<double>(kTileSplits) * s.n_head_max *
                        (1032.0 + (static_cast<double>(s.context) / kTileSplits + 2.0) * 4.0);
    const double per_k =
        4.0 * s.hidden * 4.0 + 4.0 + 3.0 * s.act_pad * 4.0 + 2.0 * s.max_ffn * 4.0 +
        2.0 * s.max_hv * 4.0 + static_cast<double>(s.act_pad) +
        static_cast<double>(s.act_pad / 32) * 4.0 + 2.0 * s.max_heads * 4.0 +
        static_cast<double>(std::max(s.max_heads, s.act_pad)) * 4.0 +
        static_cast<double>(s.n_head_max) * s.context * 4.0 + 12.0 +
        static_cast<double>(s.vocab) * 4.0;
    return tile + static_cast<double>(kch) * per_k;
}
static double chunk_buf_bytes(const Session& s) { return chunk_buf_bytes_at(s, kChunk); }

enum {
    PROF_MISC = 0,
    PROF_GKERN = 1,
    PROF_SSM = 2,
    PROF_ATTN = 3,
    PROF_GQUANT = 4,
    PROF_GRED = 5
};

static bool wmma64_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("VELA_WMMA64");
        return v && *v && *v != '0';
    }();
    return on;
}

static bool wmma32_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("VELA_WMMA32");
        return v && *v && *v != '0';
    }();
    return on;
}

static bool gemm16_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("VELA_GEMM16");
        return v && *v && *v != '0';
    }();
    return on;
}

static bool prof_on() {
    static const bool on = []() {
        const char* v = std::getenv("VELA_PREFILL_PROF");
        return v && *v && *v != '0';
    }();
    return on;
}

static constexpr uint32_t kProfPool = 8192;

static bool prof_ensure(Session& s) {
    if (s.prof_pool_ready) return !s.prof_failed;
    s.prof_pool_ready = true;
    s.prof_pool.assign(kProfPool, nullptr);
    s.prof_ev_cat.assign(kProfPool, PROF_MISC);
    for (uint32_t i = 0; i < kProfPool; ++i) {
        if (cudaEventCreate(&s.prof_pool[i]) != cudaSuccess) {
            s.prof_failed = true;
            return false;
        }
    }
    return true;
}

// Пул событий на чанк: повторно используется между чанками, живёт <= kProfPool.
struct ProfScope {
    Session* s = nullptr;
    int prev = 0;
    bool on = false;
    ProfScope(Session& s_, int cat) {
        if (!prof_on() || s_.prof_failed) return;
        s = &s_;
        prev = s->prof_cat;
        // Вложенный/соседний скоуп той же категории не создаёт лишних событий;
        // исключение - самый первый скоуп чанка (prof_n == 0): он задаёт старт.
        if (s->prof_n > 0 && s->prof_cat == cat) return;
        if (!prof_ensure(*s) || s->prof_n >= kProfPool) {
            s->prof_failed = true;
            return;
        }
        const uint32_t i = s->prof_n++;
        if (cudaEventRecord(s->prof_pool[i], s->stream) != cudaSuccess) {
            s->prof_failed = true;
            return;
        }
        s->prof_ev_cat[i] = cat;
        s->prof_cat = cat;
        on = true;
    }
    ~ProfScope() {
        if (!on) return;
        s->prof_cat = prev;
        if (s->prof_n >= kProfPool) {
            s->prof_failed = true;
            return;
        }
        const uint32_t i = s->prof_n++;
        if (cudaEventRecord(s->prof_pool[i], s->stream) != cudaSuccess) {
            s->prof_failed = true;
            return;
        }
        s->prof_ev_cat[i] = prev;
    }
};

static void prof_chunk_end(Session& s) {
    if (!prof_on() || s.prof_failed || s.prof_n < 2) {
        s.prof_n = 0;
        return;
    }
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) {
        s.prof_failed = true;
        s.prof_n = 0;
        return;
    }
    for (uint32_t i = 0; i + 1 < s.prof_n; ++i) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, s.prof_pool[i], s.prof_pool[i + 1]) != cudaSuccess) {
            s.prof_failed = true;
            break;
        }
        s.prof_acc[s.prof_ev_cat[i]] += ms;
    }
    float tot = 0.0f;
    if (!s.prof_failed &&
        cudaEventElapsedTime(&tot, s.prof_pool[0], s.prof_pool[s.prof_n - 1]) == cudaSuccess)
        s.prof_total += tot;
    s.prof_n = 0;
}

static void prof_report(Session& s) {
    if (!prof_on()) return;
    if (s.prof_failed) {
        std::fprintf(stderr, "prefill_prof failed\n");
    } else {
        const double mib = chunk_buf_bytes(s) / (1024.0 * 1024.0);
        const double gq = s.prof_acc[PROF_GQUANT];
        const double gk = s.prof_acc[PROF_GKERN];
        const double gr = s.prof_acc[PROF_GRED];
        const double sum = gq + gk + gr + s.prof_acc[PROF_SSM] + s.prof_acc[PROF_ATTN] +
                           s.prof_acc[PROF_MISC];
        std::fprintf(stderr,
                     "prefill_prof gemm_ms=%.1f gemm_quant_ms=%.1f gemm_kern_ms=%.1f "
                     "gemm_red_ms=%.1f ssm_ms=%.1f attn_ms=%.1f head_misc_ms=%.1f "
                     "total_ms=%.1f sum_ms=%.1f chunk_buf_mib=%.1f chunk32_mib=%.1f "
                     "chunk64_mib=%.1f\n",
                     gq + gk + gr, gq, gk, gr, s.prof_acc[PROF_SSM], s.prof_acc[PROF_ATTN],
                     s.prof_acc[PROF_MISC], s.prof_total, sum, mib,
                     chunk_buf_bytes_at(s, 32) / (1024.0 * 1024.0),
                     chunk_buf_bytes_at(s, 64) / (1024.0 * 1024.0));
    }
    for (cudaEvent_t e : s.prof_pool)
        if (e) cudaEventDestroy(e);
    s.prof_pool.clear();
    s.prof_ev_cat.clear();
    s.prof_pool_ready = false;
    s.prof_failed = false;
    s.prof_n = 0;
    s.prof_total = 0.0;
    for (double& v : s.prof_acc) v = 0.0;
}

bool gemm_chunk(Session& s, const uint8_t* w, uint32_t cols, uint32_t rows, float* out,
                uint32_t n) {
    ProfScope prof_scope(s, PROF_GKERN);
    const bool prof = prof_on();
    if (wmma64_enabled() && n == 64 && rows % 64 == 0 && cols % 512 == 0) {
        const uint32_t splits = gemm_split_count(cols, rows);
        const bool ok = splits > 1
                            ? matvec_ptq1_gemm64_wmma_splitk_cuda(w, cols, rows, s.d_aq8,
                                                                  s.d_ad8, out, s.d_gpk, splits)
                            : matvec_ptq1_gemm64_wmma_cuda(w, cols, rows, s.d_aq8, s.d_ad8, out);
        if (ok) return true;
    }
    if (wmma32_enabled() && n == 32 && rows % 64 == 0 && cols % 512 == 0) {
        const uint32_t splits = gemm_split_count(cols, rows);
        const bool ok = splits > 1
                            ? matvec_ptq1_gemm32_wmma_splitk_cuda(w, cols, rows, s.d_aq8,
                                                                  s.d_ad8, out, s.d_gpk, splits)
                            : matvec_ptq1_gemm32_wmma_cuda(w, cols, rows, s.d_aq8, s.d_ad8, out);
        if (ok) return true;
    }
    // Блоки по 16 строк: бит-в-бит тот же путь, что при kChunk=16 (split-K только
    // на полном 16-строчном блоке). При n<=8 - один вызов на 8 строк.
    if (n <= 8) {
        const uint32_t splits = 1;
        if (splits > 1 &&
            matvec_ptq1_gemm8_splitk_cuda(w, cols, rows, s.d_aq8, s.d_ad8, out, s.d_gpk, splits))
            return true;
        return matvec_ptq1_gemm_cuda(w, cols, rows, s.d_aq8, s.d_ad8, out, 8);
    }
    for (uint32_t off = 0; off < n; off += 16) {
        const uint32_t sub_n = std::min(16u, n - off);
        const uint32_t splits = sub_n == 16 ? gemm_split_count(cols, rows) : 1;
        const int8_t* aq = s.d_aq8 + static_cast<size_t>(off) * cols;
        const float* ad = s.d_ad8 + static_cast<size_t>(off) * (cols / 32);
        float* o = out + static_cast<size_t>(off) * rows;
        if (gemm16_enabled() && sub_n == 16 && cols % 512 == 0 && rows % 32 == 0) {
            bool ok = false;
            if (splits > 1)
                ok = matvec_ptq1_gemm16_splitk_cuda(w, cols, rows, aq, ad, o, s.d_gpk, splits);
            else
                ok = matvec_ptq1_gemm16_cuda(w, cols, rows, aq, ad, o);
            if (ok) continue;
        }
        if (splits > 1 && prof) {
            // Профильный путь: ядра A/B параллельно, затем редукции на main-стриме
            // под отдельной категорией PROF_GRED; порядок значений не меняется.
            float* pk2 = s.d_gpk + 16ull * 8ull * s.act_pad;
            if (!aux_fork(s)) return false;
            bool a = matvec_ptq1_gemm8_splitk_part_cuda(w, cols, rows, aq, ad, s.d_gpk, splits);
            rt_set_stream(s.aux);
            bool b = matvec_ptq1_gemm8_splitk_part_cuda(
                w, cols, rows, aq + static_cast<size_t>(8) * cols,
                ad + static_cast<size_t>(8) * (cols / 32), pk2, splits);
            rt_set_stream(s.stream);
            if (!a || !b) return false;
            if (!aux_join(s)) return false;
            ProfScope rs(s, PROF_GRED);
            if (!matvec_ptq1_gemm8_reduce_cuda(s.d_gpk, o, rows, splits)) return false;
            if (!matvec_ptq1_gemm8_reduce_cuda(pk2, o + static_cast<size_t>(8) * rows, rows,
                                               splits))
                return false;
            continue;
        }
        if (!aux_fork(s)) return false;
        bool a = false;
        if (splits > 1)
            a = matvec_ptq1_gemm8_splitk_cuda(w, cols, rows, aq, ad, o, s.d_gpk, splits);
        if (!a) a = matvec_ptq1_gemm_cuda(w, cols, rows, aq, ad, o, 8);
        rt_set_stream(s.aux);
        float* pk2 = s.d_gpk + 16ull * 8ull * s.act_pad;
        bool b = false;
        if (splits > 1)
            b = matvec_ptq1_gemm8_splitk_cuda(
                w, cols, rows, aq + static_cast<size_t>(8) * cols,
                ad + static_cast<size_t>(8) * (cols / 32), o + static_cast<size_t>(8) * rows, pk2,
                splits);
        if (!b)
            b = matvec_ptq1_gemm_cuda(w, cols, rows, aq + static_cast<size_t>(8) * cols,
                                      ad + static_cast<size_t>(8) * (cols / 32),
                                      o + static_cast<size_t>(8) * rows, 8);
        rt_set_stream(s.stream);
        if (!a || !b) return false;
        if (!aux_join(s)) return false;
    }
    return true;
}

bool chunk_ffn(Session& s, Layer& L, float* x, uint32_t n) {
    if (!copy_dev(s.d_post8, x, static_cast<size_t>(n) * s.hidden)) return false;
    if (!rms_inv_batch_cuda(s.d_post8, s.hidden, s.eps, s.d_inv8, n, s.hidden)) return false;
    {
        ProfScope prof_q(s, PROF_GQUANT);
        if (!hadamard_fold_q8_scaled_batch_cuda(s.d_post8, s.hidden, L.sh, L.pn, s.d_inv8,
                                                s.hm.block_size, s.d_aq8, s.d_ad8, n)) {
            return false;
        }
    }
    if (!gemm_chunk(s, L.fgt, s.hidden, L.ffn, s.d_g8, n)) return false;
    if (!gemm_chunk(s, L.fup, s.hidden, L.ffn, s.d_u8, n)) return false;
    if (!swiglu_batch_cuda(s.d_g8, s.d_u8, s.d_s8, L.ffn, n)) return false;
    {
        ProfScope prof_q(s, PROF_GQUANT);
        if (!hadamard_fold_q8_batch_cuda(s.d_s8, L.ffn, L.sf, s.hm.block_size, s.d_aq8, s.d_ad8,
                                         n))
            return false;
    }
    if (!gemm_chunk(s, L.fdn, L.ffn, s.hidden, s.d_dn8, n)) return false;
    return add_batch_cuda(x, s.d_dn8, x, s.hidden, n);
}

bool chunk_ssm(Session& s, Layer& L, const float* in, float* out, uint32_t n, uint32_t pos0,
               uint32_t b) {
    ProfScope prof_scope(s, PROF_SSM);
    (void)pos0;  // позиции токенов чанка лежат в s.d_chunk_pos
    float* state = state_of(L, b);
    float* hist = hist_of(L, b);
    // Независимые по токенам стадии - батчем; conv/GDN/gate остаются
    // последовательными: состояние и кольцо истории одни на префикс.
    if (!copy_dev(s.d_post8, in, static_cast<size_t>(n) * s.hidden)) return false;
    if (!rms_norm_heads_batch_cuda(s.d_post8, 1, s.hidden, L.an, s.eps, n, s.hidden))
        return false;
    if (!matvec_alpha_beta_decay_batch_cuda(L.wa, L.wb, s.hidden, L.hv, s.d_post8, L.dt, L.da,
                                            s.d_dec8, s.d_bet8, n)) {
        return false;
    }
    {
        ProfScope prof_q(s, PROF_GQUANT);
        if (!hadamard_fold_q8_batch_cuda(s.d_post8, s.hidden, L.sh, s.hm.block_size, s.d_aq8,
                                         s.d_ad8, n)) {
            return false;
        }
    }
    if (!gemm_chunk(s, L.wqkv, s.hidden, L.conv_out, s.d_p8, n))
        return false;
    if (!gemm_chunk(s, L.wg, s.hidden, L.inner, s.d_r8, n)) return false;
    // conv и GDN последовательны по токенам; l2/gate/fold независимы и идут
    // batched. conv пишет в d_s8 token-major, GDN - в d_obuf8 token-major.
    if (!conv_silu_chunk_cuda(s.d_p8, L.cw, hist, s.d_chunk_pos, s.d_s8, L.conv_out, n))
        return false;
    if (!l2_norm_batch_cuda(s.d_s8, 2 * L.hk, L.s, n, L.conv_out)) return false;
    if (!gdn_chunk_reg_cuda(state, L.s, L.hk, L.hv, s.d_s8, s.d_dec8, s.d_bet8, s.d_obuf8, n,
                            L.conv_out) &&
        !gdn_chunk_cuda(state, L.s, L.hk, L.hv, s.d_s8, s.d_dec8, s.d_bet8, s.d_obuf8, n,
                        L.conv_out))
        return false;
    if (!gdn_gate_batch_cuda(s.d_obuf8, s.d_r8, L.gn, s.d_s8, L.hv, L.hk, L.s, s.eps, n))
        return false;
    {
        ProfScope prof_q(s, PROF_GQUANT);
        if (!hadamard_fold_q8_batch_cuda(s.d_s8, L.inner, L.si, s.hm.block_size, s.d_aq8,
                                         s.d_ad8, n))
            return false;
    }
    if (!gemm_chunk(s, L.wo_ssm, L.inner, s.hidden, s.d_dn8, n))
        return false;
    if (!add_batch_cuda(in, s.d_dn8, out, s.hidden, n)) return false;
    return chunk_ffn(s, L, out, n);
}

bool chunk_attn(Session& s, Layer& L, const float* in, float* out, uint32_t n, uint32_t pos0,
               uint32_t b) {
    ProfScope prof_scope(s, PROF_ATTN);
    const uint32_t heads = L.n_head * L.head;
    uint16_t* kc = kc_of(L, b);
    uint16_t* vc = vc_of(L, b);
    uint8_t* kvq = kvq_of(L, b);
    if (!copy_dev(s.d_post8, in, static_cast<size_t>(n) * s.hidden)) return false;
    if (!rms_inv_batch_cuda(s.d_post8, s.hidden, s.eps, s.d_inv8, n, s.hidden)) return false;
    {
        ProfScope prof_q(s, PROF_GQUANT);
        if (!hadamard_fold_q8_scaled_batch_cuda(s.d_post8, s.hidden, L.sh, L.an, s.d_inv8,
                                                s.hm.block_size, s.d_aq8, s.d_ad8, n)) {
            return false;
        }
    }
    if (!gemm_chunk(s, L.wq, s.hidden, L.q_out, s.d_p8, n)) return false;
    if (!gemm_chunk(s, L.wk, s.hidden, L.kv_out, s.d_r8, n)) return false;
    if (!gemm_chunk(s, L.wv, s.hidden, L.kv_out, s.d_s8, n)) return false;
    if (!split_qgate_batch_cuda(s.d_p8, L.n_head, L.head, s.d_q8, s.d_gate8, n)) return false;
    if (!rms_norm_heads_batch_cuda(s.d_q8, L.n_head, L.head, L.qn, s.eps, n, heads)) return false;
    if (!rope_batch_cuda(s.d_q8, L.n_head, L.head, L.n_rot, s.d_chunk_pos, s.rope_base, n, heads))
        return false;
    if (!rms_norm_heads_batch_cuda(s.d_r8, L.n_kv, L.head, L.kn, s.eps, n, L.kv_out)) return false;
    if (!rope_batch_cuda(s.d_r8, L.n_kv, L.head, L.n_rot, s.d_chunk_pos, s.rope_base, n, L.kv_out))
        return false;
    if (s.kv_q) {
        if (!kv_store_q_batch_cuda(s.d_r8, s.d_s8, L.n_kv, L.head, kvq, L.kv_stride, 0,
                                   s.d_chunk_pos, s.context, n, s.active_mask)) {
            return false;
        }
    } else if (!kv_store_batch_cuda(s.d_r8, s.d_s8, L.n_kv, L.head, kc, vc, 0, s.d_chunk_pos,
                                    s.context, n, s.active_mask)) {
        return false;
    }
    // Подтайлы по kTileWidth=16: attention-ядра и shared остаются kTileQ=16.
    for (uint32_t q0 = 0; q0 < n; q0 += kTileWidth) {
        const uint32_t len = std::min(kTileWidth, n - q0);
        const float* q_sub = s.d_q8 + static_cast<size_t>(q0) * heads;
        const float* gate_sub = s.d_gate8 + static_cast<size_t>(q0) * heads;
        float* out_sub = s.d_obuf8 + static_cast<size_t>(q0) * heads;
        float* sc_sub = s.d_scores8 + static_cast<size_t>(q0) * L.n_head * s.context;
        const uint32_t* pos_sub = s.d_chunk_pos + q0;
        const uint32_t p0 = pos0 + q0;
        if (s.kv_q) {
            if (s.prefill_tile && s.tile_enabled && L.head % 64 == 0 && p0 + len >= kSplitMinPos) {
                if (!attention_tile_cuda(q_sub, nullptr, nullptr, kvq, L.kv_stride, L.n_head, L.n_kv,
                                         L.head, p0, pos_sub, len, s.context, kTileSplits,
                                         s.d_tile_num, s.d_tile_max, s.d_tile_sum, s.d_tile_sc,
                                         gate_sub, out_sub))
                    return false;
            } else if (!attention_q_batch_cuda(q_sub, kvq, L.n_head, L.n_kv, L.head, L.kv_stride,
                                               p0, pos_sub, len, s.context, s.context,
                                               gate_sub, out_sub, sc_sub)) {
                return false;
            }
        } else if (s.prefill_tile && s.tile_enabled && L.head % 4 == 0) {
            if (!attention_tile_cuda(q_sub, kc, vc, nullptr, 0, L.n_head, L.n_kv, L.head, p0,
                                     pos_sub, len, s.context, kTileSplits, s.d_tile_num,
                                     s.d_tile_max, s.d_tile_sum, s.d_tile_sc, gate_sub, out_sub)) {
                return false;
            }
        } else if (!attention_batch_cuda(q_sub, kc, vc, L.n_head, L.n_kv, L.head, p0,
                                         pos_sub, len, s.context, s.context, gate_sub,
                                         out_sub, sc_sub)) {
            return false;
        }
    }
    {
        ProfScope prof_q(s, PROF_GQUANT);
        if (!hadamard_fold_q8_batch_cuda(s.d_obuf8, heads, L.so, s.hm.block_size, s.d_aq8,
                                         s.d_ad8, n)) {
            return false;
        }
    }
    if (!gemm_chunk(s, L.wo_attn, heads, s.hidden, s.d_dn8, n))
        return false;
    if (!add_batch_cuda(in, s.d_dn8, out, s.hidden, n)) return false;
    return chunk_ffn(s, L, out, n);
}

// Прогоняет до 8 токенов; логиты считаются только по последнему токену чанка.
// Стек слоёв чанка: вход уже лежит в s.d_x8, результат - по указателю hidden_out.
bool chunk_stack(Session& s, uint32_t n, uint32_t pos0, uint32_t b, float** hidden_out) {
    if (!activate(s)) return false;
    if (n == 0 || n > kChunk) {
        s.err = "bad chunk size";
        return false;
    }
    for (uint32_t t = 0; t < n; ++t) s.host_chunk_pos[t] = pos0 + t;
    if (cudaMemcpyAsync(s.d_chunk_pos, s.host_chunk_pos, n * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, s.stream) != cudaSuccess) {
        s.err = "chunk pos upload failed";
        return false;
    }
    float* in = s.d_x8;
    float* out = s.d_o8;
    for (size_t i = 0; i < s.layers.size(); ++i) {
        Layer& L = s.layers[i];
        if (!layer_acquire(s, i)) return false;
        const bool ok = L.attn ? chunk_attn(s, L, in, out, n, pos0, b)
                               : chunk_ssm(s, L, in, out, n, pos0, b);
        if (!ok) {
            s.err = "chunk layer " + std::to_string(i) + " failed";
            return false;
        }
        layer_dirty(s, i);
        std::swap(in, out);
    }
    *hidden_out = in;
    return true;
}

static bool prefill_chunk_body(Session&, const std::vector<int>&, uint32_t, uint32_t*, bool, uint32_t);
bool prefill_chunk(Session& s, const std::vector<int>& toks, uint32_t pos0, uint32_t* pos_after,
                   bool want_logits, uint32_t b) {
    bool ok = false;
    {
        ProfScope root(s, PROF_MISC);
        ok = prefill_chunk_body(s, toks, pos0, pos_after, want_logits, b);
    }
    prof_chunk_end(s);
    if (!ok) return false;
    if (want_logits) prof_report(s);
    return true;
}

static bool prefill_chunk_body(Session& s, const std::vector<int>& toks, uint32_t pos0,
                              uint32_t* pos_after, bool want_logits, uint32_t b) {
    const uint32_t n = static_cast<uint32_t>(toks.size());
    if (n == 0 || n > kChunk) {
        s.err = "bad chunk size";
        return false;
    }
    if (!activate(s)) return false;
    for (uint32_t t = 0; t < n; ++t) {
        if (!embed(s, toks[t], s.d_x8 + static_cast<uint64_t>(t) * s.hidden)) {
            s.err = "embedding failed";
            return false;
        }
    }
    float* in = nullptr;
    const bool saved_tile = s.prefill_tile;
    s.prefill_tile = s.tile_enabled;
    const bool stack_ok = chunk_stack(s, n, pos0, b, &in);
    s.prefill_tile = saved_tile;
    if (!stack_ok) return false;
    if (want_logits) {
        if (!head_gpu(s, in + static_cast<uint64_t>(n - 1) * s.hidden)) {
            s.err = "head failed";
            return false;
        }
        if (!head_read(s)) {
            s.err = "logits read failed";
            return false;
        }
    }
    if (pos_after) *pos_after = pos0 + n;
    return true;
}
// --- Срез 5: шаг B независимых последовательностей, веса читаются один раз. ---

bool set_pos_batch(Session& s, const uint32_t* poss, uint32_t n) {
    if (cudaMemcpyAsync(s.d_pos_b, poss, static_cast<size_t>(n) * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, s.stream) != cudaSuccess) {
        s.err = "batch pos upload failed";
        return false;
    }
    return true;
}


// Параллельные ветки шага: main и aux стартуют после общей точки fork и
// сходятся в join. Значения не меняются, меняется только порядок исполнения.
bool aux_fork(Session& s) {
    if (!s.aux) return true;
    if (cudaEventRecord(s.ev_ready, s.stream) != cudaSuccess ||
        cudaStreamWaitEvent(s.aux, s.ev_ready, 0) != cudaSuccess) {
        s.err = "aux fork failed";
        return false;
    }
    return true;
}

bool aux_join(Session& s) {
    rt_set_stream(s.stream);
    if (!s.aux) return true;
    if (cudaEventRecord(s.ev_done, s.aux) != cudaSuccess ||
        cudaStreamWaitEvent(s.stream, s.ev_done, 0) != cudaSuccess) {
        s.err = "aux join failed";
        return false;
    }
    return true;
}

bool batch_ffn(Session& s, Layer& L, float* x, uint32_t n) {
    if (!copy_dev(s.d_post8, x, static_cast<size_t>(n) * s.hidden)) return false;
    if (!rms_inv_batch_cuda(s.d_post8, s.hidden, s.eps, s.d_inv8, n, s.hidden)) return false;
    if (!hadamard_fold_q8_scaled_batch_cuda(s.d_post8, s.hidden, L.sh, L.pn, s.d_inv8,
                                            s.hm.block_size, s.d_aq8, s.d_ad8, n)) {
        return false;
    }
    if (!aux_fork(s)) return false;
    rt_set_stream(s.aux);
    const bool up_ok =
        matvec_ptq1_gemm_cuda(L.fup, s.hidden, L.ffn, s.d_aq8, s.d_ad8, s.d_u8, n);
    rt_set_stream(s.stream);
    if (!up_ok) return false;
    if (!matvec_ptq1_gemm_cuda(L.fgt, s.hidden, L.ffn, s.d_aq8, s.d_ad8, s.d_g8, n)) return false;
    if (!aux_join(s)) return false;
    if (!swiglu_batch_cuda(s.d_g8, s.d_u8, s.d_s8, L.ffn, n)) return false;
    if (!hadamard_fold_q8_batch_cuda(s.d_s8, L.ffn, L.sf, s.hm.block_size, s.d_aq8, s.d_ad8, n))
        return false;
    if (!matvec_ptq1_gemm_cuda(L.fdn, L.ffn, s.hidden, s.d_aq8, s.d_ad8, s.d_dn8, n)) return false;
    return add_batch_cuda(x, s.d_dn8, x, s.hidden, n);
}

bool batch_ssm(Session& s, Layer& L, float* x, uint32_t n) {
    if (!copy_dev(s.d_post8, x, static_cast<size_t>(n) * s.hidden)) return false;
    if (!rms_norm_heads_batch_cuda(s.d_post8, 1, s.hidden, L.an, s.eps, n, s.hidden))
        return false;
    if (!matvec_alpha_beta_decay_batch_cuda(L.wa, L.wb, s.hidden, L.hv, s.d_post8, L.dt, L.da,
                                            s.d_dec8, s.d_bet8, n)) {
        return false;
    }
    if (!hadamard_fold_q8_batch_cuda(s.d_post8, s.hidden, L.sh, s.hm.block_size, s.d_aq8,
                                     s.d_ad8, n)) {
        return false;
    }
    if (!aux_fork(s)) return false;
    rt_set_stream(s.aux);
    const bool wg_ok = matvec_ptq1_gemm_cuda(L.wg, s.hidden, L.inner, s.d_aq8, s.d_ad8, s.d_r8, n);
    rt_set_stream(s.stream);
    if (!wg_ok) return false;
    if (!matvec_ptq1_gemm_cuda(L.wqkv, s.hidden, L.conv_out, s.d_aq8, s.d_ad8, s.d_p8, n))
        return false;
    if (!aux_join(s)) return false;
    if (!conv_silu_batch_cuda(s.d_p8, L.cw, hist_of(L, 0), s.d_pos_b, s.d_s8, L.conv_out, n,
                              L.state_floats + L.hist_floats, s.active_mask)) {
        return false;
    }
    if (!l2_norm_batch_cuda(s.d_s8, 2 * L.hk, L.s, n, L.conv_out)) return false;
    if (!gdn_step_batch_cuda(state_of(L, 0), L.s, L.hk, L.hv, s.d_s8, s.d_dec8, s.d_bet8,
                             s.d_obuf8, n, L.state_floats + L.hist_floats, L.conv_out, s.active_mask)) {
        return false;
    }
    if (!gdn_gate_batch_cuda(s.d_obuf8, s.d_r8, L.gn, s.d_s8, L.hv, L.hk, L.s, s.eps, n))
        return false;
    if (!hadamard_fold_q8_batch_cuda(s.d_s8, L.inner, L.si, s.hm.block_size, s.d_aq8,
                                     s.d_ad8, n)) {
        return false;
    }
    if (!matvec_ptq1_gemm_cuda(L.wo_ssm, L.inner, s.hidden, s.d_aq8, s.d_ad8, s.d_dn8, n))
        return false;
    if (!add_batch_cuda(x, s.d_dn8, x, s.hidden, n)) return false;
    return batch_ffn(s, L, x, n);
}

bool batch_attn(Session& s, Layer& L, float* x, uint32_t n) {
    const uint32_t heads = L.n_head * L.head;
    if (!copy_dev(s.d_post8, x, static_cast<size_t>(n) * s.hidden)) return false;
    if (!rms_inv_batch_cuda(s.d_post8, s.hidden, s.eps, s.d_inv8, n, s.hidden)) return false;
    if (!hadamard_fold_q8_scaled_batch_cuda(s.d_post8, s.hidden, L.sh, L.an, s.d_inv8,
                                            s.hm.block_size, s.d_aq8, s.d_ad8, n)) {
        return false;
    }
    if (!aux_fork(s)) return false;
    rt_set_stream(s.aux);
    const bool k_ok = matvec_ptq1_gemm_cuda(L.wk, s.hidden, L.kv_out, s.d_aq8, s.d_ad8, s.d_r8, n);
    const bool v_ok = matvec_ptq1_gemm_cuda(L.wv, s.hidden, L.kv_out, s.d_aq8, s.d_ad8, s.d_s8, n);
    rt_set_stream(s.stream);
    if (!k_ok || !v_ok) return false;
    if (!matvec_ptq1_gemm_cuda(L.wq, s.hidden, L.q_out, s.d_aq8, s.d_ad8, s.d_p8, n)) return false;
    if (!aux_join(s)) return false;
    if (!split_qgate_batch_cuda(s.d_p8, L.n_head, L.head, s.d_q8, s.d_gate8, n)) return false;
    if (!rms_norm_heads_batch_cuda(s.d_q8, L.n_head, L.head, L.qn, s.eps, n, heads)) return false;
    if (!rope_batch_cuda(s.d_q8, L.n_head, L.head, L.n_rot, s.d_pos_b, s.rope_base, n, heads))
        return false;
    if (!rms_norm_heads_batch_cuda(s.d_r8, L.n_kv, L.head, L.kn, s.eps, n, L.kv_out))
        return false;
    if (!rope_batch_cuda(s.d_r8, L.n_kv, L.head, L.n_rot, s.d_pos_b, s.rope_base, n, L.kv_out))
        return false;
    if (s.kv_q) {
        if (!kv_store_q_batch_cuda(s.d_r8, s.d_s8, L.n_kv, L.head, L.kvq, L.kv_stride,
                                   L.kvq_bytes, s.d_pos_b, s.context, n, s.active_mask)) {
            return false;
        }
        if (s.split_enabled && s.d_split_num) {
            for (uint32_t b = 0; b < n; ++b) {
                const size_t hh = static_cast<size_t>(b) * L.n_head * L.head;
                const uint64_t cb = static_cast<uint64_t>(b) * L.kvq_bytes;
                if (!attention_split_q_cuda(
                        s.d_q8 + hh, L.kvq + cb, L.n_head, L.n_kv, L.head, L.kv_stride,
                        s.d_pos_b + b, s.context, s.context, kSplitWays,
                        s.d_scores8 + static_cast<size_t>(b) * s.n_head_max * s.context,
                        s.d_split_num, s.d_split_max, s.d_split_sum, s.d_gate8 + hh,
                        s.d_obuf8 + hh))
                    return false;
            }
        } else if (!attention_q_seq_batch_cuda(s.d_q8, L.kvq, L.n_head, L.n_kv, L.head,
                                               L.kv_stride, L.kvq_bytes, s.d_pos_b, s.context,
                                               s.context, s.d_gate8, s.d_obuf8, s.d_scores8, n)) {
            return false;
        }
    } else {
        if (!kv_store_batch_cuda(s.d_r8, s.d_s8, L.n_kv, L.head, L.kc, L.vc, L.kv_elems,
                                 s.d_pos_b, s.context, n, s.active_mask)) {
            return false;
        }
        if (s.split_enabled && s.d_split_num) {
            // В пакете граф захватывается один раз, host_pos на replay не меняется:
            // выбираем coalesced split-K по доступности буферов, иначе длинный
            // контекст replay пойдёт через несплитовое ядро.
            for (uint32_t b = 0; b < n; ++b) {
                const size_t hh = static_cast<size_t>(b) * L.n_head * L.head;
                if (!attention_split_cuda(
                        s.d_q8 + hh, L.kc + static_cast<uint64_t>(b) * L.kv_elems,
                        L.vc + static_cast<uint64_t>(b) * L.kv_elems, L.n_head, L.n_kv, L.head,
                        s.d_pos_b + b, s.context, s.context, kSplitWays,
                        s.d_scores8 + static_cast<size_t>(b) * s.n_head_max * s.context,
                        s.d_split_num, s.d_split_max, s.d_split_sum, s.d_gate8 + hh,
                        s.d_obuf8 + hh))
                    return false;
            }
        } else if (!attention_seq_batch_cuda(s.d_q8, L.kc, L.vc, L.n_head, L.n_kv, L.head,
                                             L.kv_elems, s.d_pos_b, s.context, s.context,
                                             s.d_gate8, s.d_obuf8, s.d_scores8, n)) {
            return false;
        }
    }
    if (!hadamard_fold_q8_batch_cuda(s.d_obuf8, heads, L.so, s.hm.block_size, s.d_aq8, s.d_ad8,
                                     n)) {
        return false;
    }
    if (!matvec_ptq1_gemm_cuda(L.wo_attn, heads, s.hidden, s.d_aq8, s.d_ad8, s.d_dn8, n))
        return false;
    if (!add_batch_cuda(x, s.d_dn8, x, s.hidden, n)) return false;
    return batch_ffn(s, L, x, n);
}

bool head_batch(Session& s, const float* d_hidden, uint32_t n) {
    if (!copy_dev(s.d_post8, d_hidden, static_cast<size_t>(n) * s.hidden)) return false;
    if (!rms_norm_heads_batch_cuda(s.d_post8, 1, s.hidden, s.d_on, s.eps, n, s.hidden))
        return false;
    if (!hadamard_fold_q8_batch_cuda(s.d_post8, s.hidden, s.d_sh, s.hm.block_size, s.d_aq8,
                                     s.d_ad8, n)) {
        return false;
    }
    if (!matvec_ptq1_gemm_cuda(s.d_ow, s.hidden, s.vocab, s.d_aq8, s.d_ad8, s.d_logits8, n))
        return false;
    if (!argmax_batch_cuda(s.d_logits8, s.vocab, n, s.d_arg8)) return false;
    if (cudaMemcpyAsync(s.host_arg.data(), s.d_arg8, static_cast<size_t>(n) * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, s.stream) != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}

bool batch_layers(Session& s, uint32_t n) {
    if (!activate(s)) return false;
    for (size_t i = 0; i < s.layers.size(); ++i) {
        Layer& L = s.layers[i];
        if (!layer_acquire(s, i)) return false;
        const bool ok = L.attn ? batch_attn(s, L, s.d_x8, n) : batch_ssm(s, L, s.d_x8, n);
        if (!ok) {
            s.err = "batch layer " + std::to_string(i) + " failed";
            return false;
        }
        layer_dirty(s, i);
    }
    return true;
}

// PP=2: сдвиг состояния на rows последовательностей внутри общего отрезка арены.
// Нужен, чтобы ядро группы видело строки 0..n-1 как последовательности rows..rows+n-1.
void shift_state(Session& s, int64_t rows) {
    for (Layer& L : s.layers) {
        if (L.attn) {
            if (L.kvq) {
                L.kvq += rows * static_cast<int64_t>(L.kvq_bytes);
            } else {
                L.kc += rows * static_cast<int64_t>(L.kv_elems);
                L.vc += rows * static_cast<int64_t>(L.kv_elems);
            }
        } else {
            const int64_t off = rows * static_cast<int64_t>(L.state_floats + L.hist_floats);
            L.state += off;
            L.hist += off;
        }
    }
}

// Граф одной группы PP=2: адреса состояния сдвинуты на group * rows и запечены в граф.
bool capture_group_graph(Session& s, uint32_t group, uint32_t rows) {
    if (!activate(s)) return false;
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) {
        s.err = "group graph: sync failed";
        return false;
    }
    cudaGraph_t raw = nullptr;
    if (cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        s.err = "group graph: begin failed";
        return false;
    }
    if (group) shift_state(s, static_cast<int64_t>(group) * rows);
    const bool ok = batch_layers(s, rows);
    if (group) shift_state(s, -static_cast<int64_t>(group) * rows);
    const cudaError_t end = cudaStreamEndCapture(s.stream, &raw);
    if (!ok) return false;
    if (end != cudaSuccess || !raw) {
        s.err = std::string("group graph: end failed: ") + cudaGetErrorString(end);
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst = cudaGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
    cudaGraphDestroy(raw);
    if (inst != cudaSuccess || !exec) {
        s.err = std::string("group graph: instantiate failed: ") + cudaGetErrorString(inst);
        return false;
    }
    s.group_graph[group] = exec;
    return true;
}

bool launch_group(Session& s, uint32_t group) {
    if (!s.group_graph[group]) {
        s.err = "pp2 group graph missing";
        return false;
    }
    if (cudaGraphLaunch(s.group_graph[group], s.stream) != cudaSuccess) {
        s.err = "pp2 group launch failed";
        return false;
    }
    return true;
}

// Граф батчевого стека: адреса состояния и буферов фиксированы, позиции и токены
// приходят до replay. В streaming арене адреса run меняются, поэтому граф запрещён.
bool capture_batch_graph(Session& s) {
    if (!activate(s)) return false;
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) {
        s.err = "batch graph: sync failed";
        return false;
    }
    cudaGraph_t raw = nullptr;
    if (cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        s.err = "batch graph: begin failed";
        return false;
    }
    const bool ok = batch_layers(s, s.batch);
    const cudaError_t end = cudaStreamEndCapture(s.stream, &raw);
    if (!ok) return false;
    if (end != cudaSuccess || !raw) {
        s.err = std::string("batch graph: end failed: ") + cudaGetErrorString(end);
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst = cudaGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
    cudaGraphDestroy(raw);
    if (inst != cudaSuccess || !exec) {
        s.err = std::string("batch graph: instantiate failed: ") + cudaGetErrorString(inst);
        return false;
    }
    s.batch_graph = exec;
    return true;
}

// Половина стека без головы: replay графа или прямой проход.
bool batch_step(Session& s, uint32_t n) {
    if (!activate(s)) return false;
    if (s.batch_graph && n == s.batch && s.active_mask == ~0u) {
        if (cudaGraphLaunch(s.batch_graph, s.stream) != cudaSuccess) {
            s.err = "batch graph launch failed";
            return false;
        }
        return true;
    }
    return batch_layers(s, n);
}

struct MaskRestore {
    Session& s;
    ~MaskRestore() { s.active_mask = ~0u; }
};

bool decode_batch(Session& s, const int* toks, const uint32_t* poss, uint32_t n,
                  uint32_t active_mask = ~0u) {
    s.active_mask = active_mask;
    MaskRestore mask_restore{s};
    if (n == 0 || n > s.batch || n > kChunk) {
        s.err = "bad batch size";
        return false;
    }
    if (!activate(s)) return false;
    if (!set_pos_batch(s, poss, n)) return false;
    for (uint32_t t = 0; t < n; ++t) {
        if (!embed(s, toks[t], s.d_x8 + static_cast<uint64_t>(t) * s.hidden)) {
            s.err = "embedding failed";
            return false;
        }
    }
    if (!batch_step(s, n)) return false;
    return head_batch(s, s.d_x8, n);
}
// Слой-стек на устройстве; embed и чтение логитов остаются снаружи, в граф не входят.
bool forward_layers(Session& s, const float** hidden_out) {
    float* in = s.d_x;
    float* out = s.d_out;
    for (size_t i = 0; i < s.layers.size(); ++i) {
        Layer& L = s.layers[i];
        if (!layer_acquire(s, i)) return false;
        const bool ok = L.attn ? run_attn(s, L, in, out) : run_ssm(s, L, in, out);
        if (!ok) { s.err = "layer " + std::to_string(i) + " failed"; return false; }
        layer_dirty(s, i);
        std::swap(in, out);
    }
    *hidden_out = in;
    return true;
}

bool capture_step_graph(Session& s, bool split) {
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) {
        s.err = "stream sync before capture failed";
        return false;
    }
    cudaGraph_t raw = nullptr;
    if (cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        s.err = "graph capture begin failed";
        return false;
    }
    const uint32_t saved_pos = s.host_pos;
    const bool saved_force = s.split_force;
    s.split_force = split;
    if (split) s.host_pos = s.context > kSplitMinPos ? kSplitMinPos : s.context - 1;
    const float* hidden = nullptr;
    const bool ok = forward_layers(s, &hidden) && head_gpu(s, hidden);
    s.split_force = saved_force;
    s.host_pos = saved_pos;
    const cudaError_t end = cudaStreamEndCapture(s.stream, &raw);
    if (!ok) return false;
    if (end != cudaSuccess || !raw) {
        s.err = std::string("graph capture end failed: ") + cudaGetErrorString(end);
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst = cudaGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
    cudaGraphDestroy(raw);
    if (inst != cudaSuccess || !exec) {
        s.err = std::string("graph instantiate failed: ") + cudaGetErrorString(inst);
        return false;
    }
    if (split) {
        if (s.graph_split) cudaGraphExecDestroy(s.graph_split);
        s.graph_split = exec;
    } else {
        s.graph = exec;
    }
    return true;
}

// Один токен: embed, позиция на устройство, реплей графа, логиты на хост.
bool run_token(Session& s, int token, uint32_t pos) {
    if (!embed(s, token, s.d_x)) {
        s.err = "embedding failed";
        return false;
    }
    if (cudaMemcpyAsync(s.d_pos, &pos, sizeof pos, cudaMemcpyHostToDevice, s.stream) !=
        cudaSuccess) {
        s.err = "pos upload failed";
        return false;
    }
    s.host_pos = pos;
    cudaGraphExec_t g = (pos >= kSplitMinPos && s.graph_split) ? s.graph_split : s.graph;
    if (g) {
        if (cudaGraphLaunch(g, s.stream) != cudaSuccess) {
            s.err = "graph launch failed";
            return false;
        }
    } else {
        const float* hidden = nullptr;
        if (!forward_layers(s, &hidden) || !head_gpu(s, hidden)) return false;
    }
    return head_read(s);
}

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// p95/p99 шага декода: сортировка только после петли, на горячем пути нет аллокаций.
double step_percentile(const std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::vector<double> t(v);
    std::sort(t.begin(), t.end());
    size_t i = static_cast<size_t>(std::ceil(p / 100.0 * static_cast<double>(t.size())));
    if (i == 0) i = 1;
    if (i > t.size()) i = t.size();
    return t[i - 1];
}

}  // namespace

// --- M2: снапшот состояния агента на живом слое. -------------------------
// KV не копируется: позиции за pos не читаются, откат - это возврат pos.
size_t ssm_snapshot_bytes(const Session& s) {
    size_t n = 0;
    for (const Layer& L : s.layers) {
        if (!L.attn) n += (L.state_floats + L.hist_floats) * sizeof(float);
    }
    return n;
}

bool ssm_snapshot(Session& s, uint8_t* dst) {
    if (!activate(s)) return false;
    size_t off = 0;
    for (Layer& L : s.layers) {
        if (L.attn) continue;
        const size_t n = (L.state_floats + L.hist_floats) * sizeof(float);
        if (cudaMemcpyAsync(dst + off, state_of(L, 0), n, cudaMemcpyDeviceToDevice, s.stream) !=
            cudaSuccess) {
            s.err = "m2: snapshot failed";
            return false;
        }
        off += n;
    }
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}

bool ssm_restore(Session& s, const uint8_t* src) {
    if (!activate(s)) return false;
    size_t off = 0;
    for (Layer& L : s.layers) {
        if (L.attn) continue;
        const size_t n = (L.state_floats + L.hist_floats) * sizeof(float);
        if (cudaMemcpyAsync(state_of(L, 0), src + off, n, cudaMemcpyDeviceToDevice, s.stream) !=
            cudaSuccess) {
            s.err = "m2: restore failed";
            return false;
        }
        off += n;
    }
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}

// Граф чанка: позиции приходят из device-массива, поэтому один захват на длину
// годится для любого pos0; перед запуском обновляется стабильный host-массив.
bool capture_chunk_graph(Session& s, uint32_t n) {
    if (!activate(s)) return false;
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) {
        s.err = "chunk graph: sync failed";
        return false;
    }
    cudaGraph_t raw = nullptr;
    if (cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        s.err = "chunk graph: begin failed";
        return false;
    }
    float* hidden = nullptr;
    // Verify-чанки идут тем же tile-вниманием, что и prefill: иначе на длинном
    // контексте верификация скатывается в несплитовый batch-скан по всему KV.
    const bool saved_tile = s.prefill_tile;
    s.prefill_tile = s.tile_enabled;
    const bool ok = chunk_stack(s, n, 0, 0, &hidden);
    s.prefill_tile = saved_tile;
    const cudaError_t end = cudaStreamEndCapture(s.stream, &raw);
    if (!ok) return false;
    if (end != cudaSuccess || !raw) {
        s.err = std::string("chunk graph: end failed: ") + cudaGetErrorString(end);
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst = cudaGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
    cudaGraphDestroy(raw);
    if (inst != cudaSuccess || !exec) {
        s.err = std::string("chunk graph: instantiate failed: ") + cudaGetErrorString(inst);
        return false;
    }
    s.chunk_graph[n] = exec;
    s.chunk_hidden[n] = hidden;
    return true;
}

bool launch_chunk(Session& s, uint32_t n, uint32_t pos0, float** hidden) {
    if (n == 0 || n > kChunk) return false;
    if (!s.chunk_graph[n]) return false;
    for (uint32_t t = 0; t < n; ++t) s.host_chunk_pos[t] = pos0 + t;
    if (cudaGraphLaunch(s.chunk_graph[n], s.stream) != cudaSuccess) {
        s.err = "chunk graph launch failed";
        return false;
    }
    *hidden = s.chunk_hidden[n];
    return true;
}

// Прогон чанка без головы: состояние уходит вперёд на toks.size(), логиты не нужны.
bool chunk_advance(Session& s, const std::vector<int>& toks, uint32_t pos0) {
    if (!activate(s)) return false;
    for (uint32_t t = 0; t < toks.size(); ++t) {
        if (!embed(s, toks[t], s.d_x8 + static_cast<uint64_t>(t) * s.hidden)) {
            s.err = "spec: embed failed";
            return false;
        }
    }
    float* hidden = nullptr;
    const uint32_t n = static_cast<uint32_t>(toks.size());
    if (launch_chunk(s, n, pos0, &hidden)) return true;
    return chunk_stack(s, n, pos0, 0, &hidden);
}

// Проверка драфта: argmax после каждого поданного токена. Последний ряд -
// предсказание следующего токена после последнего драфт-токена.
bool verify_chunk(Session& s, const std::vector<int>& toks, uint32_t pos0,
                  std::vector<uint32_t>& arg) {
    if (!activate(s)) return false;
    const uint32_t n = static_cast<uint32_t>(toks.size());
    for (uint32_t t = 0; t < n; ++t) {
        if (!embed(s, toks[t], s.d_x8 + static_cast<uint64_t>(t) * s.hidden)) {
            s.err = "spec: embed failed";
            return false;
        }
    }
    float* hidden = nullptr;
    if (!launch_chunk(s, n, pos0, &hidden) && !chunk_stack(s, n, pos0, 0, &hidden)) return false;
    if (!head_batch(s, hidden, n)) {
        s.err = "spec: head failed";
        return false;
    }
    arg.assign(s.host_arg.begin(), s.host_arg.begin() + n);
    return true;
}

// Кусками по kChunk: проверка и реплей драфта длиннее одного чанка.
bool verify_many(Session& s, const std::vector<int>& toks, uint32_t pos0,
                 std::vector<uint32_t>& arg) {
    arg.clear();
    for (size_t off = 0; off < toks.size(); off += kChunk) {
        const size_t take = std::min<size_t>(kChunk, toks.size() - off);
        std::vector<int> piece(toks.begin() + static_cast<std::ptrdiff_t>(off),
                               toks.begin() + static_cast<std::ptrdiff_t>(off + take));
        std::vector<uint32_t> piece_arg;
        if (!verify_chunk(s, piece, pos0 + static_cast<uint32_t>(off), piece_arg)) return false;
        arg.insert(arg.end(), piece_arg.begin(), piece_arg.end());
    }
    return true;
}

bool advance_many(Session& s, const std::vector<int>& toks, uint32_t pos0) {
    for (size_t off = 0; off < toks.size(); off += kChunk) {
        const size_t take = std::min<size_t>(kChunk, toks.size() - off);
        std::vector<int> piece(toks.begin() + static_cast<std::ptrdiff_t>(off),
                               toks.begin() + static_cast<std::ptrdiff_t>(off + take));
        if (!chunk_advance(s, piece, pos0 + static_cast<uint32_t>(off))) return false;
    }
    return true;
}

// Prompt-lookup: самый длинный суффикс истории, встречавшийся раньше; драфт -
// до k токенов, которые шли за тем вхождением.
std::vector<int> propose_lookup(const std::vector<int>& hist, uint32_t k) {
    const size_t n = hist.size();
    if (n < 2 || k == 0) return {};
    const size_t max_len = std::min<size_t>(n - 1, 24);
    for (size_t len = max_len; len >= 1; --len) {
        bool found = false;
        size_t at = 0;
        for (size_t i = 0; i + len < n; ++i) {
            if (std::equal(hist.begin() + static_cast<std::ptrdiff_t>(i),
                           hist.begin() + static_cast<std::ptrdiff_t>(i + len),
                           hist.end() - static_cast<std::ptrdiff_t>(len))) {
                found = true;
                at = i;
            }
        }
        if (!found) continue;
        const size_t avail = n - (at + len);
        if (avail == 0) continue;
        std::vector<int> out;
        out.reserve(k);
        for (size_t j = 0; j < k; ++j) {
            out.push_back(hist[at + len + (j % avail)]);
        }
        return out;
    }
    return {};
}

int gpu_replay(const char* path, const GpuGenerateParams& p, const std::vector<uint32_t>& steps,
               std::FILE* out) {
    if (p.prompt.empty() || steps.empty()) return 2;
    uint32_t max_steps = 0;
    for (uint32_t k : steps) max_steps = std::max(max_steps, k);
    Session s;
    s.use_arena = p.arena;
    s.arena_mib = p.arena && p.arena_mib ? p.arena_mib : 0;
    s.kv_q = p.kv_q;
    if (!load_model(s, path, 0, p.last_layer, true)) {
        std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
        return 1;
    }
    const uint32_t ctx = p.ctx ? p.ctx
                               : static_cast<uint32_t>(p.prompt.size()) + max_steps + 8;
    if (ctx < p.prompt.size() + max_steps) {
        std::fprintf(stderr, "velart_gpu: ctx too small\n");
        return 2;
    }
    if (!alloc_state(s, ctx)) {
        std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
        return 1;
    }
    if (s.streaming) {
        std::fprintf(stderr, "velart_gpu: replay needs resident state (no streaming arena)\n");
        return 2;
    }
    if (!capture_step_graph(s, false)) {
        std::fprintf(stderr, "velart_gpu: graph capture skipped (%s)\n", s.err.c_str());
        s.err.clear();
    }
    uint32_t pos = 0;
    const uint32_t chunk = p.chunk > 1 ? std::min<uint32_t>(p.chunk, kChunk) : 1;
    size_t done = 0;
    while (done < p.prompt.size()) {
        const size_t take = std::min<size_t>(chunk, p.prompt.size() - done);
        const bool last = done + take == p.prompt.size();
        if (chunk > 1) {
            std::vector<int> part(p.prompt.begin() + static_cast<std::ptrdiff_t>(done),
                                  p.prompt.begin() + static_cast<std::ptrdiff_t>(done + take));
            if (!prefill_chunk(s, part, pos, &pos, last, 0)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
        } else if (!run_token(s, p.prompt[done], pos++)) {
            std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
            return 1;
        }
        done += take;
    }
    const size_t snap_bytes = ssm_snapshot_bytes(s);
    uint8_t* snap = s.dev.alloc<uint8_t>(snap_bytes ? snap_bytes : 1);
    if (!snap || !ssm_snapshot(s, snap)) {
        std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
        return 1;
    }
    const uint32_t pos0 = pos;
    int failures = 0;
    for (uint32_t k : steps) {
        if (k == 0 || pos0 + k > ctx) {
            std::fprintf(stderr, "velart_gpu: replay step %u out of range\n", k);
            return 2;
        }
        if (!ssm_restore(s, snap)) {  // каждый k стартует от одной и той же базы
            std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
            return 1;
        }
        std::vector<int> toks;
        toks.reserve(k);
        uint32_t at = pos0;
        for (uint32_t i = 0; i < k; ++i) {
            const int t = static_cast<int>(argmax(s.host_logits));
            toks.push_back(t);
            if (!run_token(s, t, at++)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
        }
        const std::vector<float> direct = s.host_logits;
        const uint32_t direct_id = argmax(direct);
        if (!ssm_restore(s, snap)) {
            std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
            return 1;
        }
        at = pos0;
        for (int t : toks) {
            if (!run_token(s, t, at++)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
        }
        const bool equal = s.host_logits == direct && argmax(s.host_logits) == direct_id;
        std::fprintf(out, "conv_replay step=%u equal=%d argmax=%u\n", k, equal ? 1 : 0,
                     argmax(s.host_logits));
        if (!equal) ++failures;
    }
    return failures == 0 ? 0 : 1;
}

int gpu_generate(const char* path, const GpuGenerateParams& p, std::FILE* out) {
    if (p.prompt.empty() || p.max_new < 1) {
        std::fprintf(stderr, "velart_gpu: prompt and max_new >= 1 required\n");
        return 2;
    }
    Session s;
    s.use_arena = p.arena;
    s.arena_mib = p.arena && p.arena_mib ? p.arena_mib : 0;
    s.kv_q = p.kv_q;
    const double t_load0 = now_ms();
    if (!load_model(s, path, 0, p.last_layer, true)) {
        std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
        return 1;
    }
    const uint32_t ctx = p.ctx ? p.ctx
                               : static_cast<uint32_t>(p.prompt.size() +
                                                       static_cast<size_t>(p.max_new) + 8);
    if (ctx < p.prompt.size() + static_cast<size_t>(p.max_new)) {
        std::fprintf(stderr, "velart_gpu: ctx too small\n");
        return 2;
    }
    if (!alloc_state(s, ctx)) {
        std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
        return 1;
    }
    const double load_ms = now_ms() - t_load0;

    int eos = -1;
    if (const GgufKv* e = s.g.find_kv("tokenizer.ggml.eos_token_id");
        e && e->kind == GgufKv::Kind::Int) {
        eos = static_cast<int>(e->u);
    }
    const GgufKv* tk = s.g.find_kv("tokenizer.ggml.tokens");

    // Если драйвер не умеет захват, работаем прямыми запусками: это медленнее, но верно.
    // Streaming-арена двигает адреса состояния между шагами, поэтому граф запрещён.
    if (s.streaming) {
        std::fprintf(stderr, "velart_gpu: graph skipped (arena streaming)\n");
    } else if (!capture_step_graph(s, false)) {
        std::fprintf(stderr, "velart_gpu: graph capture skipped (%s)\n", s.err.c_str());
        s.err.clear();
    } else if (s.split_enabled && !capture_step_graph(s, true)) {
        std::fprintf(stderr, "velart_gpu: split graph skipped (%s)\n", s.err.c_str());
        s.err.clear();
    }
    uint32_t spec_k = std::min<uint32_t>(p.spec_k, 31);
    if (spec_k && s.streaming) {
        std::fprintf(stderr, "velart_gpu: spec disabled (arena streaming moves state)\n");
        spec_k = 0;
    }
    if (spec_k) {
        const uint32_t max_n = std::min<uint32_t>(kChunk, spec_k + 1);
        for (uint32_t n = 1; n <= max_n; ++n) {
            if (!capture_chunk_graph(s, n)) {
                std::fprintf(stderr, "velart_gpu: chunk graph skipped (%s)\n", s.err.c_str());
                s.err.clear();
                for (uint32_t m = 1; m <= max_n; ++m) {
                    if (s.chunk_graph[m]) {
                        cudaGraphExecDestroy(s.chunk_graph[m]);
                        s.chunk_graph[m] = nullptr;
                    }
                }
                break;
            }
        }
    }
    uint32_t pos = 0;
    const double t0 = now_ms();
    const uint32_t chunk = p.chunk > 1 ? std::min<uint32_t>(p.chunk, kChunk) : 1;
    size_t done = 0;
    while (done < p.prompt.size()) {
        const size_t take = std::min<size_t>(chunk, p.prompt.size() - done);
        const bool last = done + take == p.prompt.size();
        if (chunk > 1) {
            std::vector<int> part(p.prompt.begin() + static_cast<std::ptrdiff_t>(done),
                                  p.prompt.begin() + static_cast<std::ptrdiff_t>(done + take));
            if (!prefill_chunk(s, part, pos, &pos, last, 0)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
        } else if (!run_token(s, p.prompt[done], pos++)) {
            std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
            return 1;
        }
        done += take;
    }
    uint32_t id = argmax(s.host_logits);
    const double t1 = now_ms();
    int gen = 0;
    std::vector<int> hist(p.prompt.begin(), p.prompt.end());
    auto emit = [&](uint32_t tid) -> bool {
        std::string text;
        if (tk && tid < tk->strs.size()) text = tk->strs[tid];
        std::fprintf(out, "token %u \"%s\"\n", tid, text.c_str());
        std::fflush(out);
        hist.push_back(static_cast<int>(tid));
        ++gen;
        return ((eos >= 0 && static_cast<int>(tid) == eos) || gen >= p.max_new);
    };
    uint32_t spec_cool = 0;  // после серии нулевых принятий - обычный greedy
    uint32_t spec_bad = 0;
    bool spec_off = false;   // низкий acceptance: дальше не тратим verify
    size_t spec_rounds = 0;
    size_t spec_prop = 0;
    size_t spec_acc = 0;
    size_t spec_fb = 0;
    const size_t snap_bytes = spec_k ? ssm_snapshot_bytes(s) : 0;
    uint8_t* snap = snap_bytes ? s.dev.alloc<uint8_t>(snap_bytes) : nullptr;
    std::vector<uint32_t> arg;
    // Профиль spec-раунда: propose/snapshot/verify/restore/advance. Только под env.
    const char* prof_env = std::getenv("VELA_SPEC_PROF");
    const bool spec_prof =
        spec_k != 0 && prof_env && *prof_env && std::strcmp(prof_env, "0") != 0;
    cudaEvent_t spe0 = nullptr, spe1 = nullptr;
    if (spec_prof) {
        cudaEventCreate(&spe0);
        cudaEventCreate(&spe1);
    }
    double t_prop = 0.0, t_snap = 0.0, t_ver = 0.0, t_res = 0.0, t_adv = 0.0;
    size_t n_ver = 0;
    auto timed = [&](auto&& fn, double& acc) -> bool {
        if (!spec_prof) return fn();
        cudaEventRecord(spe0, s.stream);
        const bool ok = fn();
        cudaEventRecord(spe1, s.stream);
        cudaEventSynchronize(spe1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, spe0, spe1);
        acc += ms;
        return ok;
    };
    const char* trace_env = std::getenv("VELA_TRACE_STEPS");
    const bool trace_steps = trace_env && *trace_env && std::strcmp(trace_env, "0") != 0;
    std::vector<double> step_ms;
    if (trace_steps) step_ms.reserve(p.max_new);
    bool stop = emit(id);
    while (!stop) {
        if (spec_k == 0) {
            const uint32_t step_pos = pos;
            const double st0 = now_ms();
            if (!run_token(s, static_cast<int>(id), pos++)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
            if (trace_steps) {
                const double dt = now_ms() - st0;
                step_ms.push_back(dt);
                std::fprintf(stderr, "step pos=%u ms=%.3f\n", step_pos, dt);
            }
            id = argmax(s.host_logits);
            stop = emit(id);
            continue;
        }
        std::vector<int> prop;
        if (spec_off || spec_cool) {
            if (spec_cool) --spec_cool;
        } else {
            auto do_prop = [&]() {
                prop = propose_lookup(hist, spec_k);
                return true;
            };
            timed(do_prop, t_prop);
            // Драфт из одного токена не окупает verify: шаг и так один токен.
            if (prop.size() < 2) prop.clear();
        }
        if (prop.empty() || pos + 1 + prop.size() > ctx || !snap) {
            if (!run_token(s, static_cast<int>(id), pos++)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
            id = argmax(s.host_logits);
            stop = emit(id);
            continue;
        }
        const uint32_t pos0 = pos;
        std::vector<int> draft;
        draft.reserve(1 + prop.size());
        draft.push_back(static_cast<int>(id));
        draft.insert(draft.end(), prop.begin(), prop.end());
        auto do_snap = [&]() { return ssm_snapshot(s, snap); };
        auto do_ver = [&]() { return verify_many(s, draft, pos0, arg); };
        if (!timed(do_snap, t_snap) || !timed(do_ver, t_ver)) {
            std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
            return 1;
        }
        n_ver += draft.size();
        ++spec_rounds;
        spec_prop += prop.size();
        uint32_t acc = 0;
        while (acc < prop.size() && prop[acc] == static_cast<int>(arg[acc])) ++acc;
        spec_acc += acc;
        if (spec_rounds >= 3 && spec_acc * 2 < spec_prop) spec_off = true;
        if (acc == 0) {
            if (++spec_bad >= 2) {
                spec_cool = 8;
                spec_bad = 0;
            }
        } else {
            spec_bad = 0;
        }
        if (acc == 0) {
            ++spec_fb;
            auto do_res = [&]() { return ssm_restore(s, snap); };
            if (!timed(do_res, t_res)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
            pos = pos0;
            if (!run_token(s, static_cast<int>(id), pos++)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
            id = argmax(s.host_logits);
            stop = emit(id);
            continue;
        }
        if (acc < prop.size()) {
            auto do_res2 = [&]() { return ssm_restore(s, snap); };
            if (!timed(do_res2, t_res)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
            std::vector<int> commit(draft.begin(),
                                    draft.begin() + static_cast<std::ptrdiff_t>(acc + 1));
            auto do_adv = [&]() { return advance_many(s, commit, pos0); };
            if (!timed(do_adv, t_adv)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
        }
        pos = pos0 + acc + 1;
        for (uint32_t i = 0; i < acc && !stop; ++i) stop = emit(static_cast<uint32_t>(prop[i]));
        if (stop) break;
        id = arg[acc];
        stop = emit(id);
    }
    const double t2 = now_ms();
    if (trace_steps && !step_ms.empty()) {
        std::vector<double> sorted = step_ms;
        std::sort(sorted.begin(), sorted.end());
        const size_t n = sorted.size();
        std::fprintf(stderr, "step_stats n=%zu p50=%.3f p95=%.3f\n", n, sorted[n / 2],
                     sorted[std::min(n - 1, (n * 95) / 100)]);
    }
    const double ttft = t1 - t0;
    const double decode = t2 - t1;
    const double tps = gen > 1 && decode > 0.0 ? (gen - 1) * 1000.0 / decode : 0.0;
    if (spec_prof) {
        const double sum = t_prop + t_snap + t_ver + t_res + t_adv;
        std::fprintf(stderr,
                     "spec_timing propose=%.1f snapshot=%.1f verify=%.1f restore=%.1f "
                     "advance=%.1f total=%.1f ms rounds=%zu verify_tokens=%zu\n",
                     t_prop, t_snap, t_ver, t_res, t_adv, sum, spec_rounds, n_ver);
        cudaEventDestroy(spe0);
        cudaEventDestroy(spe1);
    }
    if (spec_k) {
        std::fprintf(stderr, "spec rounds=%zu proposed=%zu accepted=%zu fallback=%zu k=%u\n",
                     spec_rounds, spec_prop, spec_acc, spec_fb, spec_k);
    }
    std::fprintf(stderr,
                 "gpu_session layers=0..%zu ctx=%u load_ms=%.1f ttft_ms=%.1f tokens=%d "
                 "decode_ms=%.1f decode_tok_s=%.2f arena_faults=%llu arena_evicts=%llu\n",
                 s.layers.size() - 1, ctx, load_ms, ttft, gen, decode, tps,
                 static_cast<unsigned long long>(s.arena ? s.arena->faults() : 0),
                 static_cast<unsigned long long>(s.arena ? s.arena->evictions() : 0));
    s.g.close();
    return 0;
}

// Сброс рекуррентного состояния слота перед допуском нового агента:
// SSM/GDN state и conv-история. KV не чистим: attention маскирует kp > qpos,
// prefill перезаписывает [0,len), хвост старого KV не читается.
bool reset_slot_state(Session& s, uint32_t b) {
    for (size_t i = 0; i < s.layers.size(); ++i) {
        Layer& L = s.layers[i];
        if (L.attn) continue;
        if (s.streaming && !layer_acquire(s, i)) return false;
        const size_t bytes = (L.state_floats + L.hist_floats) * sizeof(float);
        if (cudaMemsetAsync(state_of(L, b), 0, bytes, s.stream) != cudaSuccess) {
            s.err = "reset_slot_state: memset failed";
            return false;
        }
        if (s.streaming) layer_dirty(s, i);
    }
    return true;
}

// Незавершённый prefill слота: между шагами планировщика хранит позицию,
// восстановленный hit и открытые события замера.
struct Pending {
    bool active = false;
    bool restored = false;
    uint32_t at = 0;
    uint32_t cache_hit = 0;
    uint32_t tail_tokens = 0;
    double t_begin = 0.0;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    cudaEvent_t ev2 = nullptr;
};

// Подготовка prefill: сброс состояния, lookup/restore prefix-cache, свой KV-лейаут.
bool prefill_begin(Session& s, const std::vector<int>& pr, uint32_t b, PrefixCache* cache,
                   Pending& q) {
    q = Pending{};
    if (!reset_slot_state(s, b)) return false;
    q.t_begin = now_ms();
    if (!cache) return true;
    cudaEventCreate(&q.ev0);
    cudaEventCreate(&q.ev1);
    cudaEventCreate(&q.ev2);
    cudaEventRecord(q.ev0, s.stream);
    PrefixCkpt* ck = cache->get(pr, &q.cache_hit);
    if (q.cache_hit >= pr.size()) q.cache_hit = 0;
    PrefixCkpt remote;
    uint32_t rpos = 0;
    const bool have_remote = cache->xproc_enabled() && q.cache_hit < pr.size() &&
                             xproc_find(*cache, s, pr, remote, &rpos, q.cache_hit, s.err);
    if (have_remote && (q.cache_hit == 0 || rpos > q.cache_hit)) {
        if (!restore_state(s, b, remote, s.err)) return false;
        std::vector<int> pre(pr.begin(), pr.begin() + static_cast<std::ptrdiff_t>(rpos));
        cache->put(pre, std::move(remote));
        q.cache_hit = rpos;
        q.restored = true;
    } else if (ck && q.cache_hit > 0 && q.cache_hit < pr.size()) {
        if (!cache->ensure(*ck)) {
            s.err = "ckpt: L3 prefetch failed";
            return false;
        }
        if (!restore_state(s, b, *ck, s.err)) return false;
        q.restored = true;
    } else {
        q.cache_hit = 0;
    }
    if (q.restored && q.cache_hit > 0) q.at = q.cache_hit;
    if (!q.restored && s.shared_kv) {
        for (size_t li = 0; li < s.layers.size(); ++li) {
            if (s.layers[li].attn && !kv_layout_own(s, li, b)) return false;
        }
    }
    q.tail_tokens = static_cast<uint32_t>(pr.size() - q.at);
    cudaEventRecord(q.ev1, s.stream);
    return true;
}

// Ровно один чанк prefill. На последнем чанке - argmax и печать замеров.
bool prefill_step(Session& s, const std::vector<int>& pr, uint32_t b, PrefixCache* cache,
                  uint32_t ckpt_stride, Pending& q, bool* finished, int* first_id) {
    size_t take = std::min<size_t>(kChunk, pr.size() - q.at);
    if (cache && ckpt_stride) {
        const size_t to_next = ckpt_stride - (q.at % ckpt_stride);
        if (to_next < take) take = to_next;
    }
    const bool last = q.at + take == pr.size();
    std::vector<int> part(pr.begin() + static_cast<std::ptrdiff_t>(q.at),
                          pr.begin() + static_cast<std::ptrdiff_t>(q.at + take));
    uint32_t next = q.at;
    if (!prefill_chunk(s, part, q.at, &next, last, b)) return false;
    q.at = next;
    const uint32_t prev_at = q.at >= take ? q.at - take : 0;
    const bool crossed = ckpt_stride && (q.at / ckpt_stride) > (prev_at / ckpt_stride);
    if (cache && q.at > 0 && q.at < pr.size() &&
        (crossed || q.at % ckpt_stride == 0 || q.at + kChunk >= pr.size())) {
        PrefixCkpt c;
        if (!checkpoint_state(s, b, q.at, c, s.err)) return false;
        std::vector<int> pre(pr.begin(), pr.begin() + static_cast<std::ptrdiff_t>(q.at));
        cache->put(pre, std::move(c));
        if (cache->xproc_enabled() && !xproc_publish(*cache, s, b, q.at, pre, s.err)) {
            std::fprintf(stderr, "velart_gpu: xproc publish: %s\n", s.err.c_str());
        }
    }
    *finished = q.at >= pr.size();
    if (*finished) {
        if (cache) {
            cudaEventRecord(q.ev2, s.stream);
            cudaEventSynchronize(q.ev2);
            float cms = 0.0f, tms = 0.0f;
            cudaEventElapsedTime(&cms, q.ev0, q.ev1);
            cudaEventElapsedTime(&tms, q.ev1, q.ev2);
            const float resume = q.cache_hit > 0 ? cms + tms : 0.0f;
            std::fprintf(stderr,
                         "b%u prefill_ms=%.1f cache_hit=%u cache_ms=%.1f tail_tokens=%u "
                         "tail_ms=%.1f resume_ms=%.1f\n",
                         b, now_ms() - q.t_begin, q.cache_hit, cms, q.tail_tokens, tms, resume);
            cudaEventDestroy(q.ev0);
            cudaEventDestroy(q.ev1);
            cudaEventDestroy(q.ev2);
            q.ev0 = q.ev1 = q.ev2 = nullptr;
        }
        *first_id = static_cast<int>(argmax(s.host_logits));
    }
    return true;
}

// Prefill одного слота b с prefix-cache (не-pp2): полный проход до готового токена.
bool prefill_slot(Session& s, const std::vector<int>& pr, uint32_t b,
                  PrefixCache* cache, uint32_t ckpt_stride,
                  uint32_t* pos_out, int* id_out) {
    Pending q;
    if (!prefill_begin(s, pr, b, cache, q)) return false;
    bool finished = false;
    int first_id = 0;
    while (!finished) {
        if (!prefill_step(s, pr, b, cache, ckpt_stride, q, &finished, &first_id)) return false;
    }
    *pos_out = static_cast<uint32_t>(pr.size());
    *id_out = first_id;
    return true;
}

int gpu_generate_batch(const char* path, const GpuBatchParams& p, std::FILE* out) {
    const uint32_t total = static_cast<uint32_t>(p.prompts.size());
    const uint32_t cap = p.max_batch ? p.max_batch : total;
    const uint32_t B = std::min(cap, total);
    if (total < 2 || cap < 2 || cap > kChunk || p.max_new < 1) {
        std::fprintf(stderr, "velart_gpu: batch needs 2..%u prompts and max_new >= 1\n", kChunk);
        return 2;
    }
    if (p.pp2 && total > B) {
        std::fprintf(stderr, "velart_gpu: admission queue is not supported with pp2\n");
        return 2;
    }
    if (!p.max_new_per.empty() && p.pp2) {
        std::fprintf(stderr, "velart_gpu: per-slot max_new is not supported with pp2\n");
        return 2;
    }
    uint32_t max_prompt = 0;
    for (const auto& pr : p.prompts) {
        if (pr.empty()) {
            std::fprintf(stderr, "velart_gpu: empty prompt in batch\n");
            return 2;
        }
        max_prompt = std::max(max_prompt, static_cast<uint32_t>(pr.size()));
    }

    if (p.prefix_cache && p.pp2) {
        std::fprintf(stderr, "velart_gpu: prefix cache is single-device (no --pp2)\n");
        return 2;
    }
    Session s;
    Session s2;
    Session* tail = nullptr;  // PP=2: вторая половина стека на второй карте
    void* pin[2] = {nullptr, nullptr};  // pinned-мост: пара на две группы конвейера

    uint32_t file_layers = 0;
    uint32_t total_layers = 0;
    if (p.pp2) {
        if (!model_layer_count(path, &file_layers, &s.err)) {
            std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
            return 1;
        }
        s.device = 0;
        s2.device = 1;
        tail = &s2;
    }

    s.batch = B;
    s.use_arena = p.arena;
    s.arena_mib = p.arena && p.arena_mib ? p.arena_mib : 0;
    s.kv_q = p.kv_q;
    s2.batch = B;
    s2.use_arena = s.use_arena;
    s2.arena_mib = s.arena_mib;
    s2.kv_q = p.kv_q;

    const double t_load0 = now_ms();
    uint32_t split = 0;
    if (tail) {
        total_layers =
            p.last_layer < 0
                ? file_layers
                : std::min<uint32_t>(static_cast<uint32_t>(p.last_layer) + 1, file_layers);
        split = total_layers / 2;
        if (split == 0 || split >= total_layers) {
            std::fprintf(stderr, "velart_gpu: pp2 needs at least 2 layers\n");
            return 2;
        }
        const bool ok =
            load_model(s, path, 0, static_cast<int>(split) - 1, false) &&
            load_model(s2, path, static_cast<int>(split), static_cast<int>(total_layers) - 1,
                       true);
        if (!ok) {
            std::fprintf(stderr, "velart_gpu: %s\n",
                         (s.err.empty() ? s2.err : s.err).c_str());
            return 1;
        }
    } else if (!load_model(s, path, 0, p.last_layer, true)) {
        std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
        return 1;
    }
    uint32_t ctx =
        p.ctx ? p.ctx : static_cast<uint32_t>(max_prompt + static_cast<uint32_t>(p.max_new) + 8);
    if (ctx < max_prompt + static_cast<uint32_t>(p.max_new)) {
        std::fprintf(stderr, "velart_gpu: ctx too small\n");
        return 2;
    }
    const char* shared_env = std::getenv("VELA_SHARED_KV");
    const bool allow_shared = !(shared_env && *shared_env == '0');
    if (p.prefix_cache && allow_shared) {
        size_t gran = 0;
        bool ok = vmm_probe(&gran);
        uint32_t lcm = 1;
        if (ok) {
            for (const Layer& L : s.layers) {
                if (!L.attn) continue;
                size_t row = 0;
                if (p.kv_q) {
                    uint32_t st = 0;
                    if (!kvq_pad_stride(L, gran, &st)) {
                        ok = false;
                        break;
                    }
                    row = static_cast<size_t>(L.n_kv) * st;
                } else {
                    row = static_cast<size_t>(L.n_kv) * L.head * sizeof(uint16_t);
                }
                if (row == 0 || gran % row != 0) {
                    ok = false;
                    break;
                }
                const uint32_t g = static_cast<uint32_t>(gran / row);
                uint32_t x = lcm, y = g;
                while (y) {
                    const uint32_t t = x % y;
                    x = y;
                    y = t;
                }
                lcm = lcm / x * g;
                if (lcm > (1u << 20)) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            const uint32_t pad = (ctx + lcm - 1) / lcm * lcm;
            if (p.ckpt_stride == 0 || p.ckpt_stride % lcm != 0) {
                std::fprintf(stderr,
                             "prefix_cache shared kv disabled: stride %u is not a multiple of the "
                             "%u-position granule\n",
                             p.ckpt_stride, lcm);
            } else {
                s.shared_kv = true;
                s.kv_cap_gran = lcm;
                if (pad != ctx) {
                    std::fprintf(stderr,
                                 "prefix_cache shared kv: ctx %u -> %u (granule %u positions)\n",
                                 ctx, pad, lcm);
                }
                ctx = pad;
            }
        } else {
            std::fprintf(stderr,
                         "prefix_cache shared kv disabled: layout not page-aligned\n");
        }
    }
    if (!alloc_state(s, ctx)) {
        std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
        return 1;
    }
    if (tail && !alloc_state(s2, ctx)) {
        std::fprintf(stderr, "velart_gpu: %s\n", s2.err.c_str());
        return 1;
    }
    const uint32_t G = p.pp2 ? B / 2 : 0;  // PP=2: две группы равного размера
    if (tail) {
        for (void*& b : pin) {
            // Prefill гонит чанк до kChunk строк, декод - группу G: берём максимум.
            if (cudaMallocHost(&b, static_cast<size_t>(kChunk) * s.hidden * sizeof(float)) !=
                cudaSuccess) {
                std::fprintf(stderr, "velart_gpu: pp2 pinned bridge failed\n");
                return 1;
            }
        }
    }
    const double load_ms = now_ms() - t_load0;

    std::unique_ptr<PrefixCache> cache;
    if (p.prefix_cache) {
        if (s.streaming) {
            std::fprintf(stderr, "velart_gpu: prefix cache needs a resident arena\n");
            return 1;
        }
        if (p.ckpt_stride == 0 || p.ckpt_stride % 16 != 0) {
            std::fprintf(stderr, "velart_gpu: ckpt-stride must be a multiple of 16\n");
            return 2;
        }
        cache = std::make_unique<PrefixCache>();
        std::fprintf(stderr, "prefix_cache stride=%u\n", p.ckpt_stride);
    }


    int eos = -1;
    if (const GgufKv* e = s.g.find_kv("tokenizer.ggml.eos_token_id");
        e && e->kind == GgufKv::Kind::Int) {
        eos = static_cast<int>(e->u);
    }
    const GgufKv* tk = s.g.find_kv("tokenizer.ggml.tokens");

    if (!tail) {
        if (s.streaming) {
            std::fprintf(stderr, "velart_gpu: batch graph skipped (arena streaming)\n");
        } else if (!capture_batch_graph(s)) {
            std::fprintf(stderr, "velart_gpu: batch graph skipped (%s)\n", s.err.c_str());
            s.err.clear();
        }
    } else {
        if ((B & 1u) != 0) {
            std::fprintf(stderr, "velart_gpu: pp2 needs even batch (B = 2,4,6,8)\n");
            return 2;
        }
        if (s.streaming || s2.streaming) {
            std::fprintf(stderr, "velart_gpu: pp2 needs a resident arena\n");
            return 1;
        }
        for (Session* half : {&s, &s2}) {
            for (uint32_t g = 0; g < 2; ++g) {
                if (!capture_group_graph(*half, g, G)) {
                    std::fprintf(stderr, "velart_gpu: pp2 graph failed (%s)\n",
                                 half->err.c_str());
                    return 1;
                }
            }
        }
    }

    // Prefill каждой последовательности. PP=2: стек половин с пересылкой скрытого
    // вектора через pinned; логиты считает вторая половина на последнем чанке.
    const double t0 = now_ms();
    size_t emitted = 0;  // все строки токенов, включая первые токены prefill
    std::vector<int> ids(B, 0);
    std::vector<uint32_t> pos(B, 0);
    std::vector<uint32_t> slot_req(B);
    for (uint32_t b = 0; b < B; ++b) slot_req[b] = b;
    uint32_t next_req = B;
    for (uint32_t b = 0; b < B; ++b) {
        const auto& pr = p.prompts[b];
        // Все не-pp2 случаи (с кэшем и без) идут через prefill_slot.
        if (!tail) {
            int first_id = 0;
            if (!prefill_slot(s, pr, b, cache.get(), p.ckpt_stride, &pos[b], &first_id)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
            ids[b] = first_id;
            std::string text;
            if (tk && static_cast<uint32_t>(ids[b]) < tk->strs.size())
                text = tk->strs[ids[b]];
            std::fprintf(out, "req%u slot%u token %d \"%s\"\n", b, b, ids[b], text.c_str());
            ++emitted;
            continue;
        }
        // Чистое состояние слота строго до lookup/restore: при cache-miss
        // новый агент не должен унаследовать GDN/conv прошлого. pp2 идёт
        // старым путём до появления поддержки очереди.
        if (!tail && !reset_slot_state(s, b)) {
            std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
            return 1;
        }
        uint32_t at = 0;
        uint32_t cache_hit = 0;
        const double pb_t0 = now_ms();
        cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
        if (cache) {
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            cudaEventCreate(&ev2);
            cudaEventRecord(ev0, s.stream);
        }
        if (cache) {
            PrefixCkpt* ck = cache->get(pr, &cache_hit);
            // Промпт, равный длине чекпойнта, нельзя восстанавливать целиком: без
            // прогона последнего токена host_logits остаются от предыдущей
            // последовательности. Полный hit отбрасываем, хвост идёт холодным.
            if (cache_hit >= pr.size()) cache_hit = 0;
            bool restored = false;
            // Межпроцессный кэш может знать более длинный префикс, чем локальный:
            // выбираем самое длинное совпадение, при равенстве - локальное (дешевле).
            PrefixCkpt remote;
            uint32_t rpos = 0;
            const bool have_remote = cache->xproc_enabled() && cache_hit < pr.size() &&
                                     xproc_find(*cache, s, pr, remote, &rpos, cache_hit, s.err);
            if (have_remote && (cache_hit == 0 || rpos > cache_hit)) {
                if (!restore_state(s, b, remote, s.err)) {
                    std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                    return 1;
                }
                std::vector<int> pre(pr.begin(), pr.begin() + static_cast<std::ptrdiff_t>(rpos));
                cache->put(pre, std::move(remote));  // далее агенты берут из RAM
                cache_hit = rpos;
                restored = true;
            } else if (ck && cache_hit > 0 && cache_hit < pr.size()) {
                if (!cache->ensure(*ck)) {
                    std::fprintf(stderr, "velart_gpu: ckpt: L3 prefetch failed\n");
                    return 1;
                }
                if (!restore_state(s, b, *ck, s.err)) {
                    std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                    return 1;
                }
                restored = true;
            } else {
                cache_hit = 0;
            }
            if (restored && cache_hit > 0) at = cache_hit;
            if (!restored && s.shared_kv) {
                for (size_t li = 0; li < s.layers.size(); ++li) {
                    if (s.layers[li].attn && !kv_layout_own(s, li, b)) {
                        std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                        return 1;
                    }
                }
            }
        }
        const uint32_t tail_tokens = static_cast<uint32_t>(pr.size() - at);
        if (cache) cudaEventRecord(ev1, s.stream);
        while (at < pr.size()) {
            const size_t take = std::min<size_t>(kChunk, pr.size() - at);
            const bool last = at + take == pr.size();
            const uint32_t n = static_cast<uint32_t>(take);
            {
                Session* halves[2] = {&s, &s2};
                for (int h = 0; h < 2; ++h) {
                    Session* x = halves[h];
                    if (!activate(*x)) {
                        std::fprintf(stderr, "velart_gpu: %s\n", x->err.c_str());
                        return 1;
                    }
                    if (h == 0) {
                        for (uint32_t t = 0; t < n; ++t) {
                            if (!embed(*x, pr[at + t],
                                       x->d_x8 + static_cast<uint64_t>(t) * x->hidden)) {
                                std::fprintf(stderr, "velart_gpu: %s\n", x->err.c_str());
                                return 1;
                            }
                        }
                    } else {
                        const size_t bytes = static_cast<size_t>(n) * x->hidden * sizeof(float);
                        if (cudaMemcpyAsync(x->d_x8, pin[0], bytes, cudaMemcpyHostToDevice,
                                            x->stream) != cudaSuccess) {
                            std::fprintf(stderr, "velart_gpu: pp2 hidden upload failed\n");
                            return 1;
                        }
                    }
                    float* out_hidden = nullptr;
                    if (!chunk_stack(*x, n, at, b, &out_hidden)) {
                        std::fprintf(stderr, "velart_gpu: %s\n", x->err.c_str());
                        return 1;
                    }
                    if (h == 0) {
                        const size_t bytes = static_cast<size_t>(n) * x->hidden * sizeof(float);
                        if (cudaMemcpyAsync(pin[0], out_hidden, bytes, cudaMemcpyDeviceToHost,
                                            x->stream) != cudaSuccess ||
                            cudaStreamSynchronize(x->stream) != cudaSuccess) {
                            std::fprintf(stderr, "velart_gpu: pp2 hidden download failed\n");
                            return 1;
                        }
                    } else if (last) {
                        if (!head_gpu(*x, out_hidden +
                                              static_cast<uint64_t>(n - 1) * x->hidden) ||
                            !head_read(*x)) {
                            std::fprintf(stderr, "velart_gpu: %s\n", x->err.c_str());
                            return 1;
                        }
                    }
                }
                at += n;
            }
        }
        if (cache) {
            cudaEventRecord(ev2, s.stream);
            cudaEventSynchronize(ev2);
            float cms = 0.0f, tms = 0.0f;
            cudaEventElapsedTime(&cms, ev0, ev1);
            cudaEventElapsedTime(&tms, ev1, ev2);
            const float resume = cache_hit > 0 ? cms + tms : 0.0f;
            std::fprintf(stderr,
                         "b%u prefill_ms=%.1f cache_hit=%u cache_ms=%.1f tail_tokens=%u "
                         "tail_ms=%.1f resume_ms=%.1f\n",
                         b, now_ms() - pb_t0, cache_hit, cms, tail_tokens, tms, resume);
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaEventDestroy(ev2);
        }
        pos[b] = static_cast<uint32_t>(pr.size());
        ids[b] = static_cast<int>(argmax(tail ? tail->host_logits : s.host_logits));
        std::string text;
        if (tk && static_cast<uint32_t>(ids[b]) < tk->strs.size()) text = tk->strs[ids[b]];
        std::fprintf(out, "req%u slot%u token %d \"%s\"\n", b, b, ids[b], text.c_str());
            ++emitted;
    }
    std::fflush(out);
    const double t1 = now_ms();

    std::vector<uint32_t> gen(B, 1);
    std::vector<char> done(B, 0);
    // Idle-slot Step 1a: у каждого слота своя длина; завершённый слот
    // замораживает pos и считается вхолостую, пока живы остальные.
    std::vector<int> mmax(B, p.max_new);
    if (!p.max_new_per.empty())
        for (uint32_t b = 0; b < B; ++b)
            mmax[b] = p.max_new_per[b % p.max_new_per.size()];
    uint32_t max_all = static_cast<uint32_t>(p.max_new);
    if (!p.max_new_per.empty())
        for (int v : p.max_new_per) max_all = std::max(max_all, static_cast<uint32_t>(v));
    const uint32_t chunk_count =
        (max_prompt + static_cast<uint32_t>(kChunk) - 1) / static_cast<uint32_t>(kChunk);
    const int step_cap = static_cast<int>(total * (max_all + chunk_count + 2)) + 2;
    uint32_t active = B;
    for (uint32_t b = 0; b < B; ++b) {
        if (gen[b] >= static_cast<uint32_t>(mmax[b]) || (eos >= 0 && ids[b] == eos)) {
            done[b] = 1;
            --active;
        }
    }
    const char* trace_env = std::getenv("VELA_TRACE_STEPS");
    const bool trace_steps = trace_env && *trace_env && std::strcmp(trace_env, "0") != 0;
    std::vector<double> step_ms;
    if (trace_steps) step_ms.reserve(p.max_new);
    int steps = 0;

    if (!tail) {
        std::vector<Pending> pend(B);
        auto has_pending = [&]() {
            for (uint32_t b = 0; b < B; ++b)
                if (pend[b].active) return true;
            return false;
        };
        const std::vector<uint32_t>* arg_src = &s.host_arg;
        while ((active > 0 || next_req < total || has_pending()) && steps < step_cap) {
            const double st0 = now_ms();
            uint32_t active_mask = 0;
            for (uint32_t b = 0; b < B; ++b)
                if (!done[b] && !pend[b].active) active_mask |= (1u << b);
            if (active_mask != 0 &&
                !decode_batch(s, ids.data(), pos.data(), B, active_mask)) {
                std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                return 1;
            }
            for (uint32_t b = 0; b < B; ++b) {
                if (!(active_mask & (1u << b))) continue;
                const uint32_t req = slot_req[b];
                ids[b] = static_cast<int>((*arg_src)[b]);
                ++pos[b];
                ++gen[b];
                std::string text;
                if (tk && static_cast<uint32_t>(ids[b]) < tk->strs.size())
                    text = tk->strs[ids[b]];
                std::fprintf(out, "req%u slot%u token %d \"%s\"\n", req, b, ids[b], text.c_str());
            ++emitted;
                if (gen[b] >= static_cast<uint32_t>(mmax[b]) || (eos >= 0 && ids[b] == eos)) {
                    done[b] = 1;
                    --active;
                }
            }
            for (uint32_t b = 0; b < B; ++b) {
                if (!done[b] || pend[b].active || next_req >= total) continue;
                const uint32_t req = next_req++;
                slot_req[b] = req;
                if (!prefill_begin(s, p.prompts[req], b, cache.get(), pend[b])) {
                    std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                    return 1;
                }
                pend[b].active = true;
            }
            for (uint32_t b = 0; b < B; ++b) {
                if (!pend[b].active) continue;
                const uint32_t req = slot_req[b];
                bool finished = false;
                int first_id = 0;
                if (!prefill_step(s, p.prompts[req], b, cache.get(), p.ckpt_stride,
                                  pend[b], &finished, &first_id)) {
                    std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                    return 1;
                }
                if (finished) {
                    pend[b].active = false;
                    ids[b] = first_id;
                    pos[b] = static_cast<uint32_t>(p.prompts[req].size());
                    gen[b] = 1;
                    done[b] = 0;
                    ++active;
                    mmax[b] = p.max_new_per.empty()
                                  ? p.max_new
                                  : p.max_new_per[req % p.max_new_per.size()];
                    std::string text;
                    if (tk && static_cast<uint32_t>(ids[b]) < tk->strs.size())
                        text = tk->strs[ids[b]];
                    std::fprintf(out, "req%u slot%u token %d \"%s\"\n", req, b, ids[b],
                                 text.c_str());
                    ++emitted;
                    if (gen[b] >= static_cast<uint32_t>(mmax[b]) ||
                        (eos >= 0 && ids[b] == eos)) {
                        done[b] = 1;
                        --active;
                    }
                }
                break;
            }
            if (trace_steps) step_ms.push_back(now_ms() - st0);
            std::fflush(out);
            ++steps;
        }
    } else {
        // Конвейер: на такте t первая половина считает группу t%2, вторая - группу (t-1)%2.
        // Графы половин запечены со сдвигом состояния на group * G строк.
        // Группа получает токен через такт: k-й токен группы 0 - на такте 2k-1,
        // группы 1 - на 2k. Последний (max_new-1)-й токен приходит на 2*max_new-2.
        const int tick_limit = 2 * p.max_new;
        int ticks = 0;
        while (active > 0 && ticks < tick_limit) {
            const double st0 = now_ms();
            const uint32_t gA = static_cast<uint32_t>(ticks) % 2u;
            const int gB = ticks > 0 ? (ticks - 1) % 2 : -1;
            bool feed = false;
            for (uint32_t r = 0; r < G; ++r) {
                const uint32_t b = gA * G + r;
                if (!done[b] && gen[b] < static_cast<uint32_t>(p.max_new)) feed = true;
            }
            if (feed) {
                if (!activate(s)) {
                    std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                    return 1;
                }
                if (!set_pos_batch(s, pos.data() + gA * G, G)) {
                    std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                    return 1;
                }
                for (uint32_t r = 0; r < G; ++r) {
                    if (!embed(s, ids[gA * G + r],
                               s.d_x8 + static_cast<uint64_t>(r) * s.hidden)) {
                        std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                        return 1;
                    }
                }
                if (!launch_group(s, gA)) {
                    std::fprintf(stderr, "velart_gpu: %s\n", s.err.c_str());
                    return 1;
                }
                const size_t bytes = static_cast<size_t>(G) * s.hidden * sizeof(float);
                if (cudaMemcpyAsync(pin[gA], s.d_x8, bytes, cudaMemcpyDeviceToHost,
                                    s.stream) != cudaSuccess) {
                    std::fprintf(stderr, "velart_gpu: pp2 hidden download failed\n");
                    return 1;
                }
            }
            if (gB >= 0) {
                const uint32_t g = static_cast<uint32_t>(gB);
                bool need = false;
                for (uint32_t r = 0; r < G; ++r) {
                    const uint32_t b = g * G + r;
                    if (!done[b] && gen[b] < static_cast<uint32_t>(p.max_new)) need = true;
                }
                if (need) {
                    if (!activate(s2)) {
                        std::fprintf(stderr, "velart_gpu: %s\n", s2.err.c_str());
                        return 1;
                    }
                    if (!set_pos_batch(s2, pos.data() + g * G, G)) {
                        std::fprintf(stderr, "velart_gpu: %s\n", s2.err.c_str());
                        return 1;
                    }
                    const size_t bytes = static_cast<size_t>(G) * s2.hidden * sizeof(float);
                    if (cudaMemcpyAsync(s2.d_x8, pin[g], bytes, cudaMemcpyHostToDevice,
                                        s2.stream) != cudaSuccess) {
                        std::fprintf(stderr, "velart_gpu: pp2 hidden upload failed\n");
                        return 1;
                    }
                    if (!launch_group(s2, g)) {
                        std::fprintf(stderr, "velart_gpu: %s\n", s2.err.c_str());
                        return 1;
                    }
                    if (!head_batch(s2, s2.d_x8, G)) {
                        std::fprintf(stderr, "velart_gpu: %s\n", s2.err.c_str());
                        return 1;
                    }
                    for (uint32_t r = 0; r < G; ++r) {
                        const uint32_t b = g * G + r;
                        if (done[b]) continue;
                        ids[b] = static_cast<int>(s2.host_arg[r]);
                        ++pos[b];
                        ++gen[b];
                        std::string text;
                        if (tk && static_cast<uint32_t>(ids[b]) < tk->strs.size())
                            text = tk->strs[ids[b]];
                        std::fprintf(out, "req%u slot%u token %d \"%s\"\n", b, b, ids[b], text.c_str());
            ++emitted;
                        if (gen[b] >= static_cast<uint32_t>(p.max_new) ||
                            (eos >= 0 && ids[b] == eos)) {
                            done[b] = 1;
                            --active;
                        }
                    }
                }
            }
            if (trace_steps) step_ms.push_back(now_ms() - st0);
            if (feed && cudaStreamSynchronize(s.stream) != cudaSuccess) {
                std::fprintf(stderr, "velart_gpu: pp2 first-half sync failed\n");
                return 1;
            }
            std::fflush(out);
            ++ticks;
        }
    }

    const double t2 = now_ms();
    size_t decoded = emitted;  // считать по выводу, а не по gen: при допуске gen сбрасывается
    const double ttft = t1 - t0;
    const double decode = t2 - t1;
    const double tps = decode > 0.0 ? static_cast<double>(decoded) * 1000.0 / decode : 0.0;
    unsigned long long faults = s.arena ? s.arena->faults() : 0;
    unsigned long long evicts = s.arena ? s.arena->evictions() : 0;
    if (tail) {
        faults += s2.arena ? s2.arena->faults() : 0;
        evicts += s2.arena ? s2.arena->evictions() : 0;
    }
    if (cache) {
        std::fprintf(stderr,
                     "prefix_cache ckpts=%zu bytes_mib=%.1f hits=%zu hit_tokens=%zu "
                     "overflow=%zu shared_kv=%d cap_gran=%u mapped_mib=%.1f "
                     "ram_mib=%.1f ram_cap_mib=%.1f l3_mib=%.1f spills=%zu loads=%zu "
                     "io_uring=%d io_submit=%llu io_done=%llu io_err=%llu io_inflight=%zu "
                     "xproc=%d xproc_hits=%zu xproc_pub=%zu\n",
                     cache->count(), static_cast<double>(cache->bytes()) / 1048576.0,
                     cache->hits(), cache->hit_tokens(), cache->overflowed(),
                     s.shared_kv ? 1 : 0, s.kv_cap_gran,
                     static_cast<double>(s.kv_shared_bytes) / 1048576.0,
                     static_cast<double>(cache->ram_bytes()) / 1048576.0,
                     static_cast<double>(cache->ram_cap()) / 1048576.0,
                     static_cast<double>(cache->l3_bytes()) / 1048576.0, cache->spills(),
                     cache->loads(), cache->ring_ok() ? 1 : 0,
                     static_cast<unsigned long long>(cache->io_submitted()),
                     static_cast<unsigned long long>(cache->io_completed()),
                     static_cast<unsigned long long>(cache->io_errors()), cache->io_inflight(),
                     cache->xproc_enabled() ? 1 : 0, cache->xproc_hits(), cache->xproc_pubs());
    }
    const size_t shown = tail ? s.layers.size() + s2.layers.size() : s.layers.size();
    std::fprintf(stderr,
                 "gpu_batch batch=%u ctx=%u layers=0..%zu load_ms=%.1f ttft_ms=%.1f "
                 "decode_ms=%.1f tokens=%zu tok_s=%.2f arena_faults=%llu arena_evicts=%llu pp2=%d\n",
                 B, ctx, shown ? shown - 1 : 0, load_ms, ttft, decode, decoded, tps, faults, evicts,
                 tail ? 1 : 0);
    if (trace_steps && !step_ms.empty()) {
        std::fprintf(stderr,
                     "gpu_batch steps=%zu step_p50_ms=%.2f step_p95_ms=%.2f "
                     "step_p99_ms=%.2f step_max_ms=%.2f\n",
                     step_ms.size(), step_percentile(step_ms, 50.0),
                     step_percentile(step_ms, 95.0), step_percentile(step_ms, 99.0),
                     *std::max_element(step_ms.begin(), step_ms.end()));
    }
    for (void* b : pin) {
        if (b) cudaFreeHost(b);
    }
    if (tail) s2.g.close();
    s.g.close();
    return 0;
}

}  // namespace vela::rt

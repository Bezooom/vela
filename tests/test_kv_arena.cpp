// S6: инварианты арены рекуррентного состояния агента.
// Проверяем то, что в llama.cpp #31669 потерялось при find_slot: владелец, точка коммита,
// окно отката и журнал едут со страницей; свёртка живёт как «окно + pending» и сдвигается
// коммитом; журнал умирает вместе со страницей.
#include <rt/gdn.hpp>
#include <rt/kv_arena.hpp>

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

// Маленькая раскладка для тестов: состояние 64 КиБ, свёртка 16 каналов, журнал 64 байта.
constexpr uint32_t kState = 64 * 1024;
constexpr uint32_t kChannels = 16;
constexpr uint32_t kWindow = 3;
constexpr uint32_t kR = 8;
constexpr uint32_t kJb = 64;

void fill(uint8_t* p, size_t n, uint8_t seed) {
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(seed + i);
}

}  // namespace

int main() {
    // 1. Раскладка боевой страницы: 4 МиБ, окно 3 + R 7 + 1, занято 92,8%.
    {
        const uint64_t conv = static_cast<uint64_t>(kArenaConvChannels) * (kArenaConvWindow + kArenaReplayTokens + 1) * 4;
        const uint64_t jour = static_cast<uint64_t>(kArenaReplayTokens) * kArenaJournalTokenBytes;
        const uint64_t used = kArenaHeaderBytes + kArenaStateBytes + conv + jour;
        CHECK(used <= kArenaPageBytes);
        const double ratio = static_cast<double>(used) / kArenaPageBytes;
        CHECK(ratio >= 0.92 && ratio <= 0.93);
        KvArena a(1);
        CHECK(a.conv_rows() == kArenaConvWindow + kArenaReplayTokens + 1);
        CHECK(a.journal_token_bytes() == kArenaJournalTokenBytes);
        CHECK(a.alloc(1, 0, 0) == 0);
        CHECK(a.conv_pending(0) == 0);
        CHECK(a.journal(0) == nullptr);
    }

    // 2. Захват, поиск, повторный захват, переполнение; журнал появляется с токеном.
    {
        KvArena a(3, kState, kChannels, kWindow, kR, kJb);
        const int s0 = a.alloc(1, 0, 10);
        const int s1 = a.alloc(2, 0, 11);
        CHECK(s0 >= 0 && s1 >= 0 && s0 != s1);
        CHECK(a.find(1, 0) == s0);
        CHECK(a.find(2, 0) == s1);
        CHECK(a.find(3, 0) == -1);
        CHECK(a.alloc(1, 0, 12) == -1);          // пара уже есть
        CHECK(a.alloc(3, 0, 12) >= 0);
        CHECK(a.alloc(4, 0, 13) == -1);          // свободных нет
        CHECK(a.used_slots() == 3);

        CHECK(a.journal(s0) == nullptr);
        CHECK(a.append(s0));
        CHECK(a.journal(s0) != nullptr);
        fill(a.journal_token(s0, 0), kJb, 7);
        CHECK(a.free_slot(s0));
        CHECK(a.find(1, 0) == -1);
        const int s0b = a.alloc(1, 0, 14);
        CHECK(s0b >= 0);
        CHECK(a.journal(s0b) == nullptr);        // флаг сброшен
        CHECK(a.append(s0b));
        uint8_t* j = a.journal_token(s0b, 0);
        CHECK(j != nullptr);
        bool zero = true;
        for (uint32_t i = 0; i < kJb; ++i) if (j[i] != 0) zero = false;
        CHECK(zero);                             // байты прошлой жизни стёрты
    }

    // 3. Политики вытеснения: давность против числа обращений.
    {
        KvArena b(3, kState, kChannels, kWindow, kR, kJb);
        const int s0 = b.alloc(1, 0, 100);
        const int s1 = b.alloc(2, 1, 200);
        const int s2 = b.alloc(3, 2, 300);
        CHECK(s0 >= 0 && s1 >= 0 && s2 >= 0);
        b.touch(s0, 900);
        b.touch(s2, 950);
        CHECK(b.victim(EvictPolicy::Recency) == s1);
        b.touch(s1, 990);
        CHECK(b.victim(EvictPolicy::Recency) == s0);
        b.touch(s0, 1000);
        b.touch(s0, 1001);
        CHECK(b.victim(EvictPolicy::ReuseFrequency) != s0);
    }

    // 4. Свёртка: pending принимается коммитом сдвигом окна, откат выбрасывает pending.
    {
        KvArena c(2, kState, kChannels, kWindow, kR, kJb);
        const int s = c.alloc(1, 5, 0);
        CHECK(s == 0);
        const uint32_t row_bytes = kChannels * sizeof(float);
        for (uint32_t i = 0; i < kWindow + 2; ++i) fill(c.conv_row(s, i), row_bytes, static_cast<uint8_t>(0x10 * i));
        // Окно: строки 0..2 (0x00, 0x10, 0x20); черновик: строки 3..4 (0x30, 0x40).
        fill(c.conv_row(s, 3), row_bytes, 0x30);
        fill(c.conv_row(s, 4), row_bytes, 0x40);
        CHECK(c.conv_push(s) != nullptr);
        CHECK(c.conv_push(s) != nullptr);
        CHECK(c.conv_pending(s) == 2);
        CHECK(c.commit(s, 1, 0));
        CHECK(c.conv_pending(s) == 0);
        // Окно стало [0x20, 0x30, 0x40].
        const uint8_t* w0 = c.conv_row(s, 0);
        const uint8_t* w1 = c.conv_row(s, 1);
        const uint8_t* w2 = c.conv_row(s, 2);
        CHECK(w0[0] == 0x20 && w0[1] == 0x21);
        CHECK(w1[0] == 0x30 && w1[1] == 0x31);
        CHECK(w2[0] == 0x40 && w2[1] == 0x41);
        CHECK(c.journal(s) == nullptr);           // коммит почистил журнал

        // Откат: pending выбрасывается, окно не трогается, n_rep возвращается.
        CHECK(c.conv_push(s) != nullptr);
        fill(c.conv_row(s, kWindow), row_bytes, 0x77);
        uint32_t n = 999;
        CHECK(c.rollback(s, 1, &n));
        CHECK(n == 0);
        CHECK(c.conv_pending(s) == 0);
        CHECK(c.conv_row(s, kWindow)[0] == 0x77); // pending-байты не переписаны, но и не в окне
        CHECK(!c.rollback(s, 2, &n));             // чужое поколение
    }

    // 5. Переезд страницы: заголовок, окно свёртки и журнал едут вместе.
    {
        KvArena d(2, kState, kChannels, kWindow, kR, kJb);
        const int s = d.alloc(5, 3, 1);
        CHECK(s == 0);
        fill(d.conv_row(s, 1), kChannels * sizeof(float), 0x22);
        CHECK(d.commit(s, 42, 3));
        CHECK(d.append(s));
        CHECK(d.append(s));
        fill(d.journal_token(s, 0), kJb, 0x33);
        std::vector<uint8_t> row_copy(kChannels * sizeof(float)), j_copy(kJb);
        std::memcpy(row_copy.data(), d.conv_row(s, 1), row_copy.size());
        std::memcpy(j_copy.data(), d.journal_token(s, 0), kJb);

        CHECK(d.remap(s, 1));
        CHECK(d.find(5, 3) == 1);
        CHECK(d.header(1)->commit_gen == 42);
        CHECK(d.header(1)->n_rep == 3);
        CHECK(d.header(1)->log_head == 2);
        CHECK(std::memcmp(d.conv_row(1, 1), row_copy.data(), row_copy.size()) == 0);
        CHECK(d.journal_token(1, 0) != nullptr);
        CHECK(std::memcmp(d.journal_token(1, 0), j_copy.data(), kJb) == 0);
        CHECK(d.header(s)->owner == kOwnerNone);
        CHECK(d.journal(s) == nullptr);
        CHECK(d.used_slots() == 1);
    }

    // 6. Откат реплеем: m принятых токенов дают состояние, побитово равное прогону без
    //    черновика. Журнал хранит k, v, decay и beta — ровно вход gdn_step.
    {
        constexpr uint32_t S = 4, HK = 1, HV = 2;
        constexpr uint32_t kStateFloats = HV * S * S;
        constexpr uint32_t kQkFloats = HK * S;
        constexpr uint32_t kVFloats = HV * S;
        constexpr uint32_t kGbFloats = 2 * HV;
        constexpr uint32_t kTokenFloats = kQkFloats + kVFloats + kGbFloats;
        static_assert(kTokenFloats * sizeof(float) <= kJb, "journal token must fit");

        GdnDims gd;
        gd.s = S;
        gd.hk = HK;
        gd.hv = HV;

        constexpr int T = 11;
        constexpr int G = 2;  // коммит после двух токенов
        struct In {
            float q[kQkFloats], k[kQkFloats], v[kVFloats], gb[kGbFloats];
        };
        std::vector<In> in(T);
        uint64_t seed = 777;
        auto rnd = [&]() {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            return static_cast<float>((seed >> 33) % 2001) / 1000.0f - 1.0f;
        };
        for (auto& t : in) {
            for (float& x : t.q) x = rnd();
            for (float& x : t.k) x = rnd();
            for (float& x : t.v) x = rnd();
            for (uint32_t h = 0; h < HV; ++h) {
                t.gb[h] = 0.9f + 0.05f * h;
                t.gb[HV + h] = 0.5f + 0.1f * h;
            }
        }

        std::vector<std::vector<float>> ref(T);
        std::vector<float> st(kStateFloats, 0.0f);
        std::vector<float> out(kVFloats), kv_scratch(S), delta_scratch(S);
        for (int t = 0; t < T; ++t) {
            gdn_step(st.data(), gd, in[t].q, in[t].k, in[t].v, in[t].gb, in[t].gb + HV,
                     out.data(), kv_scratch.data(), delta_scratch.data());
            ref[t] = st;
        }

        KvArena h(4, kState, kChannels, kWindow, kR, kJb);
        const int s1 = h.alloc(1, 0, 0);   // агент 1, слой 0
        const int s2 = h.alloc(2, 3, 0);   // агент 2, слой 3 — чередование слоёв
        CHECK(s1 >= 0 && s2 >= 0);

        for (int m : {1, 3, 7}) {
            CHECK(m <= static_cast<int>(h.replay_tokens()));
            for (int slot : {s1, s2}) {
                float* state = reinterpret_cast<float*>(h.state(slot));
                std::memcpy(state, ref[G].data(), kStateFloats * sizeof(float));
                CHECK(h.commit(slot, 1, 0));
                for (int i = 0; i < m; ++i) {
                    CHECK(h.append(slot));
                    float* e = reinterpret_cast<float*>(h.journal_token(slot, i));
                    std::memcpy(e, in[G + 1 + i].k, kQkFloats * sizeof(float));
                    std::memcpy(e + kQkFloats, in[G + 1 + i].v, kVFloats * sizeof(float));
                    std::memcpy(e + kQkFloats + kVFloats, in[G + 1 + i].gb, kGbFloats * sizeof(float));
                }
                // Приняли m токенов: состояние от коммита, затем реплей из журнала.
                std::memcpy(state, ref[G].data(), kStateFloats * sizeof(float));
                for (int i = 0; i < m; ++i) {
                    const float* e = reinterpret_cast<const float*>(h.journal_token(slot, i));
                    gdn_step(state, gd, in[G + 1 + i].q, e, e + kQkFloats, e + kQkFloats + kVFloats,
                             e + kQkFloats + kVFloats + HV, out.data(), kv_scratch.data(),
                             delta_scratch.data());
                }
                CHECK(std::memcmp(state, ref[G + m].data(), kStateFloats * sizeof(float)) == 0);
            }
        }
    }

    // 7. Два агента на чередующихся слоях не смешивают страницы.
    {
        KvArena e(4, kState, kChannels, kWindow, kR, kJb);
        for (uint32_t layer = 0; layer < 2; ++layer)
            for (uint32_t agent = 1; agent <= 2; ++agent) CHECK(e.alloc(agent, layer, layer) >= 0);
        CHECK(e.used_slots() == 4);
        for (uint32_t layer = 0; layer < 2; ++layer)
            for (uint32_t agent = 1; agent <= 2; ++agent) {
                const int s = e.find(agent, layer);
                CHECK(s >= 0);
                CHECK(e.header(s)->owner == agent);
                CHECK(e.header(s)->layer == layer);
            }
    }

    if (failures == 0) {
        std::printf("OK: kv arena: layout, conv window, eviction, remap, replay, two agents\n");
        return 0;
    }
    std::printf("FAILED: %d checks\n", failures);
    return 1;
}

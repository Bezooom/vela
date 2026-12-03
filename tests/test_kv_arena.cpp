// S6: инварианты арены рекуррентного состояния агента.
// Проверяем то, что в llama.cpp #31669 потерялось при find_slot: владелец, точка коммита,
// окно отката и голова журнала едут со страницей; журнал живёт и умирает вместе с ней.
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

// Маленькая раскладка для теста: журнал 4 токена по 64 байта.
constexpr uint32_t kState = 64 * 1024;
constexpr uint32_t kHist = 4 * 1024;
constexpr uint32_t kR = 4;
constexpr uint32_t kJb = 64;

void fill(uint8_t* p, size_t n, uint8_t seed) {
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(seed + i);
}

}  // namespace

int main() {
    // 1. Раскладка страницы: 4 МиБ, состояние, история и её копия на коммите — 82%.
    {
        const uint32_t used = kArenaHeaderBytes + kArenaStateBytes + 2 * kArenaHistBytes;
        CHECK(used <= kArenaPageBytes);
        const double ratio = static_cast<double>(used) / kArenaPageBytes;
        CHECK(ratio >= 0.82 && ratio <= 0.83);
        CHECK(sizeof(ArenaHeader) <= kArenaHeaderBytes);
        // 48 страниц на агента: 48 * 4 МиБ адресов, из них 82% заняты.
        CHECK(static_cast<uint64_t>(48) * kArenaPageBytes == 48ull * 4 * 1024 * 1024);
    }

    KvArena a(3, kState, kHist, kR, kJb);
    CHECK(a.slots() == 3);
    CHECK(a.used_slots() == 0);
    CHECK(a.journal_bytes() == 3ull * kR * kJb);

    // 2. Захват, поиск, повторный захват той же пары и переполнение.
    {
        const int s0 = a.alloc(1, 0, 10);
        const int s1 = a.alloc(2, 0, 11);
        CHECK(s0 >= 0 && s1 >= 0 && s0 != s1);
        CHECK(a.find(1, 0) == s0);
        CHECK(a.find(2, 0) == s1);
        CHECK(a.find(3, 0) == -1);
        CHECK(a.alloc(1, 0, 12) == -1);          // пара уже есть
        CHECK(a.alloc(3, 0, 12) >= 0);           // третий слот
        CHECK(a.alloc(4, 0, 13) == -1);          // свободных нет
        CHECK(a.used_slots() == 3);

        // 3. Журнал появляется только с токеном и умирает с освобождением.
        CHECK(a.journal(s0) == nullptr);
        CHECK(a.append(s0));
        CHECK(a.journal(s0) != nullptr);
        fill(a.journal(s0), kR * kJb, 7);
        CHECK(a.free_slot(s0));
        CHECK(a.find(1, 0) == -1);
        const int s0b = a.alloc(1, 0, 14);
        CHECK(s0b >= 0);
        CHECK(a.journal(s0b) == nullptr);        // флаг журнала сброшен
        CHECK(a.append(s0b));
        uint8_t* j = a.journal(s0b);
        CHECK(j != nullptr);
        bool zero = true;
        for (uint32_t i = 0; i < kR * kJb; ++i) {
            if (j[i] != 0) zero = false;
        }
        CHECK(zero);                             // байты прошлой жизни стёрты
    }

    // 4. Политики вытеснения: давность против числа обращений.
    {
        KvArena b(3, kState, kHist, kR, kJb);
        const int s0 = b.alloc(1, 0, 100);
        const int s1 = b.alloc(2, 1, 200);
        const int s2 = b.alloc(3, 2, 300);
        CHECK(s0 >= 0 && s1 >= 0 && s2 >= 0);
        b.touch(s0, 900);  // у s0 последнее обращение 900
        b.touch(s2, 950);
        CHECK(b.victim(EvictPolicy::Recency) == s1);   // s1 давно не трогали
        b.touch(s1, 990);                              // теперь самый старый — s0
        CHECK(b.victim(EvictPolicy::Recency) == s0);
        // uses: s0 = 4, s1 = s2 = 2 -> по частоте жертва не s0.
        b.touch(s0, 1000);
        b.touch(s0, 1001);
        CHECK(b.victim(EvictPolicy::ReuseFrequency) != s0);
    }

    // 5. Переезд страницы: заголовок, состояние и журнал едут вместе.
    {
        KvArena c(2, kState, kHist, kR, kJb);
        const int s = c.alloc(5, 3, 1);
        CHECK(s == 0);
        CHECK(c.commit(s, 42, 3));
        CHECK(c.append(s));
        CHECK(c.append(s));
        fill(c.state(s), kState, 0x11);
        fill(c.hist(s), kHist, 0x22);
        fill(c.journal(s), kR * kJb, 0x33);

        std::vector<uint8_t> state_copy(kState), hist_copy(kHist), j_copy(kR * kJb);
        std::memcpy(state_copy.data(), c.state(s), kState);
        std::memcpy(hist_copy.data(), c.hist(s), kHist);
        std::memcpy(j_copy.data(), c.journal(s), kR * kJb);

        CHECK(c.remap(s, 1));
        CHECK(c.find(5, 3) == 1);
        CHECK(c.header(1)->commit_gen == 42);
        CHECK(c.header(1)->n_rep == 3);
        CHECK(c.header(1)->log_head == 2);
        CHECK(std::memcmp(c.state(1), state_copy.data(), kState) == 0);
        CHECK(std::memcmp(c.hist(1), hist_copy.data(), kHist) == 0);
        CHECK(c.journal(1) != nullptr);
        CHECK(std::memcmp(c.journal(1), j_copy.data(), kR * kJb) == 0);
        CHECK(c.header(s)->owner == kOwnerNone);   // источник пуст
        CHECK(c.journal(s) == nullptr);
        CHECK(c.used_slots() == 1);
    }

    // 6. Точка коммита и откат.
    {
        KvArena d(1, kState, kHist, kR, kJb);
        const int s = d.alloc(7, 0, 0);
        CHECK(s == 0);
        uint32_t n = 999;
        CHECK(!d.rollback(s, 1, &n));   // точки ещё нет
        CHECK(d.commit(s, 7, 3));
        CHECK(d.append(s));
        CHECK(d.append(s));
        CHECK(d.header(s)->log_head == 2);
        CHECK(!d.rollback(s, 6, &n));   // чужое поколение
        CHECK(d.rollback(s, 7, &n));
        CHECK(n == 3);
        CHECK(d.header(s)->log_head == 0);
        CHECK(d.journal(s) == nullptr);
        // Журнал переполняется на R токенах и не растёт дальше.
        for (uint32_t i = 0; i < kR; ++i) CHECK(d.append(s));
        CHECK(!d.append(s));
        CHECK(d.header(s)->log_head == kR);
    }

    // 7. Два агента на чередующихся слоях не смешивают страницы.
    {
        KvArena e(4, kState, kHist, kR, kJb);
        for (uint32_t layer = 0; layer < 2; ++layer) {
            for (uint32_t agent = 1; agent <= 2; ++agent) CHECK(e.alloc(agent, layer, layer) >= 0);
        }
        CHECK(e.used_slots() == 4);
        for (uint32_t layer = 0; layer < 2; ++layer)
            for (uint32_t agent = 1; agent <= 2; ++agent) {
                const int s = e.find(agent, layer);
                CHECK(s >= 0);
                CHECK(e.header(s)->owner == agent);
                CHECK(e.header(s)->layer == layer);
            }
    }

    // 8. Снимок истории на коммите: переезжает со страницей и восстанавливается.
    {
        KvArena f(2, kState, kHist, kR, kJb);
        const int s = f.alloc(9, 1, 0);
        CHECK(s == 0);
        fill(f.hist(s), kHist, 0x40);
        std::vector<uint8_t> snapshot(kHist);
        std::memcpy(snapshot.data(), f.hist(s), kHist);
        CHECK(f.commit(s, 3, 0));
        fill(f.hist(s), kHist, 0x99);            // черновик испортил историю
        CHECK(f.restore_hist(s));
        CHECK(std::memcmp(f.hist(s), snapshot.data(), kHist) == 0);
        fill(f.hist(s), kHist, 0x99);
        CHECK(f.remap(s, 1));                    // копия едет вместе со страницей
        CHECK(f.restore_hist(1));
        CHECK(std::memcmp(f.hist(1), snapshot.data(), kHist) == 0);
    }

    // 9. Откат реплеем: m принятых токенов дают состояние, побитово равное прогону без
    //    черновика. Журнал хранит k, v, decay и beta; свёртка в GDN не участвует.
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
                t.gb[h] = 0.9f + 0.05f * h;            // decay < 1
                t.gb[HV + h] = 0.5f + 0.1f * h;        // beta
            }
        }

        // Эталон: прогон без черновика, состояние после каждого токена.
        std::vector<std::vector<float>> ref(T);
        std::vector<float> st(kStateFloats, 0.0f);
        std::vector<float> out(kVFloats), kv_scratch(S), delta_scratch(S);
        for (int t = 0; t < T; ++t) {
            gdn_step(st.data(), gd, in[t].q, in[t].k, in[t].v, in[t].gb, in[t].gb + HV,
                     out.data(), kv_scratch.data(), delta_scratch.data());
            ref[t] = st;
        }

        KvArena h(4, kState, kHist, 8, kJb);
        const int s1 = h.alloc(1, 0, 0);   // агент 1, слой 0
        const int s2 = h.alloc(2, 3, 0);   // агент 2, слой 3 — чередование слоёв
        CHECK(s1 >= 0 && s2 >= 0);

        float* state1 = reinterpret_cast<float*>(h.state(s1));
        float* state2 = reinterpret_cast<float*>(h.state(s2));
        for (int m : {1, 3, 7}) {
            CHECK(m <= static_cast<int>(h.replay_tokens()));
            for (int slot : {s1, s2}) {
                float* state = slot == s1 ? state1 : state2;
                std::memcpy(state, ref[G].data(), kStateFloats * sizeof(float));
                CHECK(h.commit(slot, 1, 0));
                for (int i = 0; i < m; ++i) {
                    CHECK(h.append(slot));
                    float* e = reinterpret_cast<float*>(h.journal(slot)) + i * kTokenFloats;
                    std::memcpy(e, in[G + 1 + i].k, kQkFloats * sizeof(float));
                    std::memcpy(e + kQkFloats, in[G + 1 + i].v, kVFloats * sizeof(float));
                    std::memcpy(e + kQkFloats + kVFloats, in[G + 1 + i].gb, kGbFloats * sizeof(float));
                }
                // Приняли m токенов: состояние от коммита, история из копии, затем реплей.
                std::memcpy(state, ref[G].data(), kStateFloats * sizeof(float));
                CHECK(h.restore_hist(slot));
                for (int i = 0; i < m; ++i) {
                    const float* e = reinterpret_cast<const float*>(h.journal(slot)) + i * kTokenFloats;
                    gdn_step(state, gd, in[G + 1 + i].q, e, e + kQkFloats, e + kQkFloats + kVFloats,
                             e + kQkFloats + kVFloats + HV, out.data(), kv_scratch.data(),
                             delta_scratch.data());
                }
                const std::vector<float> expect = ref[G + m];
                CHECK(std::memcmp(state, expect.data(), kStateFloats * sizeof(float)) == 0);
            }
        }
    }

    if (failures == 0) {
        std::printf("OK: kv arena: layout, eviction, remap, commit/rollback, replay, two agents\n");
        return 0;
    }
    std::printf("FAILED: %d checks\n", failures);
    return 1;
}

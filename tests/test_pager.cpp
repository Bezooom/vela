// Срез 0: тесты хостового пейджера без GPU. Контракт: docs/contract.md.
#include <vela/pager.hpp>

#include <cstdio>
#include <cstdlib>
#include <new>

using namespace vela;

static long g_new_calls = 0;

void* operator new(std::size_t n) {
    ++g_new_calls;
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            return 1;                                                    \
        }                                                                \
    } while (0)

int main() {
    // Кадр 24 байта, паддинга нет (контракт требует проверку в тесте).
    CHECK(sizeof(Frame) == 24);

    Pager p(16);

    // LIFO-детерминизм: freed id возвращается следующим alloc.
    auto a = p.alloc(1, Device::Host);
    CHECK(a.status == Status::Ok);
    CHECK(p.free_page(a.page_id, 1).status == Status::Ok);
    auto b = p.alloc(1, Device::Host);
    CHECK(b.status == Status::Ok && b.page_id == a.page_id);

    // Арена полна: Full, стек и состояния не тронуты.
    CHECK(p.free_count() == 15);
    uint32_t held[16];
    held[0] = a.page_id;
    for (uint32_t i = 1; i < 16; ++i) {
        auto r = p.alloc(1, Device::Host);
        CHECK(r.status == Status::Ok);
        held[i] = r.page_id;
    }
    CHECK(p.free_count() == 0);
    auto full = p.alloc(1, Device::Host);
    CHECK(full.status == Status::Full);
    CHECK(p.free_count() == 0);
    CHECK(p.free_page(held[3], 1).status == Status::Ok);
    auto after_full = p.alloc(1, Device::Host);
    CHECK(after_full.status == Status::Ok && after_full.page_id == held[3]);
    for (uint32_t i = 1; i < 16; ++i)
        if (i != 3) CHECK(p.free_page(held[i], 1).status == Status::Ok);

    // Чужой owner: Denied, страница остаётся занятой.
    CHECK(p.free_page(after_full.page_id, 2).status == Status::Denied);
    CHECK(p.free_count() == 14);
    CHECK(p.free_page(after_full.page_id, 1).status == Status::Ok);
    CHECK(p.free_count() == 15);

    // Неизвестный id и повторный free: BadId.
    CHECK(p.free_page(999, 1).status == Status::BadId);
    CHECK(p.free_page(after_full.page_id, 1).status == Status::BadId);

    // Inflight: free отвечает Busy.
    auto inf = p.alloc(1, Device::Host);
    CHECK(p.mark_inflight(inf.page_id));
    CHECK(p.free_page(inf.page_id, 1).status == Status::Busy);
    CHECK(p.free_page(inf.page_id, 1).status == Status::Busy);
    p.release_owner(1);  // возвращает в стек b и inf, включая Inflight

    // Обрыв соединения: страницы owner возвращаются, следующий alloc идёт по LIFO.
    auto c1 = p.alloc(7, Device::Host);
    auto c2 = p.alloc(7, Device::Host);
    auto other = p.alloc(8, Device::Host);
    CHECK(c1.status == Status::Ok && c2.status == Status::Ok);
    p.release_owner(7);
    auto back1 = p.alloc(7, Device::Host);
    auto back2 = p.alloc(7, Device::Host);
    // release_owner кладёт в стек по возрастанию id: первым уходит максимальный.
    const uint32_t hi = c1.page_id > c2.page_id ? c1.page_id : c2.page_id;
    const uint32_t lo = c1.page_id > c2.page_id ? c2.page_id : c1.page_id;
    CHECK(back1.page_id == hi);
    CHECK(back2.page_id == lo);
    CHECK(p.free_page(back1.page_id, 7).status == Status::Ok);
    CHECK(p.free_page(back2.page_id, 7).status == Status::Ok);
    CHECK(p.free_page(other.page_id, 8).status == Status::Ok);
    CHECK(p.free_count() == 16);

    // След: кольцо 256 затирает старые, свежая запись видна.
    for (int i = 0; i < 300; ++i) {
        auto r = p.alloc(1, Device::Host);
        p.free_page(r.page_id, 1);
    }
    CHECK(p.trace_count() == kTraceRing);
    auto last = p.trace_get(0);
    CHECK(last.stage == kStageFree && last.status == int(Status::Ok));
    {
        uint8_t wire[kTraceWireBytes];
        TraceRec src{0xA1B2C3D4u, int(Status::Denied), 0x1122334455667788ull, kStageH2D};
        pack_trace(wire, src);
        TraceRec back = unpack_trace(wire);
        CHECK(back.page_id == src.page_id && back.status == src.status);
        CHECK(back.ns == src.ns && back.stage == src.stage);
        CHECK(wire[14] == 0 && wire[15] == 0);
        uint64_t one[] = {10};
        CHECK(!gap_p95(one, 1).ok);
        CHECK(!gap_stats(one, 1).ok);
        uint64_t two[] = {100, 107};
        GapP95 g2 = gap_p95(two, 2);
        CHECK(g2.ok && g2.gaps == 1 && g2.ns == 7);
        uint64_t five[] = {0, 10, 30, 60, 100};
        GapP95 g4 = gap_p95(five, 5);
        CHECK(g4.ok && g4.gaps == 4 && g4.ns == 40);
        // 21 интервал: p95 берёт 20-й, p99 — 21-й, разные значения.
        uint64_t many[22] = {0};
        for (uint32_t i = 1; i < 22; ++i) many[i] = many[i - 1] + i;
        GapStats gs = gap_stats(many, 22);
        CHECK(gs.ok && gs.gaps == 21 && gs.p95_ns == 20 && gs.p99_ns == 21);
        CHECK(gs.p99_ns >= gs.p95_ns);
        // Полное кольцо 256 записей: 255 интервалов, буфер не переполняется.
        uint64_t full[kTraceRing];
        for (uint32_t i = 0; i < kTraceRing; ++i) full[i] = uint64_t(i) * 1000u + i % 7u;
        GapStats gf = gap_stats(full, kTraceRing);
        CHECK(gf.ok && gf.gaps == kTraceRing - 1);
        CHECK(gf.p99_ns >= gf.p95_ns && gf.p95_ns > 0);
    }

    CHECK(p.free_count() == 16);

    // Горячий путь не аллоцирует.
    const long before = g_new_calls;
    for (int i = 0; i < 100000; ++i) {
        auto r = p.alloc(1, Device::Host);
        CHECK(r.status == Status::Ok);
        CHECK(p.free_page(r.page_id, 1).status == Status::Ok);
    }
    CHECK(g_new_calls == before);

    std::printf("OK: pager slice 0\n");
    return 0;
}

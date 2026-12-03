// S6.2: бюджет на агента поверх S6-арены + учёт байт журнала.
#include <rt/budget.hpp>

#include <cstdio>

using namespace vela::rt;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                   \
        }                                                               \
    } while (0)

int main() {
    // --- Бюджет на владельца: переполнение вытесняет страницы самого агента.
    {
        BudgetedArena a(4, 1024, 4, 4, 2, 64, /*budget=*/2);
        CHECK(a.valid());
        const int s0 = a.alloc(7, 0, 1);
        const int s1 = a.alloc(7, 1, 2);
        CHECK(s0 >= 0 && s1 >= 0);
        CHECK(a.agent_pages(7) == 2 && a.evicts() == 0);
        const int s2 = a.alloc(7, 2, 3);
        CHECK(s2 >= 0);
        CHECK(a.evicts() == 1);              // вытеснена своя же страница
        CHECK(a.find(7, 0) == -1);           // самая давняя (clock=1) ушла
        CHECK(a.find(7, 1) >= 0 && a.find(7, 2) >= 0);
        CHECK(a.agent_pages(7) == 2);        // бюджет держится
        // Страница вытеснена честно: флаг журнала сброшен вместе с ней.
        CHECK(a.header(s0)->flags == 0);
    }

    // --- Справедливость: пока есть свободные слоты, чужие страницы не трогаются.
    {
        BudgetedArena a(3, 1024, 4, 4, 2, 64, 2);
        CHECK(a.alloc(1, 0, 1) >= 0);
        CHECK(a.alloc(1, 1, 2) >= 0);
        CHECK(a.alloc(2, 0, 3) >= 0);
        CHECK(a.evicts() == 0);
        CHECK(a.agent_pages(1) == 2 && a.agent_pages(2) == 1);
        // Арена полна, агент 2 в бюджете -> жертва по всей арене (Recency):
        // уходит самый давний слот, им оказывается страница агента 1.
        CHECK(a.alloc(2, 1, 4) >= 0);
        CHECK(a.evicts() == 1);
        CHECK(a.find(1, 0) == -1 && a.find(1, 1) >= 0);  // ушёл самый давний (clock=1)
        CHECK(a.agent_pages(1) == 1 && a.agent_pages(2) == 2);
    }

    // --- Политика ReuseFrequency: жертва с наименьшим числом обращений.
    {
        BudgetedArena a(3, 1024, 4, 4, 2, 64, 2, EvictPolicy::ReuseFrequency);
        const int s0 = a.alloc(1, 0, 1);
        const int s1 = a.alloc(1, 1, 2);
        a.touch(s1, 3);  // s1 используем чаще, s0 остаётся самым "неиспользуемым"
        CHECK(a.alloc(1, 2, 4) >= 0);
        CHECK(a.evicts() == 1);
        CHECK(a.find(1, 0) == -1);
        CHECK(a.header(s0)->flags == 0);
        (void)s1;
    }

    // --- Учёт байт журнала: считает только живые флаги, вытеснение снимает байты.
    {
        // r=2, jb=64 -> 128 байт журнала на страницу с флагом.
        BudgetedArena a(3, 1024, 4, 4, 2, 64, 1);
        const int s0 = a.alloc(9, 0, 1);
        CHECK(s0 >= 0);
        CHECK(a.journal_bytes_in_use() == 0);          // журнал ещё не писали
        CHECK(a.arena().append(s0));                    // первая запись поднимает флаг
        CHECK(a.journal_bytes_in_use() == 128);
        // Бюджет 1: следующая страница агента вытесняет s0 с его журналом.
        const int s1 = a.alloc(9, 1, 2);
        CHECK(s1 >= 0);
        CHECK(a.evicts() == 1);
        CHECK(a.journal_bytes_in_use() == 0);           // байт журнала не "остался"
        // Расчёт сходится с учётом: страницы и состояние ровно по формуле.
        CHECK(a.arena_bytes() == uint64_t(a.used()) * kArenaPageBytes);
        CHECK(a.state_bytes_in_use() == uint64_t(a.used()) * 1024ull);
        // Компоненты страницы влезают в 4 MiB арены (иначе учёт врёт).
        CHECK(uint64_t(kArenaHeaderBytes) + 1024ull + 4ull * 5ull * 4ull + 128ull <= kArenaPageBytes);
    }

    std::printf("OK: arena budget fairness and journal accounting\n");
    return 0;
}

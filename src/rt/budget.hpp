// S6.2: бюджет страниц на агента поверх S6-арены плюс учёт байт журнала.
// При переполнении бюджета владельца вытесняется его же страница (справедливость
// между агентами); когда арена пуста, жертва выбирается по всей арене по политике.
// Учёт честный: journal_bytes_in_use считает только страницы с живым флагом
// журнала - вытеснение сбрасывает флаг вместе со страницей, байт "не остаётся".
#pragma once

#include <cstddef>
#include <cstdint>

#include <rt/kv_arena.hpp>

namespace vela::rt {

// 48 страниц на агента = состояние одного SSM-слоя (docs/runtime.md, срез S6).
inline constexpr uint32_t kAgentPageBudget = 48;

class BudgetedArena {
public:
    BudgetedArena(uint32_t slots, uint32_t state_bytes, uint32_t conv_channels,
                  uint32_t conv_window, uint32_t replay_tokens, uint32_t journal_bytes_per_token,
                  uint32_t per_agent_pages = kAgentPageBudget, EvictPolicy policy = EvictPolicy::Recency)
        : arena_(slots, state_bytes, conv_channels, conv_window, replay_tokens,
                 journal_bytes_per_token),
          budget_(per_agent_pages), policy_(policy),
          journal_slot_bytes_(static_cast<uint64_t>(replay_tokens) * journal_bytes_per_token),
          state_slot_bytes_(state_bytes) {}

    bool valid() const { return arena_.header(0) != nullptr; }
    uint32_t slots() const { return arena_.slots(); }
    uint32_t used() const { return arena_.used_slots(); }
    uint32_t budget() const { return budget_; }
    uint32_t evicts() const { return evicts_; }
    KvArena& arena() { return arena_; }

    // Вытесненная страница уходит сама: её журнал и кэш больше владельцу
    // не принадлежат (кэш арены чистит velad, не пейджер).
    int alloc(uint32_t agent, uint32_t layer, uint32_t clock) {
        if (agent == kOwnerNone) return -1;
        if (budget_ != 0 && agent_pages(agent) >= budget_) {
            const int v = victim_agent(agent);
            if (v >= 0) {
                arena_.free_slot(v);
                ++evicts_;
            }
        }
        int slot = arena_.alloc(agent, layer, clock);
        if (slot < 0) {  // пул пуст: жертва по всей арене, данные вернутся с диска
            const int v = arena_.victim(policy_);
            if (v >= 0) {
                arena_.free_slot(v);
                ++evicts_;
                slot = arena_.alloc(agent, layer, clock);
            }
        }
        return slot;
    }

    bool free(int slot) { return arena_.free_slot(slot); }
    void touch(int slot, uint32_t clock) { arena_.touch(slot, clock); }
    int find(uint32_t agent, uint32_t layer) const { return arena_.find(agent, layer); }
    const ArenaHeader* header(int slot) const { return arena_.header(slot); }

    uint32_t agent_pages(uint32_t agent) const {
        uint32_t n = 0;
        for (uint32_t i = 0; i < arena_.slots(); ++i) {
            const ArenaHeader* h = arena_.header(int(i));
            if (h && h->owner == agent) ++n;
        }
        return n;
    }

    // Учёт байт для приёмки "расчёт сходится с учётом": послойно и честно.
    uint64_t arena_bytes() const { return uint64_t(arena_.used_slots()) * kArenaPageBytes; }
    uint64_t state_bytes_in_use() const { return uint64_t(arena_.used_slots()) * state_slot_bytes_; }
    uint64_t journal_bytes_in_use() const {
        uint64_t n = 0;
        for (uint32_t i = 0; i < arena_.slots(); ++i) {
            const ArenaHeader* h = arena_.header(int(i));
            if (h && (h->flags & kFlagJournal)) n += journal_slot_bytes_;
        }
        return n;
    }

private:
    // Жертва только среди страниц владельца, по той же метрике, что и вся арена.
    int victim_agent(uint32_t agent) const {
        int best = -1;
        for (uint32_t i = 0; i < arena_.slots(); ++i) {
            const ArenaHeader* h = arena_.header(int(i));
            if (!h || h->owner != agent) continue;
            if (best < 0) {
                best = int(i);
                continue;
            }
            const ArenaHeader* b = arena_.header(best);
            const bool take = policy_ == EvictPolicy::Recency
                                  ? h->last_use < b->last_use
                                  : (h->uses != b->uses ? h->uses < b->uses : h->last_use < b->last_use);
            if (take) best = int(i);
        }
        return best;
    }

    KvArena arena_;
    uint32_t budget_;
    EvictPolicy policy_;
    uint64_t journal_slot_bytes_;
    uint64_t state_slot_bytes_;
    uint32_t evicts_ = 0;
};

}  // namespace vela::rt

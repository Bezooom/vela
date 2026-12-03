// S6: арена рекуррентного состояния агента (Gated DeltaNet + история свёртки).
//
// Раскладка страницы 4 МиБ (92,8% занято):
//   заголовок 64 КиБ | состояние S·S·HV float (3,0 МиБ) |
//   свёртка: channels × (window + R + 1) float | журнал реплея R × 33152 Б
//
// Свёртка хранится как «окно + pending», как в llama.cpp #31669 (`build_conv_state_replay`):
// n_conv строк окна — закоммиченное состояние, за ними до R+1 строк черновика. Коммит сдвигает
// окно на число принятых строк (memmove 120 КиБ на слой), откат выбрасывает pending, ничего не
// копируя. Поэтому строки свёртки принятых токенов не нужно ни снимать, ни пересчитывать.
//
// Журнал (pend_k, pend_v, pend_gb — ровно входы gdn_step) лежит в той же странице: владелец,
// точка коммита, окно отката и голова журнала едут вместе с ней. В #31669 потеря этих полей
// при `find_slot` давала молчаливо неверные логиты.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace vela::rt {

inline constexpr uint32_t kArenaPageBytes = 4u << 20;
inline constexpr uint32_t kArenaHeaderBytes = 64u << 10;
inline constexpr uint32_t kArenaStateBytes = 3u << 20;         // 48*128*128*4 = 3145728
inline constexpr uint32_t kArenaConvChannels = 10240;          // ssm_conv1d channels
inline constexpr uint32_t kArenaConvWindow = 3;                // k-1 строк истории
inline constexpr uint32_t kArenaReplayTokens = 7;              // R
inline constexpr uint32_t kArenaJournalTokenBytes = 33152;     // k 2048 + v 6144 + gb 96 float
inline constexpr uint32_t kOwnerNone = 0xFFFFFFFFu;
inline constexpr uint32_t kFlagCommit = 1u << 0;    // точка коммита валидна
inline constexpr uint32_t kFlagJournal = 1u << 1;   // журнал реплея валиден

struct ArenaHeader {
    uint32_t owner = kOwnerNone;
    uint32_t layer = 0;
    uint64_t commit_gen = 0;
    uint32_t n_rep = 0;       // сколько токенов переиграть с точки коммита
    uint32_t log_head = 0;    // сколько входов записано в журнал
    uint32_t conv_pending = 0;
    uint32_t uses = 0;
    uint32_t last_use = 0;
    uint32_t flags = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(ArenaHeader) <= kArenaHeaderBytes, "header must fit its area");

enum class EvictPolicy {
    Recency,        // жертва — самый давно использованный
    ReuseFrequency  // жертва — с наименьшим числом обращений
};

class KvArena {
public:
    KvArena(uint32_t slots, uint32_t state_bytes = kArenaStateBytes,
            uint32_t conv_channels = kArenaConvChannels, uint32_t conv_window = kArenaConvWindow,
            uint32_t replay_tokens = kArenaReplayTokens,
            uint32_t journal_bytes_per_token = kArenaJournalTokenBytes);
    ~KvArena();
    KvArena(const KvArena&) = delete;
    KvArena& operator=(const KvArena&) = delete;

    uint32_t slots() const { return slots_; }
    uint32_t replay_tokens() const { return r_; }
    uint32_t used_slots() const { return used_; }
    uint32_t state_bytes() const { return state_bytes_; }
    uint32_t conv_rows() const { return conv_window_ + r_ + 1; }
    uint32_t conv_channels() const { return conv_channels_; }
    uint32_t journal_token_bytes() const { return jb_; }
    uint64_t page_bytes() const { return static_cast<uint64_t>(slots_) * kArenaPageBytes; }
    uint64_t journal_bytes() const { return static_cast<uint64_t>(slots_) * r_ * jb_; }

    int find(uint32_t owner, uint32_t layer) const;
    int alloc(uint32_t owner, uint32_t layer, uint32_t clock);
    bool free_slot(int slot);
    int victim(EvictPolicy policy) const;
    bool remap(int from, int to);
    void touch(int slot, uint32_t clock);

    // Точка коммита: применяет pending-строки свёртки к окну, чистит журнал, ставит поколение.
    bool commit(int slot, uint64_t gen, uint32_t n_rep);
    // Откат: pending выбрасывается, журнал остаётся — вызывающий переигрывает n_rep входов.
    bool rollback(int slot, uint64_t gen, uint32_t* out_n_rep);

    uint8_t* page(int slot);
    uint8_t* state(int slot);
    ArenaHeader* header(int slot);
    const ArenaHeader* header(int slot) const;

    // Свёртка: строки [0, window) — окно, [window, window+pending) — черновик.
    uint8_t* conv_row(int slot, uint32_t row);
    uint32_t conv_pending(int slot) const;
    // Указатель на следующую свободную pending-строку и рост pending; nullptr, если места нет.
    uint8_t* conv_push(int slot);
    // Принять все pending-строки в окно (сдвиг на pending) и обнулить pending.
    bool conv_commit(int slot);
    // Выбросить pending-строки, окно не трогая.
    void conv_drop(int slot);

    // Журнал входов реплея: по одному блоку journal_token_bytes на токен.
    uint8_t* journal(int slot);
    uint8_t* journal_token(int slot, uint32_t token);
    bool append(int slot);

private:
    bool valid(int slot) const { return slot >= 0 && static_cast<uint32_t>(slot) < slots_; }
    void clear_journal(int slot);
    void reset_slot(int slot);

    uint8_t* base_ = nullptr;
    uint32_t slots_ = 0;
    uint32_t state_bytes_ = 0;
    uint32_t conv_channels_ = 0;
    uint32_t conv_window_ = 0;
    uint32_t r_ = 0;
    uint32_t jb_ = 0;
    uint32_t used_ = 0;
};

inline KvArena::KvArena(uint32_t slots, uint32_t state_bytes, uint32_t conv_channels,
                        uint32_t conv_window, uint32_t replay_tokens,
                        uint32_t journal_bytes_per_token)
    : slots_(slots), state_bytes_(state_bytes), conv_channels_(conv_channels),
      conv_window_(conv_window), r_(replay_tokens), jb_(journal_bytes_per_token) {
    const uint64_t conv_bytes = static_cast<uint64_t>(conv_channels_) * conv_rows() * sizeof(float);
    const uint64_t journal_bytes = static_cast<uint64_t>(r_) * jb_;
    const uint64_t need = kArenaHeaderBytes + state_bytes_ + conv_bytes + journal_bytes;
    const uint64_t page_total = static_cast<uint64_t>(slots_) * kArenaPageBytes;
    if (need <= kArenaPageBytes) {
        if (::posix_memalign(reinterpret_cast<void**>(&base_), 64, page_total) != 0) base_ = nullptr;
    }
    if (base_) {
        std::memset(base_, 0, page_total);
        // Нулевая страница — это владелец 0, а не «свободна»: размечаем явно.
        for (uint32_t i = 0; i < slots_; ++i) {
            auto* h = reinterpret_cast<ArenaHeader*>(base_ + static_cast<uint64_t>(i) * kArenaPageBytes);
            h->owner = kOwnerNone;
        }
    }
}

inline KvArena::~KvArena() { std::free(base_); }

inline uint8_t* KvArena::page(int slot) {
    return valid(slot) ? base_ + static_cast<uint64_t>(slot) * kArenaPageBytes : nullptr;
}

inline ArenaHeader* KvArena::header(int slot) {
    return page(slot) ? reinterpret_cast<ArenaHeader*>(page(slot)) : nullptr;
}

inline const ArenaHeader* KvArena::header(int slot) const {
    return valid(slot)
               ? reinterpret_cast<const ArenaHeader*>(base_ + static_cast<uint64_t>(slot) * kArenaPageBytes)
               : nullptr;
}

inline uint8_t* KvArena::state(int slot) {
    uint8_t* p = page(slot);
    return p ? p + kArenaHeaderBytes : nullptr;
}

inline uint8_t* KvArena::conv_row(int slot, uint32_t row) {
    uint8_t* s = state(slot);
    if (!s || row >= conv_rows()) return nullptr;
    const uint64_t row_bytes = static_cast<uint64_t>(conv_channels_) * sizeof(float);
    return s + state_bytes_ + row * row_bytes;
}

inline uint32_t KvArena::conv_pending(int slot) const {
    const ArenaHeader* h = header(slot);
    return h ? h->conv_pending : 0;
}

inline uint8_t* KvArena::conv_push(int slot) {
    ArenaHeader* h = header(slot);
    if (!h || h->owner == kOwnerNone || h->conv_pending >= r_ + 1) return nullptr;
    uint8_t* row = conv_row(slot, conv_window_ + h->conv_pending);
    if (row) ++h->conv_pending;
    return row;
}

inline bool KvArena::conv_commit(int slot) {
    ArenaHeader* h = header(slot);
    if (!h || h->owner == kOwnerNone) return false;
    const uint32_t p = h->conv_pending;
    if (p == 0) return true;
    const uint64_t row_bytes = static_cast<uint64_t>(conv_channels_) * sizeof(float);
    // Окно сдвигается на p строк: [p, p+window) -> [0, window).
    std::memmove(conv_row(slot, 0), conv_row(slot, p), static_cast<size_t>(row_bytes * conv_window_));
    h->conv_pending = 0;
    return true;
}

inline void KvArena::conv_drop(int slot) {
    ArenaHeader* h = header(slot);
    if (h) h->conv_pending = 0;
}

inline uint8_t* KvArena::journal(int slot) {
    const ArenaHeader* h = header(slot);
    if (!h || !(h->flags & kFlagJournal)) return nullptr;
    const uint64_t conv_bytes = static_cast<uint64_t>(conv_channels_) * conv_rows() * sizeof(float);
    return state(slot) + state_bytes_ + conv_bytes;
}

inline uint8_t* KvArena::journal_token(int slot, uint32_t token) {
    uint8_t* j = journal(slot);
    if (!j || token >= r_) return nullptr;
    return j + static_cast<uint64_t>(token) * jb_;
}

inline void KvArena::clear_journal(int slot) {
    uint8_t* j = state(slot);
    if (j) {
        const uint64_t conv_bytes = static_cast<uint64_t>(conv_channels_) * conv_rows() * sizeof(float);
        std::memset(state(slot) + state_bytes_ + conv_bytes, 0,
                    static_cast<size_t>(r_) * jb_);
    }
    ArenaHeader* h = header(slot);
    if (h) h->flags &= ~kFlagJournal;
}

inline void KvArena::reset_slot(int slot) {
    ArenaHeader* h = header(slot);
    if (!h) return;
    clear_journal(slot);
    h->owner = kOwnerNone;
    h->layer = 0;
    h->commit_gen = 0;
    h->n_rep = 0;
    h->log_head = 0;
    h->conv_pending = 0;
    h->uses = 0;
    h->last_use = 0;
    h->flags = 0;
}

inline int KvArena::find(uint32_t owner, uint32_t layer) const {
    if (owner == kOwnerNone) return -1;
    for (uint32_t i = 0; i < slots_; ++i) {
        const ArenaHeader* h = header(static_cast<int>(i));
        if (h && h->owner == owner && h->layer == layer) return static_cast<int>(i);
    }
    return -1;
}

inline int KvArena::alloc(uint32_t owner, uint32_t layer, uint32_t clock) {
    if (owner == kOwnerNone || !base_) return -1;
    if (find(owner, layer) >= 0) return -1;
    for (uint32_t i = 0; i < slots_; ++i) {
        ArenaHeader* h = header(static_cast<int>(i));
        if (h && h->owner == kOwnerNone) {
            reset_slot(static_cast<int>(i));
            h->owner = owner;
            h->layer = layer;
            h->uses = 1;
            h->last_use = clock;
            ++used_;
            return static_cast<int>(i);
        }
    }
    return -1;
}

inline bool KvArena::free_slot(int slot) {
    if (!valid(slot)) return false;
    ArenaHeader* h = header(slot);
    if (!h || h->owner == kOwnerNone) return false;
    reset_slot(slot);
    --used_;
    return true;
}

inline int KvArena::victim(EvictPolicy policy) const {
    int best = -1;
    for (uint32_t i = 0; i < slots_; ++i) {
        const ArenaHeader* h = header(static_cast<int>(i));
        if (!h || h->owner == kOwnerNone) continue;
        if (best < 0) {
            best = static_cast<int>(i);
            continue;
        }
        const ArenaHeader* b = header(best);
        const bool take =
            policy == EvictPolicy::Recency ? h->last_use < b->last_use : h->uses < b->uses;
        if (take) best = static_cast<int>(i);
    }
    return best;
}

inline bool KvArena::remap(int from, int to) {
    if (!valid(from) || !valid(to) || from == to) return false;
    const ArenaHeader* fh = header(from);
    ArenaHeader* th = header(to);
    if (!fh || !th || fh->owner == kOwnerNone || th->owner != kOwnerNone) return false;
    std::memmove(base_ + static_cast<uint64_t>(to) * kArenaPageBytes,
                 base_ + static_cast<uint64_t>(from) * kArenaPageBytes, kArenaPageBytes);
    // Источник пуст; байты журнала и свёртки уже перенесены вместе со страницей.
    header(from)->owner = kOwnerNone;
    header(from)->layer = 0;
    header(from)->flags = 0;
    header(from)->conv_pending = 0;
    header(from)->uses = 0;
    header(from)->last_use = 0;
    return true;
}

inline void KvArena::touch(int slot, uint32_t clock) {
    ArenaHeader* h = header(slot);
    if (!h || h->owner == kOwnerNone) return;
    h->last_use = clock;
    if (h->uses != 0xFFFFFFFFu) ++h->uses;
}

inline bool KvArena::commit(int slot, uint64_t gen, uint32_t n_rep) {
    ArenaHeader* h = header(slot);
    if (!h || h->owner == kOwnerNone) return false;
    if (!conv_commit(slot)) return false;
    h->commit_gen = gen;
    h->n_rep = n_rep;
    h->log_head = 0;
    h->flags |= kFlagCommit;
    clear_journal(slot);
    return true;
}

inline bool KvArena::rollback(int slot, uint64_t gen, uint32_t* out_n_rep) {
    ArenaHeader* h = header(slot);
    if (!h || h->owner == kOwnerNone || !(h->flags & kFlagCommit)) return false;
    if (h->commit_gen != gen) return false;
    conv_drop(slot);
    if (out_n_rep) *out_n_rep = h->n_rep;
    h->log_head = h->n_rep;
    return true;
}

inline bool KvArena::append(int slot) {
    ArenaHeader* h = header(slot);
    if (!h || h->owner == kOwnerNone) return false;
    if (h->log_head >= r_) return false;
    ++h->log_head;
    h->flags |= kFlagJournal;
    return true;
}

}  // namespace vela::rt

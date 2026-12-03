// S6: арена рекуррентного состояния агента (Gated DeltaNet + история свёртки).
//
// Страница 4 МиБ: заголовок 64 КиБ, состояние 3,0 МиБ, история свёртки 120 КиБ и её копия
// на точке коммита ещё 120 КиБ — занято 82%. Заголовок лежит в самой странице: владелец,
// точка коммита, окно отката и голова журнала едут вместе с ней при переезде слота, а не
// хранятся в боковой таблице. В llama.cpp #31669 потеря этих полей при `find_slot` давала
// молчаливо неверные логиты.
//
// Журнал входов реплея — отдельная память на слот, но её жизнь связана со страницей:
// вытеснение состояния освобождает и журнал, обратного «журнал без состояния» не бывает.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace vela::rt {

inline constexpr uint32_t kArenaPageBytes = 4u << 20;
inline constexpr uint32_t kArenaHeaderBytes = 64u << 10;
inline constexpr uint32_t kArenaStateBytes = 3u << 20;    // 48*128*128*4 = 3145728
inline constexpr uint32_t kArenaHistBytes = 120u << 10;   // 3*10240*4 = 122880
inline constexpr uint32_t kOwnerNone = 0xFFFFFFFFu;
inline constexpr uint32_t kFlagCommit = 1u << 0;    // точка коммита валидна
inline constexpr uint32_t kFlagJournal = 1u << 1;   // журнал реплея валиден

struct ArenaHeader {
    uint32_t owner = kOwnerNone;
    uint32_t layer = 0;
    uint64_t commit_gen = 0;
    uint32_t n_rep = 0;
    uint32_t log_head = 0;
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
    // state_bytes/hist_bytes — раскладка модели; replay_tokens — глубина журнала (R).
    KvArena(uint32_t slots, uint32_t state_bytes = kArenaStateBytes,
            uint32_t hist_bytes = kArenaHistBytes, uint32_t replay_tokens = 7,
            uint32_t journal_bytes_per_token = 1u << 20);
    ~KvArena();
    KvArena(const KvArena&) = delete;
    KvArena& operator=(const KvArena&) = delete;

    uint32_t slots() const { return slots_; }
    uint32_t replay_tokens() const { return r_; }
    uint32_t used_slots() const { return used_; }
    uint32_t state_bytes() const { return state_bytes_; }
    uint32_t hist_bytes() const { return hist_bytes_; }
    uint64_t page_bytes() const { return static_cast<uint64_t>(slots_) * kArenaPageBytes; }
    uint64_t journal_bytes() const { return static_cast<uint64_t>(slots_) * r_ * jb_; }

    // Ищет страницу пары (owner, layer); -1, если её нет.
    int find(uint32_t owner, uint32_t layer) const;

    // Занимает свободный слот под пару. -1, если пара уже есть или свободных слотов нет.
    int alloc(uint32_t owner, uint32_t layer, uint32_t clock);

    // Освобождает слот вместе с журналом.
    bool free_slot(int slot);

    // Жертва вытеснения по политике; -1, если занятых слотов нет.
    int victim(EvictPolicy policy) const;

    // Переезд страницы: содержимое, заголовок и журнал переезжают в свободный слот.
    bool remap(int from, int to);

    // Отметка обращения для политик вытеснения.
    void touch(int slot, uint32_t clock);

    // Точка коммита: поколение и сколько токенов переиграть при откате.
    bool commit(int slot, uint64_t gen, uint32_t n_rep);

    // Новый токен в журнал; false, если журнал переполнен.
    bool append(int slot);

    // Откат на поколение gen: журнал после точки отбрасывается. false без валидной точки
    // или при другом поколении.
    bool rollback(int slot, uint64_t gen, uint32_t* out_n_rep);

    uint8_t* page(int slot);
    uint8_t* state(int slot);
    uint8_t* hist(int slot);
    uint8_t* hist_commit(int slot);
    // Восстанавливает историю из копии на точке коммита (перед реплеем принятых токенов).
    bool restore_hist(int slot);
    ArenaHeader* header(int slot);
    const ArenaHeader* header(int slot) const;
    // nullptr, если журнал невалиден (нет точки или страница освобождена).
    uint8_t* journal(int slot);

private:
    bool valid(int slot) const { return slot >= 0 && static_cast<uint32_t>(slot) < slots_; }
    void clear_journal(int slot);
    void reset_slot(int slot);

    uint8_t* base_ = nullptr;
    uint8_t* journal_ = nullptr;
    uint32_t slots_ = 0;
    uint32_t state_bytes_ = 0;
    uint32_t hist_bytes_ = 0;
    uint32_t r_ = 0;
    uint32_t jb_ = 0;
    uint32_t used_ = 0;
};

inline KvArena::KvArena(uint32_t slots, uint32_t state_bytes, uint32_t hist_bytes,
                        uint32_t replay_tokens, uint32_t journal_bytes_per_token)
    : slots_(slots), state_bytes_(state_bytes), hist_bytes_(hist_bytes),
      r_(replay_tokens), jb_(journal_bytes_per_token) {
    const uint64_t page_total = static_cast<uint64_t>(slots_) * kArenaPageBytes;
    const uint64_t jtotal = static_cast<uint64_t>(slots_) * r_ * jb_;
    if (::posix_memalign(reinterpret_cast<void**>(&base_), 64, page_total) != 0) base_ = nullptr;
    if (jtotal) {
        if (::posix_memalign(reinterpret_cast<void**>(&journal_), 64, jtotal) != 0) journal_ = nullptr;
    }
    if (base_ && (state_bytes_ + 2ull * hist_bytes_ + kArenaHeaderBytes > kArenaPageBytes)) {
        std::free(base_);
        base_ = nullptr;
    }
    if (base_) {
        std::memset(base_, 0, page_total);
        // Нулевая страница — это владелец 0, а не «свободна»: размечаем явно.
        for (uint32_t i = 0; i < slots_; ++i) {
            auto* h = reinterpret_cast<ArenaHeader*>(base_ + static_cast<uint64_t>(i) * kArenaPageBytes);
            h->owner = kOwnerNone;
        }
    }
    if (journal_) std::memset(journal_, 0, jtotal);
}

inline KvArena::~KvArena() {
    std::free(base_);
    std::free(journal_);
}

inline uint8_t* KvArena::page(int slot) {
    return valid(slot) ? base_ + static_cast<uint64_t>(slot) * kArenaPageBytes : nullptr;
}

inline ArenaHeader* KvArena::header(int slot) {
    return page(slot) ? reinterpret_cast<ArenaHeader*>(page(slot)) : nullptr;
}

inline const ArenaHeader* KvArena::header(int slot) const {
    return valid(slot) ? reinterpret_cast<const ArenaHeader*>(base_ + static_cast<uint64_t>(slot) * kArenaPageBytes)
                       : nullptr;
}

inline uint8_t* KvArena::state(int slot) {
    uint8_t* p = page(slot);
    return p ? p + kArenaHeaderBytes : nullptr;
}

inline uint8_t* KvArena::hist(int slot) {
    uint8_t* s = state(slot);
    return s ? s + state_bytes_ : nullptr;
}

inline uint8_t* KvArena::hist_commit(int slot) {
    uint8_t* h = hist(slot);
    return h ? h + hist_bytes_ : nullptr;
}

inline bool KvArena::restore_hist(int slot) {
    const ArenaHeader* h = header(slot);
    if (!h || h->owner == kOwnerNone || !(h->flags & kFlagCommit)) return false;
    std::memcpy(hist(slot), hist_commit(slot), hist_bytes_);
    return true;
}

inline uint8_t* KvArena::journal(int slot) {
    const ArenaHeader* h = header(slot);
    if (!h || !(h->flags & kFlagJournal) || !journal_) return nullptr;
    return journal_ + static_cast<uint64_t>(slot) * r_ * jb_;
}

inline void KvArena::clear_journal(int slot) {
    uint8_t* j = journal_ ? journal_ + static_cast<uint64_t>(slot) * r_ * jb_ : nullptr;
    if (j) std::memset(j, 0, static_cast<size_t>(r_) * jb_);
    ArenaHeader* h = header(slot);
    if (h) h->flags &= ~kFlagJournal;
}

inline void KvArena::reset_slot(int slot) {
    ArenaHeader* h = header(slot);
    if (!h) return;
    h->owner = kOwnerNone;
    h->layer = 0;
    h->commit_gen = 0;
    h->n_rep = 0;
    h->log_head = 0;
    h->uses = 0;
    h->last_use = 0;
    h->flags = 0;
    clear_journal(slot);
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
        const bool take = policy == EvictPolicy::Recency ? h->last_use < b->last_use
                                                         : h->uses < b->uses;
        if (take) best = static_cast<int>(i);
    }
    return best;
}

inline bool KvArena::remap(int from, int to) {
    if (!valid(from) || !valid(to) || from == to) return false;
    const ArenaHeader* fh = header(from);
    ArenaHeader* th = header(to);
    if (!fh || !th || fh->owner == kOwnerNone || th->owner != kOwnerNone) return false;
    const uint8_t* src = base_ + static_cast<uint64_t>(from) * kArenaPageBytes;
    uint8_t* dst = base_ + static_cast<uint64_t>(to) * kArenaPageBytes;
    std::memmove(dst, src, kArenaPageBytes);
    if (journal_ && (fh->flags & kFlagJournal)) {
        const uint8_t* js = journal_ + static_cast<uint64_t>(from) * r_ * jb_;
        uint8_t* jd = journal_ + static_cast<uint64_t>(to) * r_ * jb_;
        std::memcpy(jd, js, static_cast<size_t>(r_) * jb_);
    }
    // Источник остаётся пустым, но журнал источника гасим уже после копирования.
    ArenaHeader* nh = header(from);
    nh->owner = kOwnerNone;
    nh->layer = 0;
    nh->flags = 0;
    nh->uses = 0;
    nh->last_use = 0;
    clear_journal(from);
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
    h->commit_gen = gen;
    h->n_rep = n_rep;
    h->log_head = 0;
    h->flags |= kFlagCommit;
    // Снимок истории на коммите: 120 КиБ дешевле её реплея, состояние восстанавливается прогоном.
    std::memcpy(hist_commit(slot), hist(slot), hist_bytes_);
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

inline bool KvArena::rollback(int slot, uint64_t gen, uint32_t* out_n_rep) {
    ArenaHeader* h = header(slot);
    if (!h || h->owner == kOwnerNone || !(h->flags & kFlagCommit)) return false;
    if (h->commit_gen != gen) return false;
    if (out_n_rep) *out_n_rep = h->n_rep;
    h->log_head = 0;
    h->flags &= ~kFlagJournal;
    return true;
}

}  // namespace vela::rt

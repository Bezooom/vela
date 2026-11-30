// Кэш арены: карта (страница пейджера, индекс шарда) -> host-слот.
// Слотов GPU нет. Жертва вытеснения только owner == 0.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

namespace vela {

inline constexpr uint32_t kNoPage = 0xffffffffu;

enum class FillKind : uint8_t { Hit = 0, Miss = 1, NoSlot = 2, Io = 3 };


class ArenaCache {
public:
    explicit ArenaCache(uint32_t host_slots) : host_n_(host_slots), slots_(nullptr) {
        if (host_slots == 0) {
            std::fprintf(stderr, "ArenaCache: need host slots > 0\n");
            std::abort();
        }
        slots_ = new Slot[host_slots];
        for (uint32_t i = 0; i < host_slots; ++i) slots_[i] = Slot{};
    }
    ArenaCache(const ArenaCache&) = delete;
    ArenaCache& operator=(const ArenaCache&) = delete;
    ~ArenaCache() { delete[] slots_; }

    uint32_t reads() const { return reads_; }
    uint32_t host_slots() const { return host_n_; }

    // Снять страницу с карты. Счётчик чтений не трогает: байты уже могли уйти на диск.
    void forget(uint32_t page) {
        const int i = find(page);
        if (i < 0) return;
        slots_[i] = Slot{};
    }

    void forget_owner(uint32_t owner) {
        if (owner == 0) return;
        for (uint32_t i = 0; i < host_n_; ++i) {
            if (slots_[i].page != kNoPage && slots_[i].owner == owner) slots_[i] = Slot{};
        }
    }

    // read(shard, host_slot) только на промахе. false: слот не записывать.
    template <class Read>
    FillKind fill(uint32_t page, uint32_t shard, uint32_t owner, Read read, uint32_t& slot_out) {
        const int have = find(page);
        if (have >= 0 && slots_[have].shard == shard) {
            slots_[have].tick = ++tick_;
            slots_[have].owner = owner;
            slot_out = uint32_t(have);
            return FillKind::Hit;
        }
        uint32_t slot = 0;
        if (have >= 0) {
            slot = uint32_t(have);
        } else {
            const int free = find_free();
            if (free >= 0) {
                slot = uint32_t(free);
            } else {
                const int vic = victim_unowned();
                if (vic < 0) return FillKind::NoSlot;
                slot = uint32_t(vic);
            }
        }
        if (!read(shard, slot)) {
            slots_[slot] = Slot{};
            return FillKind::Io;
        }
        ++reads_;
        slots_[slot].page = page;
        slots_[slot].shard = shard;
        slots_[slot].owner = owner;
        slots_[slot].tick = ++tick_;
        slot_out = slot;
        return FillKind::Miss;
    }

    bool holds(uint32_t page, uint32_t shard) const {
        const int i = find(page);
        return i >= 0 && slots_[i].shard == shard;
    }
    int host_index(uint32_t page) const { return find(page); }

private:
    struct Slot {
        uint32_t page = kNoPage;
        uint32_t shard = kNoPage;
        uint32_t owner = 0;
        uint64_t tick = 0;
    };

    int find(uint32_t page) const {
        for (uint32_t i = 0; i < host_n_; ++i) {
            if (slots_[i].page == page) return static_cast<int>(i);
        }
        return -1;
    }

    int find_free() const {
        for (uint32_t i = 0; i < host_n_; ++i) {
            if (slots_[i].page == kNoPage) return static_cast<int>(i);
        }
        return -1;
    }

    int victim_unowned() const {
        int cold = -1;
        for (uint32_t i = 0; i < host_n_; ++i) {
            if (slots_[i].page == kNoPage || slots_[i].owner != 0) continue;
            if (cold < 0 || slots_[i].tick < slots_[cold].tick) cold = static_cast<int>(i);
        }
        return cold;
    }

    uint32_t host_n_;
    uint32_t reads_ = 0;
    uint64_t tick_ = 0;
    Slot* slots_;
};

}  // namespace vela

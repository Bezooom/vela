// Контракт: docs/contract.md. Срез 0: хостовый пейджер без CUDA.
#pragma once

#include <cstdint>
#include <ctime>
#include <new>

namespace vela {

inline constexpr uint32_t kPageBytes = 4u * 1024u * 1024u;
inline constexpr uint32_t kAlign = 4096;
inline constexpr uint32_t kMaxPages = 16384;
inline constexpr uint32_t kGpuSlackBytes = 256u * 1024u * 1024u;
inline constexpr uint32_t kFrameBytes = 24;
inline constexpr uint32_t kMagic = 0x414C4556u;  // 'VELA' little-endian
inline constexpr uint16_t kVersion = 1;
inline constexpr uint32_t kCmdRing = 64;
inline constexpr uint32_t kTraceRing = 256;

enum class Device : uint8_t { Host = 0, Gpu0 = 1, Gpu1 = 2 };
enum class State : uint8_t { Free = 0, Inflight = 1, Resident = 2 };
enum class Op : uint16_t { Hello = 0, Stat = 1, Alloc = 2, Free = 3, Trace = 4, Touch = 5, Fill = 6, Sum = 7, Hint = 8 };
enum class Status : int32_t {
    Ok = 0, Full = 1, BadId = 2, BadOp = 3, Denied = 4, Busy = 5
};

// Политика выбора жертвы при бюджете (ADR-0019). Recency – давность последнего
// обращения; UseCount – частота обращений, при равенстве побеждает давность.
enum class EvictPolicy : uint8_t { Recency = 0, UseCount = 1 };
inline constexpr uint32_t kNoEvict = 0xFFFFFFFFu;

struct Page {
    uint32_t id;
    uint32_t owner;  // 0 = нет, иначе id соединения
    Device device;
    State state;
    uint8_t pad[6];
    uint64_t host_off;
    uint64_t dev_addr;  // 0, пока нет устройства
    uint64_t tick;      // метка последнего alloc/Fill/Sum (логические часы демона)
    uint32_t uses;      // число обращений для UseCount
};

struct Frame {
    uint32_t magic;
    uint16_t version;
    uint16_t op;
    uint32_t payload_len;
    int32_t status;
    uint32_t page_id;
    uint32_t device;
};

static_assert(sizeof(Frame) == kFrameBytes);

// След: кольцо kTraceRing, затирает старые. Стадии по контракту.
enum Stage : uint8_t { kStageAlloc = 0, kStageFree = 1, kStageRead = 2, kStageH2D = 3,
                       kStageEvict = 4 };

struct TraceRec {
    uint32_t page_id;
    int32_t status;
    uint64_t ns;  // CLOCK_MONOTONIC
    uint8_t stage;
};

// Провод записи следа: 16 байт, little-endian. Не sizeof(TraceRec): у структуры есть паддинг.
inline constexpr uint32_t kTraceWireBytes = 16;

inline void store_le(uint8_t* p, uint64_t v, int n) {
    for (int i = 0; i < n; ++i) p[i] = uint8_t(v >> (8 * i));
}
inline uint64_t load_le(const uint8_t* p, int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}
inline void pack_trace(uint8_t out[kTraceWireBytes], const TraceRec& r) {
    store_le(out, r.ns, 8);
    store_le(out + 8, r.page_id, 4);
    out[12] = r.stage;
    out[13] = uint8_t(r.status);
    out[14] = 0;
    out[15] = 0;
}
inline TraceRec unpack_trace(const uint8_t in[kTraceWireBytes]) {
    TraceRec r{};
    r.ns = load_le(in, 8);
    r.page_id = uint32_t(load_le(in + 8, 4));
    r.stage = in[12];
    r.status = int32_t(in[13]);
    return r;
}

// p95/p99 разностей соседних меток. nearest-rank: ceil(p * gaps) - 1.
// false, если интервалов нет. Один проход, буфер на стеке, без malloc.
struct GapStats {
    bool ok;
    uint32_t gaps;
    uint64_t p95_ns;
    uint64_t p99_ns;
};
inline GapStats gap_stats(const uint64_t* ts, uint32_t n) {
    GapStats out{false, 0, 0, 0};
    if (n < 2) return out;
    uint64_t gaps[kTraceRing];
    for (uint32_t i = 1; i < n && out.gaps < kTraceRing; ++i) {
        if (ts[i] >= ts[i - 1]) gaps[out.gaps++] = ts[i] - ts[i - 1];
    }
    if (out.gaps == 0) return out;
    for (uint32_t i = 1; i < out.gaps; ++i) {
        uint64_t v = gaps[i];
        uint32_t j = i;
        while (j > 0 && gaps[j - 1] > v) {
            gaps[j] = gaps[j - 1];
            --j;
        }
        gaps[j] = v;
    }
    uint32_t r95 = (out.gaps * 95u + 99u) / 100u;
    uint32_t r99 = (out.gaps * 99u + 99u) / 100u;
    if (r95 == 0) r95 = 1;
    if (r99 == 0) r99 = 1;
    out.p95_ns = gaps[r95 - 1];
    out.p99_ns = gaps[r99 - 1];
    out.ok = true;
    return out;
}

// Интерфейс среза 7 сохранён: p95 считается из того же отсортированного ряда.
struct GapP95 {
    bool ok;
    uint32_t gaps;
    uint64_t ns;
};
inline GapP95 gap_p95(const uint64_t* ts, uint32_t n) {
    const GapStats s = gap_stats(ts, n);
    return GapP95{s.ok, s.gaps, s.p95_ns};
}

class Pager {
public:
    // Одна аллокация при старте. Путь alloc/free ниже не зовёт new и malloc.
    explicit Pager(uint32_t page_count)
        : pages_(new Page[page_count]),
          stack_(new uint32_t[page_count]),
          count_(page_count),
          top_(page_count) {
        for (uint32_t i = 0; i < page_count; ++i) {
            pages_[i] = Page{i, 0, Device::Host, State::Free, {0},
                             uint64_t(i) * kPageBytes, 0, 0, 0};
            stack_[i] = i;  // LIFO: верх стека — последний id
        }
    }

    Pager(const Pager&) = delete;
    Pager& operator=(const Pager&) = delete;
    ~Pager() {
        delete[] pages_;
        delete[] stack_;
    }

    // CUDA-пулы задают базу и число слотов на карту. id >= pages остаётся без
    // device-адреса: в режиме --cuda демон берёт pages = min(пулов), поэтому
    // это защита, а не штатный путь.
    void configure_device(Device d, uint64_t base, uint32_t pages) {
        const uint8_t i = uint8_t(d);
        if (i < 3) {
            dev_base_[i] = base;
            dev_pages_[i] = pages;
        }
    }

    struct Result {
        Status status;
        uint32_t page_id;
        uint32_t evicted = kNoEvict;  // id вытесненной страницы, kNoEvict = не было
    };

    // Бюджет на владельца (ADR-0019): 0 = выключен, поведение v1. При включённом
    // бюджете владелец не держит больше per_owner страниц:_alloc вытесняет его
    // собственную страницу по политике; при пустом пуле жертва ищется по всей
    // арене. Страницы – кэш весов, вытеснение безопасно: данные вернутся с диска.
    // Бюджет включается только когда он ёмкости меньше: иначе он ничего
    // не ограничивает и v1-поведение (Full на пустом пуле) остаётся.
    void configure_budget(uint32_t per_owner, EvictPolicy policy) {
        budget_ = (per_owner != 0 && per_owner < count_) ? per_owner : 0;
        policy_ = policy;
    }
    uint32_t budget() const { return budget_; }
    EvictPolicy policy() const { return policy_; }
    uint32_t evicts() const { return evicts_; }

    // Срез 0: Free сразу в Resident, диска нет. owner = id соединения, 0 = без владельца.
    Result alloc(uint32_t owner, Device device) {
        uint32_t evicted = kNoEvict;
        if (owner != 0 && owner <= kCmdRing && budget_ != 0 &&
            owner_cnt_[owner] >= budget_) {
            const int v = victim_of(owner);
            if (v >= 0) { evict(uint32_t(v)); evicted = uint32_t(v); }
        }
        if (top_ == 0 && budget_ != 0) {
            const int v = victim_any();
            if (v >= 0) { evict(uint32_t(v)); evicted = uint32_t(v); }
        }
        if (top_ == 0) {
            trace(kStageAlloc, 0, Status::Full);
            return {Status::Full, 0, kNoEvict};
        }
        const uint32_t id = stack_[--top_];
        Page& p = pages_[id];
        p.state = State::Resident;
        p.owner = owner;
        p.device = device;
        p.dev_addr = 0;
        p.tick = ++clock_;
        p.uses = 1;
        if (owner != 0 && owner <= kCmdRing) ++owner_cnt_[owner];
        const uint8_t di = uint8_t(device);
        if (di < 3 && dev_base_[di] != 0 && id < dev_pages_[di]) {
            p.dev_addr = dev_base_[di] + uint64_t(id) * kPageBytes;
        }
        trace(kStageAlloc, id, Status::Ok);
        return {Status::Ok, id, evicted};
    }

    // Реальное обращение к странице (Fill, Sum): обновляет метки политики.
    // Без этого UseCount считает только alloc.
    void use(uint32_t id) {
        if (id >= count_) return;
        Page& p = pages_[id];
        if (p.state == State::Free) return;
        p.tick = ++clock_;
        if (p.uses != 0xFFFFFFFFu) ++p.uses;
    }

    // Свободная страница: BadId, стек не трогать. Inflight: Busy. Чужой owner: Denied.
    Result free_page(uint32_t id, uint32_t owner) {
        if (id >= count_ || pages_[id].state == State::Free) {
            trace(kStageFree, id, Status::BadId);
            return {Status::BadId, id, kNoEvict};
        }
        Page& p = pages_[id];
        if (p.state == State::Inflight) {
            trace(kStageFree, id, Status::Busy);
            return {Status::Busy, id, kNoEvict};
        }
        if (p.owner != owner) {
            trace(kStageFree, id, Status::Denied);
            return {Status::Denied, id, kNoEvict};
        }
        if (p.owner != 0 && p.owner <= kCmdRing) --owner_cnt_[p.owner];
        p.state = State::Free;
        p.owner = 0;
        p.device = Device::Host;
        p.dev_addr = 0;
        p.tick = 0;
        p.uses = 0;
        stack_[top_++] = id;
        trace(kStageFree, id, Status::Ok);
        return {Status::Ok, id, kNoEvict};
    }

    // Обрыв сокета: все страницы owner возвращаются в стек, включая Inflight.
    void release_owner(uint32_t owner) {
        for (uint32_t i = 0; i < count_; ++i) {
            Page& p = pages_[i];
            if (p.state != State::Free && p.owner == owner) {
                if (owner != 0 && owner <= kCmdRing) --owner_cnt_[owner];
                p.state = State::Free;
                p.owner = 0;
                p.device = Device::Host;
                p.dev_addr = 0;
                p.tick = 0;
                p.uses = 0;
                stack_[top_++] = i;
                trace(kStageFree, i, Status::Ok);
            }
        }
    }

    // Тестовый хук и будущий срез 2: Resident -> Inflight.
    bool mark_inflight(uint32_t id) {
        if (id >= count_ || pages_[id].state != State::Resident) return false;
        pages_[id].state = State::Inflight;
        return true;
    }

    uint32_t free_count() const { return top_; }
    uint32_t page_count() const { return count_; }

    const Page& page(uint32_t id) const { return pages_[id]; }

    // Учёт бюджета (ADR-0019): страницы владельца и всего демона. Bytes – ровно
    // страницы × 4 МиБ, расчёт сходится с учётом без погрешности.
    uint32_t owner_pages(uint32_t owner) const {
        return owner != 0 && owner <= kCmdRing ? owner_cnt_[owner] : 0;
    }
    uint64_t owner_bytes(uint32_t owner) const {
        return uint64_t(owner_pages(owner)) * kPageBytes;
    }
    uint32_t resident_count() const { return count_ - top_; }
    uint64_t resident_bytes() const { return uint64_t(resident_count()) * kPageBytes; }
    uint32_t evict_total() const { return evicts_; }

    // Доступ к следу: trace_get(0) — самая свежая запись.
    uint32_t trace_count() const {
        const uint32_t n = trace_total_ > kTraceRing ? kTraceRing : trace_total_;
        return n;
    }
    TraceRec trace_get(uint32_t from_newest) const {
        return ring_[(trace_total_ - 1 - from_newest) & (kTraceRing - 1)];
    }
    // След снаружи кольца alloc/free: Read на промахе шарда. Не на горячем пути пейджера.
    void note(Stage stage, uint32_t page_id, Status status) { trace(stage, page_id, status); }

private:
    // Жертва среди Resident-страниц владельца; Inflight не вытесняется.
    int victim_of(uint32_t owner) const {
        int best = -1;
        for (uint32_t i = 0; i < count_; ++i) {
            const Page& p = pages_[i];
            if (p.state != State::Resident || p.owner != owner) continue;
            if (best < 0) { best = int(i); continue; }
            const Page& b = pages_[best];
            const bool take = policy_ == EvictPolicy::Recency
                                  ? p.tick < b.tick
                                  : (p.uses != b.uses ? p.uses < b.uses : p.tick < b.tick);
            if (take) best = int(i);
        }
        return best;
    }

    // Жертва по всей арене, когда пул пуст (страницы – кэш, данные вернутся с диска).
    int victim_any() const {
        int best = -1;
        for (uint32_t i = 0; i < count_; ++i) {
            const Page& p = pages_[i];
            if (p.state != State::Resident || p.owner == 0) continue;
            if (best < 0) { best = int(i); continue; }
            const Page& b = pages_[best];
            const bool take = policy_ == EvictPolicy::Recency
                                  ? p.tick < b.tick
                                  : (p.uses != b.uses ? p.uses < b.uses : p.tick < b.tick);
            if (take) best = int(i);
        }
        return best;
    }

    // Вытеснение = free с другой стадией в следе: страница возвращается в стек,
    // владелец теряет её из учёта. Вытесненный id уходит вызывающему, чтобы тот
    // почистил кэш арены (владелец кэша – velad, не пейджер).
    void evict(uint32_t id) {
        Page& p = pages_[id];
        if (p.owner != 0 && p.owner <= kCmdRing) --owner_cnt_[p.owner];
        p.state = State::Free;
        p.owner = 0;
        p.device = Device::Host;
        p.dev_addr = 0;
        p.tick = 0;
        p.uses = 0;
        stack_[top_++] = id;
        ++evicts_;
        trace(kStageEvict, id, Status::Ok);
    }

    void trace(Stage stage, uint32_t page_id, Status status) {
        timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        TraceRec rec;
        rec.page_id = page_id;
        rec.status = int32_t(status);
        rec.ns = uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
        rec.stage = stage;
        ring_[trace_total_ & (kTraceRing - 1)] = rec;
        ++trace_total_;
    }

    Page* pages_;
    uint32_t* stack_;
    uint32_t count_;
    uint32_t top_;
    TraceRec ring_[kTraceRing];
    uint32_t trace_total_ = 0;
    uint64_t dev_base_[3] = {};
    uint32_t dev_pages_[3] = {};
    // Бюджет: 0 = выключен (v1). owner_cnt_ индексируется conn_id 1..kCmdRing.
    uint32_t budget_ = 0;
    EvictPolicy policy_ = EvictPolicy::Recency;
    uint32_t owner_cnt_[kCmdRing + 1] = {};
    uint64_t clock_ = 0;
    uint32_t evicts_ = 0;
};

}  // namespace vela

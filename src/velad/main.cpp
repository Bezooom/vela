// velad: сокет v1 поверх пейджера. Хостовый по умолчанию, --cuda — реальные
// device-страницы на двух картах. Контракт: docs/contract.md.
// Сборка: g++ -std=c++20 -Isrc src/velad/main.cpp; с CUDA: nvcc + cuda_pool.cu.
#include <vela/pager.hpp>
#include <vela/arena.hpp>
#include <vela/shard.hpp>
#include <vela/cuda_pool.hpp>
#include <vela/uring.hpp>

#include <arpa/inet.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <pthread.h>

#define CHECK_DIE(cond)                                                     \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "die %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

using namespace vela;

namespace {

struct Cmd {
    uint32_t conn_id;
    Frame f;
    uint32_t extra = 0;  // индекс шарда для Fill, заполнен до push
};

// Кольцо на kCmdRing слотов: поток сокета пишет, поток демона читает.
struct CmdRing {
    Cmd slots[kCmdRing];
    std::atomic<uint32_t> head{0};  // пишет сокет-поток
    std::atomic<uint32_t> tail{0};  // читает демон-поток
    bool push(const Cmd& c) {
        const uint32_t h = head.load(std::memory_order_relaxed);
        if (h - tail.load(std::memory_order_acquire) >= kCmdRing) return false;
        slots[h % kCmdRing] = c;
        head.store(h + 1, std::memory_order_release);
        return true;
    }
    bool pop(Cmd& c) {
        const uint32_t t = tail.load(std::memory_order_relaxed);
        if (t == head.load(std::memory_order_acquire)) return false;
        c = slots[t % kCmdRing];
        tail.store(t + 1, std::memory_order_release);
        return true;
    }
};

Pager* g_pager = nullptr;
// conn_id (1..64) -> fd, 0 = пусто. Читает сокет-поток, пишет поток демона.
std::atomic<int> g_conns[kCmdRing];
CmdRing g_ring;
std::atomic<uint32_t> g_next_conn{1};
std::atomic<bool> g_stop{false};

// Шард необязателен. Без него Fill отвечает BadOp. Кэш помнит индекс шарда
// в host-слоте и не читает диск повторно для той же пары (страница, индекс).
struct ShardIo {
    int fd = -1;
    ShardHeader hdr{};
    ArenaCache* cache = nullptr;
    void* buf = nullptr;  // только без CUDA
    void* rep[kH2dHostSlots] = {};
    void* d2h = nullptr;  // приёмник чтения страницы с GPU, не источник H2D
    bool pinned = false;
    // Подсказка (Op::Hint): отдельное кольцо io_uring и выровненный буфер.
    // Владелец всех полей ниже — только поток демона.
    UringReader* hint_ring = nullptr;
    uint8_t* hint_buf = nullptr;
    uint32_t hint_ix = 0xFFFFFFFFu;    // индекс шарда в hint_buf
    uint32_t hint_want = 0xFFFFFFFFu;  // запрошенная подсказка, ещё не выдана
    bool hint_have = false;          // hint_buf держит готовые байты
    bool hint_busy = false;          // чтение в полёте
};
ShardIo* g_shard = nullptr;
UringReader* g_uring = nullptr;    // свой io_uring на syscalls, без liburing


bool open_shard(const char* path) {
    std::string err;
    ShardHeader hdr{};
    if (!read_shard_header(path, hdr, err)) {
        std::fprintf(stderr, "shard: %s\n", err.c_str());
        return false;
    }
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "shard open: %s\n", std::strerror(errno));
        return false;
    }
    // В CUDA-сборке читаем сразу в pinned-слоты бэкенда: cudaMemcpyAsync
    // из pageable-памяти не был бы асинхронным. Без CUDA — выровненный буфер.
    bool pinned = true;
    for (uint32_t i = 0; i < kH2dHostSlots; ++i) {
        if (cuda_host_slot(i) == nullptr) pinned = false;
    }
    void* buf = nullptr;
    if (!pinned && posix_memalign(&buf, kAlign, kPageBytes) != 0) {
        close(fd);
        std::fprintf(stderr, "shard align\n");
        return false;
    }
    auto* s = new ShardIo;
    s->fd = fd;
    s->hdr = hdr;
    s->buf = buf;
    s->pinned = pinned;
    if (!pinned) {
        for (uint32_t i = 0; i < kH2dHostSlots; ++i) {
            if (posix_memalign(&s->rep[i], kAlign, kPageBytes) != 0) {
                std::fprintf(stderr, "shard align\n");
                close(fd);
                delete s;
                return false;
            }
        }
    }
    if (pinned && posix_memalign(&s->d2h, kAlign, kPageBytes) != 0) {
        std::fprintf(stderr, "shard align\n");
        close(fd);
        delete s;
        return false;
    }
    // Подсказка: своё кольцо и выровненный буфер. Без них Hint отвечает BadOp.
    char uerr[256];
    s->hint_ring = new UringReader;
    if (!s->hint_ring->init(8, uerr, sizeof(uerr))) {
        std::fprintf(stderr, "hint: %s\n", uerr);
        delete s->hint_ring;
        s->hint_ring = nullptr;
    }
    if (posix_memalign(reinterpret_cast<void**>(&s->hint_buf), kAlign, kPageBytes) != 0) {
        s->hint_buf = nullptr;
    }
    s->cache = new ArenaCache(kH2dHostSlots);
    g_shard = s;
    return true;
}


static uint64_t sum_words(const void* p) {
    const auto* w = static_cast<const uint32_t*>(p);
    uint64_t s = 0;
    for (uint32_t i = 0; i < kPageBytes / 4; ++i) s += w[i];
    return s;
}

static int rep_slot(uint32_t page) {
    if (g_shard == nullptr || g_shard->cache == nullptr) return -1;
    return g_shard->cache->host_index(page);
}

static Status fill_owned(uint32_t page, uint32_t shard_ix, uint32_t owner, uint32_t& dev_out) {
    dev_out = 0;
    if (g_shard == nullptr || g_shard->cache == nullptr || g_pager == nullptr) return Status::BadOp;
    if (page >= g_pager->page_count()) return Status::BadId;
    const Page pg = g_pager->page(page);
    dev_out = uint32_t(pg.device);
    if (pg.state == State::Free) return Status::BadId;
    if (pg.owner != owner) return Status::Denied;
    if (pg.state == State::Inflight) return Status::Busy;
    if (pg.device != Device::Gpu0) return Status::BadOp;
    if (shard_ix >= g_shard->hdr.page_count) return Status::BadId;
    auto read = [&](uint32_t shard, uint32_t slot) -> bool {
        void* dst = g_shard->pinned ? cuda_host_slot(slot) : g_shard->rep[slot];
        if (dst == nullptr) return false;
        // Подсказка уже принесла эти байты: диск не трогаем, копия 4 МиБ по RAM.
        if (g_shard->hint_have && g_shard->hint_ix == shard) {
            std::memcpy(dst, g_shard->hint_buf, kPageBytes);
            g_shard->hint_have = false;
            return true;
        }
        if (g_shard->pinned && !cuda_h2d_wait(slot)) return false;
        const off_t off = static_cast<off_t>(shard_page_off(shard));
        if (g_uring != nullptr) {
            char io_err[256];
            return g_uring->read(g_shard->fd, dst, kPageBytes, uint64_t(off), io_err, sizeof(io_err));
        }
        return ::pread(g_shard->fd, dst, kPageBytes, off) == static_cast<ssize_t>(kPageBytes);
    };
    uint32_t slot = 0;
    const FillKind kind = g_shard->cache->fill(page, shard_ix, owner, read, slot);
    if (kind == FillKind::NoSlot) return Status::Busy;
    if (kind == FillKind::Io) return Status::BadOp;
    if (kind == FillKind::Hit) return Status::Ok;
    g_pager->note(kStageRead, page, Status::Ok);
    if (g_shard->pinned) {
        if (pg.dev_addr == 0) {
            g_shard->cache->forget(page);
            return Status::BadOp;
        }
        if (!cuda_h2d_async(slot, pg.dev_addr) || !cuda_h2d_wait(slot)) {
            g_shard->cache->forget(page);
            return Status::BadOp;
        }
        g_pager->note(kStageH2D, page, Status::Ok);
    }
    return Status::Ok;
}

static Status sum_owned(uint32_t page, uint32_t owner, uint64_t& out, uint32_t& dev_out) {
    dev_out = 0;
    out = 0;
    if (g_pager == nullptr) return Status::BadOp;
    if (page >= g_pager->page_count()) return Status::BadId;
    const Page pg = g_pager->page(page);
    dev_out = uint32_t(pg.device);
    if (pg.state == State::Free) return Status::BadId;
    if (pg.owner != owner) return Status::Denied;
    const int slot = rep_slot(page);
    if (slot < 0 || g_shard == nullptr) return Status::BadOp;
    if (g_shard->pinned) {
        if (pg.dev_addr == 0) return Status::BadOp;
        if (!cuda_h2d_wait(uint32_t(slot))) return Status::BadOp;
        uint64_t gpu_sum = 0;
        if (!cuda_page_sum(pg.dev_addr, &gpu_sum)) return Status::BadOp;
        out = gpu_sum;
        return Status::Ok;
    }
    const void* src = g_shard->rep[slot];
    if (src == nullptr) return Status::BadOp;
    out = sum_words(src);
    return Status::Ok;
}


bool send_all(int fd, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < n) {
        const ssize_t w = write(fd, p + sent, n - sent);
        if (w > 0) {
            sent += size_t(w);
            continue;
        }
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd wait{fd, POLLOUT, 0};
            const int pr = poll(&wait, 1, 1000);
            if (pr > 0 && (wait.revents & POLLOUT)) continue;
        }
        return false;
    }
    return true;
}

// Не close: fd ещё в poll потока сокета. shutdown будит клиента (EOF) и
// даёт сокетному потоку POLLHUP, тот шлёт маркер, демон закрывает сам.
void drop_send(int fd) {
    if (fd > 0) shutdown(fd, SHUT_RDWR);
}

void send_frame(int fd, const Frame& f) {
    if (!send_all(fd, &f, sizeof(Frame))) drop_send(fd);
}

Frame make_resp(uint32_t dev, Status st, uint32_t page_id) {
    Frame r{};
    r.magic = kMagic;
    r.version = kVersion;
    r.op = 0xFFFF;  // ответ
    r.payload_len = 0;
    r.status = int32_t(st);
    r.page_id = page_id;
    r.device = dev;  // устройство страницы, не id соединения
    return r;
}

struct Conn {
    int fd;
    uint32_t id;
    uint8_t buf[kFrameBytes + 4];
    size_t have;
    size_t need;  // байт до push; не сбрасывать на каждом poll
};

// Поток сокета: accept, чтение кадров, push в кольцо. На полное кольцо — Busy,
// стек не трогаем. Никаких операций над Page. fd приняты non-blocking, кадр
// копится по частям: partial-read() не блокирует поток и других клиентов.
void socket_loop(int listen_fd) {
    Conn conns[kCmdRing];
    int nconn = 0;
    while (!g_stop.load(std::memory_order_relaxed)) {
        struct pollfd pf[kCmdRing + 1] = {};
        pf[0] = pollfd{listen_fd, POLLIN, 0};
        for (int i = 0; i < nconn; ++i) pf[i + 1] = pollfd{conns[i].fd, POLLIN, 0};
        const int pr = poll(pf, nfds_t(nconn + 1), 100);
        if (pr <= 0) continue;
        if (pf[0].revents & POLLIN) {
            const int fd = accept(listen_fd, nullptr, nullptr);
            if (fd >= 0) {
                fcntl(fd, F_SETFL, O_NONBLOCK);
                struct ucred uc{};
                socklen_t ul = sizeof(uc);
                if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &uc, &ul) == 0 &&
                    uc.uid == getuid()) {
                    uint32_t id = 0;
                    for (uint32_t c = 1; c <= kCmdRing; ++c) {
                        if (g_conns[c - 1] == 0) { id = c; break; }
                    }
                    if (id != 0 && nconn < (int)kCmdRing) {
                        g_conns[id - 1] = fd;
                        conns[nconn++] = Conn{fd, id, {}, 0, kFrameBytes};
                    } else {
                        send_frame(fd, make_resp(0, Status::Busy, 0));
                        close(fd);
                    }
                } else {
                    send_frame(fd, make_resp(0, Status::Denied, 0));
                    close(fd);
                }
            }
        }
        for (int i = 0; i < nconn; ++i) {
            if (!(pf[i + 1].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            bool dead = false;
            size_t& need = conns[i].need;
            while (conns[i].have < need) {
                const ssize_t r = read(conns[i].fd, conns[i].buf + conns[i].have,
                                       need - conns[i].have);
                if (r > 0) {
                    conns[i].have += (size_t)r;
                    if (conns[i].have >= kFrameBytes) {
                        Frame peek{};
                        std::memcpy(&peek, conns[i].buf, kFrameBytes);
                        const auto op = peek.op;
                        if ((op == uint16_t(Op::Fill) || op == uint16_t(Op::Hint)) &&
                            peek.payload_len == 4)
                            need = kFrameBytes + 4;
                    }
                    continue;
                }
                if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
                dead = true;
                break;
            }
            if (dead) {
                Cmd c{conns[i].id, {}};
                while (!g_ring.push(c)) usleep(200);
                conns[i] = conns[nconn - 1];
                --nconn;
                --i;
                continue;
            }
            if (conns[i].have < need) continue;
            Frame f{};
            std::memcpy(&f, conns[i].buf, kFrameBytes);
            uint32_t extra = 0;
            if (need == kFrameBytes + 4)
                std::memcpy(&extra, conns[i].buf + kFrameBytes, 4);
            conns[i].have = 0;
            conns[i].need = kFrameBytes;
            Cmd c{conns[i].id, f, extra};
            if (!g_ring.push(c)) {
                send_frame(conns[i].fd, make_resp(0, Status::Busy, 0));
            }
        }
    }
}

// Подсказка: выдача и приём только в потоке демона, в паузе между командами.
// В кольце io_uring в полёте один запрос; буфер подсказки не трогает страницы.
void pump_hint() {
    if (g_shard == nullptr || g_shard->hint_ring == nullptr || g_shard->hint_buf == nullptr) return;
    ShardIo* s = g_shard;
    if (s->hint_busy) {
        int res = 0;
        const int got = s->hint_ring->poll_read(&res);
        if (got <= 0) return;
        s->hint_busy = false;
        if (res == int(kPageBytes)) s->hint_have = true;
        return;
    }
    if (s->hint_want >= s->hdr.page_count) return;
    if (s->hint_have && s->hint_ix == s->hint_want) return;
    char err[128];
    s->hint_ix = s->hint_want;
    s->hint_have = false;  // пока читаем, старые байты не годятся
    if (!s->hint_ring->submit_read(s->fd, s->hint_buf, kPageBytes, shard_page_off(s->hint_want),
                                   err, sizeof(err))) {
        s->hint_ix = 0xFFFFFFFFu;
        return;
    }
    s->hint_busy = true;
}

// Поток демона: единственный владелец Page и стека.
void daemon_loop() {
    while (!g_stop.load(std::memory_order_relaxed)) {
        Cmd c;
        if (!g_ring.pop(c)) {
            pump_hint();  // конец итерации, кольцо команд пусто
            usleep(200);
            continue;
        }
        int fd = g_conns[c.conn_id - 1];
        const Frame& f = c.f;
        // Пустой кадр (f.magic==0) — маркер EOF от потока сокета.
        if (f.magic == 0) {
            g_pager->release_owner(c.conn_id);
            if (g_shard != nullptr && g_shard->cache != nullptr) g_shard->cache->forget_owner(c.conn_id);
            if (int eof_fd = g_conns[c.conn_id - 1]; eof_fd > 0) {
                close(eof_fd);
                g_conns[c.conn_id - 1] = 0;
            }
            continue;
        }
        Status st = Status::BadOp;
        uint32_t page_id = 0;
        uint32_t resp_dev = 0;
        const Op op = Op(f.op);
        const bool u32_payload = (op == Op::Fill || op == Op::Hint) && f.payload_len == 4;
        if (f.magic != kMagic || f.version != kVersion || (f.payload_len != 0 && !u32_payload)) {
            st = Status::BadOp;
        } else {
            switch (Op(f.op)) {
            case Op::Hello:
                st = Status::Ok;
                break;
            case Op::Stat:
                st = Status::Ok;
                page_id = g_pager->free_count();
                break;
            case Op::Alloc: {
                const Device d = Device(f.device);
                if (f.device > 2) {
                    st = Status::BadOp;
                } else {
                    auto r = g_pager->alloc(c.conn_id, d);
                    st = r.status;
                    page_id = r.page_id;
                    if (st == Status::Ok) resp_dev = uint32_t(d);
                    // Вытесненная страница уходит из кэша арены: её байты больше
                    // не принадлежат ни одному владельцу.
                    if (r.evicted != kNoEvict && g_shard != nullptr && g_shard->cache != nullptr)
                        g_shard->cache->forget(r.evicted);
                }
                break;
            }
            case Op::Free: {
                if (f.page_id < g_pager->page_count() &&
                    g_pager->page(f.page_id).state != State::Free)
                    resp_dev = uint32_t(g_pager->page(f.page_id).device);
                auto r = g_pager->free_page(f.page_id, c.conn_id);
                st = r.status;
                page_id = r.page_id;
                if (st == Status::Ok && g_shard != nullptr && g_shard->cache != nullptr)
                    g_shard->cache->forget(f.page_id);
                break;
            }
            case Op::Trace: {
                const uint32_t n = g_pager->trace_count();
                uint8_t pkt[kFrameBytes + kTraceRing * kTraceWireBytes];
                Frame r = make_resp(0, Status::Ok, n);
                r.payload_len = n * kTraceWireBytes;
                std::memcpy(pkt, &r, sizeof(r));
                for (uint32_t i = 0; i < n; ++i) {
                    pack_trace(pkt + sizeof(r) + i * kTraceWireBytes,
                               g_pager->trace_get(n - 1 - i));
                }
                if (fd > 0 && !send_all(fd, pkt, sizeof(r) + r.payload_len)) drop_send(fd);
                continue;
            }
            case Op::Touch:
                st = Status::BadOp;
                page_id = f.page_id;
                break;
            case Op::Fill:
                if (f.payload_len != 4) {
                    st = Status::BadOp;
                    if (f.page_id < g_pager->page_count())
                        resp_dev = uint32_t(g_pager->page(f.page_id).device);
                } else {
                    st = fill_owned(f.page_id, c.extra, c.conn_id, resp_dev);
                    // Реальное обращение: метки политики (tick, uses) обновляет
                    // Fill, а не только alloc. Иначе UseCount считает заявки.
                    if (st == Status::Ok) g_pager->use(f.page_id);
                }
                page_id = f.page_id;
                break;
            case Op::Hint: {
                if (g_shard == nullptr || g_shard->hint_ring == nullptr ||
                    g_shard->hint_buf == nullptr) {
                    st = Status::BadOp;
                } else if (f.payload_len != 4) {
                    st = Status::BadOp;
                } else if (c.extra >= g_shard->hdr.page_count) {
                    st = Status::BadId;
                } else {
                    // Ответ сразу: диск читает кольцо, а не поток демона.
                    g_shard->hint_want = c.extra;
                    st = Status::Ok;
                }
                break;
            }
            case Op::Sum: {
                uint64_t sum = 0;
                st = sum_owned(f.page_id, c.conn_id, sum, resp_dev);
                if (st == Status::Ok) g_pager->use(f.page_id);
                page_id = f.page_id;
                if (st == Status::Ok && fd > 0) {
                    uint8_t pkt[kFrameBytes + 8];
                    Frame r = make_resp(resp_dev, Status::Ok, page_id);
                    r.payload_len = 8;
                    std::memcpy(pkt, &r, sizeof(r));
                    std::memcpy(pkt + sizeof(r), &sum, 8);
                    if (!send_all(fd, pkt, sizeof(pkt))) drop_send(fd);
                    continue;
                }
                break;
            }
            default:
                st = Status::BadOp;
            }
        }
        if (fd > 0) send_frame(fd, make_resp(resp_dev, st, page_id));
    }
}

}  // namespace

int main(int argc, char** argv) {
    // Ответ мёртвому клиенту не должен убивать демон (EPIPE + SIGPIPE).
    signal(SIGPIPE, SIG_IGN);
    uint32_t pages = 0;  // 0 = авто: в --cuda режиме min(пулов), иначе 16
    const char* sock_path = nullptr;
    const char* shard_path = nullptr;
    bool use_cuda = false;
    bool strict = false;
    bool prefetch = false;
    bool use_uring = false;
    uint32_t budget = 48;  // страниц на владельца, 0 = выключен (v1)
    const char* policy_s = "recency";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pages") == 0 && i + 1 < argc) pages = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--socket") == 0 && i + 1 < argc) sock_path = argv[++i];
        else if (std::strcmp(argv[i], "--shard") == 0 && i + 1 < argc) shard_path = argv[++i];
        else if (std::strcmp(argv[i], "--cuda") == 0) use_cuda = true;
        else if (std::strcmp(argv[i], "--strict") == 0) strict = true;
        else if (std::strcmp(argv[i], "--prefetch") == 0) prefetch = true;
        else if (std::strcmp(argv[i], "--uring") == 0) use_uring = true;
        else if (std::strcmp(argv[i], "--budget") == 0 && i + 1 < argc) budget = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--policy") == 0 && i + 1 < argc) policy_s = argv[++i];
        else {
            std::printf("usage: velad [--pages N] [--socket PATH] [--shard PATH] [--cuda] [--strict] [--prefetch] [--uring]"
                        " [--budget N] [--policy recency|use]\n");
            return 2;
        }
    }
    if (use_uring && shard_path == nullptr) {
        std::fprintf(stderr, "--uring требует --shard\n");
        return 2;
    }
    if (prefetch) {
        std::fprintf(stderr, "prefetch disabled until Hint\n");
        return 2;
    }
    CudaPool pools[2] = {};
    if (use_cuda) {
        char err[256];
        if (!cuda_pools_init(pools, strict, err, sizeof(err))) {
            std::fprintf(stderr, "cuda: %s\n", err);
            cuda_pools_free(pools);
            return 1;
        }
        uint32_t gpu_pages = pools[0].pages < pools[1].pages ? pools[0].pages : pools[1].pages;
        if (pages == 0) pages = gpu_pages;
        if (pages > gpu_pages) {
            std::fprintf(stderr, "cuda: --pages %u exceeds pool %u\n", pages, gpu_pages);
            cuda_pools_free(pools);
            return 2;
        }
    } else if (pages == 0) {
        pages = 16;
    }
    if (sock_path == nullptr) {
        const char* xrd = getenv("XDG_RUNTIME_DIR");
        if (xrd == nullptr) { std::printf("XDG_RUNTIME_DIR not set\n"); return 1; }
        static char def[512];
        std::snprintf(def, sizeof(def), "%s/vela/vela.sock", xrd);
        sock_path = def;
    }
    if (pages == 0 || pages > kMaxPages) { std::printf("bad pages\n"); return 2; }

    Pager pager(pages);
    g_pager = &pager;
    EvictPolicy policy = EvictPolicy::Recency;
    if (std::strcmp(policy_s, "recency") == 0) policy = EvictPolicy::Recency;
    else if (std::strcmp(policy_s, "use") == 0) policy = EvictPolicy::UseCount;
    else { std::printf("bad policy\n"); return 2; }
    pager.configure_budget(budget, policy);
    if (use_cuda) {
        pager.configure_device(Device::Gpu0, uint64_t(std::uintptr_t(pools[0].base)), pools[0].pages);
        pager.configure_device(Device::Gpu1, uint64_t(std::uintptr_t(pools[1].base)), pools[1].pages);
        std::printf("velad cuda pools: gpu0=%u gpu1=%u pages=%u\n", pools[0].pages,
                    pools[1].pages, pages);
        std::fflush(stdout);
    }
    if (shard_path != nullptr && !open_shard(shard_path)) {
        if (use_cuda) cuda_pools_free(pools);
        return 1;
    }
    if (use_uring) {
        g_uring = new UringReader;
        char uerr[256];
        if (!g_uring->init(4, uerr, sizeof(uerr))) {
            std::fprintf(stderr, "uring: %s\n", uerr);
            delete g_uring;
            g_uring = nullptr;
            if (use_cuda) cuda_pools_free(pools);
            return 1;
        }
        std::printf("velad uring up (own syscalls, no liburing)\n");
        std::fflush(stdout);
    }

    unlink(sock_path);
    const int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    CHECK_DIE(lfd >= 0);
    struct sockaddr_un sa{};
    sa.sun_family = AF_UNIX;
    std::strncpy(sa.sun_path, sock_path, sizeof(sa.sun_path) - 1);
    CHECK_DIE(bind(lfd, (sockaddr*)&sa, sizeof(sa)) == 0);
    CHECK_DIE(listen(lfd, 16) == 0);
    chmod(sock_path, 0600);

    std::printf("velad up pages=%u socket=%s budget=%u policy=%s\n", pages, sock_path,
                pager.budget(), pager.budget() == 0 ? "off" : policy_s);
    std::fflush(stdout);

    // Один поток сокета + основной поток демона. Оба созданы до сервиса.
    pthread_t sock_thr;
    pthread_create(&sock_thr, nullptr, [](void* a) -> void* { socket_loop((int)(intptr_t)a); return nullptr; },
                   (void*)(intptr_t)lfd);

    daemon_loop();

    pthread_cancel(sock_thr);
    pthread_join(sock_thr, nullptr);
    close(lfd);
    unlink(sock_path);
    delete g_uring;
    g_uring = nullptr;
    if (use_cuda) cuda_pools_free(pools);
    return 0;
}

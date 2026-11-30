# Контракт

Код срезов 0–3 повторяет этот файл. Расхождение с ним: не реализация, а другой проект. Решения: [adr/README.md](adr/README.md).

## Типы

```cpp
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

struct Page {
    uint32_t id;
    uint32_t owner;  // 0 = нет, иначе id соединения
    Device device;
    State state;
    uint8_t pad[6];
    uint64_t host_off;
    uint64_t dev_addr;  // 0, пока нет устройства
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

}
```

`Frame` 24 байта. Паддинг компилятора не добавлять: поля идут подряд, проверка `sizeof(Frame) == 24` обязана быть в тесте. Запрос v1 с `payload_len != 0` даёт `BadOp`. Ответ тоже 24 байта, кроме `Trace`: за кадром идёт payload, [ADR-0008](adr/0008-trace-payload.md).

## Состояния

```mermaid
stateDiagram-v2
  [*] --> Free
  Free --> Inflight: "alloc, копия ещё не кончилась"
  Inflight --> Resident: "копия удалась"
  Inflight --> Free: "копия не удалась"
  Resident --> Free: "free"
```

Срез 0 без диска переводит `Free` сразу в `Resident` и оставляет `owner = 0`. `Inflight` появляется в срезе 2. `free` из `Inflight` не делать: ответ `Busy`. Неизвестный id и повторный `free` свободной страницы дают `BadId`, стек не трогать. Обрыв сокета из `Inflight` и `Resident` возвращает страницу в `Free`.

LIFO: id, который только что вернулся в стек, следующий alloc отдаёт первым. Это и есть тест детерминизма.

## Потоки

Поток демона один владеет `Page` и стеком. Поток сокета только пишет команду в кольцо на 64 слота. Кольцо полно: `Busy`, стек не трогать. На стеке нет мьютекса.

Инициализация может выделить таблицу и host-арену один раз. Путь alloc/free после старта не зовёт `new` и `malloc`.

## Сокет

Адрес: `$XDG_RUNTIME_DIR/vela/vela.sock`. Каталог `0700`, сокет `0600`. `SOCK_STREAM`. На запрос ровно 24 байта. На ответ ровно 24 байта, кроме `Trace`. `SO_PEERCRED`: чужой uid даёт `Denied` и close.

| Op | Запрос | Ответ |
| --- | --- | --- |
| Hello | `version = 1` | `Ok`, либо `BadOp` если версия не 1 |
| Stat | `device` = чья арена | `page_id` = число свободных, `Ok` |
| Alloc | `device` = Gpu0 или Gpu1 | `page_id` нового, либо `Full` |
| Free | `page_id` | `Ok`, `BadId` или `Busy` |
| Trace | `payload_len = 0` | `Ok`, `page_id` = число записей, затем payload `page_id * 16` байт |
| Touch | `page_id` | всегда `BadOp`. Операция снята с демона: чтение и запись идут через `Fill`, [ADR-0017](adr/0017-fill-address.md) |
| Fill | `page_id` своей страницы, `payload_len = 4`, дальше u32 индекс страницы шарда | `Ok`, когда копия в `pages_[id].dev_addr` завершена. `BadOp` без шарда, при `payload_len != 4`, для страницы не `Gpu0`, при коротком `pread` или сбое копии. `BadId` вне таблицы, для свободной страницы и для индекса шарда вне заголовка. `Denied` чужой owner. `Busy` пока страница `Inflight` |
| Sum | `page_id` своей страницы, `payload_len = 0` | `Ok`, `payload_len = 8`, затем сумма всех u32 этой страницы little-endian. В CUDA-сборке сумму считает ядро по `dev_addr`, в хост — по pinned-копии |
| Hint | `payload_len = 4`, дальше u32 индекс страницы шарда | `Ok` сразу, без ожидания диска. `BadId` для индекса вне заголовка. `BadOp` без шарда, при `payload_len != 4` и если кольцо io_uring недоступно. Упреждение не пишет в страницу клиента: только в свой буфер, [ADR-0018](adr/0018-hint.md) |
`Alloc` пишет в `owner` id соединения. `Free` с чужого соединения даёт `Denied`. На EOF или ошибке сокета поток демона возвращает в стек все страницы этого `owner`, в том числе `Inflight` (копию отменить). Тест среза 3: alloc, close без `Free`, следующий alloc того же устройства возвращает тот же id.

`Alloc` при пустом стеке не вытесняет. Вытеснение до среза 5 запрещено.

## Старт CUDA

По умолчанию чужая занятость не роняет старт. В лог пишется предупреждение и `nvidia-smi --query-compute-apps`. Число страниц = `(free - kGpuSlackBytes) / kPageBytes`, если `free` больше запаса, иначе пул этой карты пуст и это ошибка. Отказ из-за чужой занятости только с флагом `--strict`. На этом стенде compute-apps — рабочий стол и чужие движки: 2026-11-27 22 ГиБ на обеих картах держал Strata (список pid в [стенде](stand.md)). `kGpuSlackBytes` запас, не замер: см. [ADR-0002](adr/0002-device-placement.md).

Клиент сокета свой `cudaSetDevice` не вызывает.

Реализация: `velad --cuda` в отдельной цели `velad_cuda` (CMake `-DVELA_CUDA=ON`, `/usr/bin/nvcc` 12.4), [ADR-0010](adr/0010-cuda-start.md). Хостовый `velad` линкуется с заглушкой и без `--cuda` работает как раньше. Пулы создаются одним `cudaMalloc` на карту до старта потоков, `alloc` ставит `dev_addr = base + id * kPageBytes`, CUDA-вызовов на hot path нет. `--strict` отказывает до аллокации. Число страниц демона — `min(пулов)`: слот не может выйти за границу пула карты.

## Диск

Сырой файл, не шард. Выравнивание брать из `statx(STATX_DIOALIGN)`, если в маске есть бит `0x2000`. Если бита нет, не считать `dio_mem = 0` отсутствием ограничений: fallback `kAlign` = 4096. Замер, почему так, только в [стенде](stand.md). `EINVAL` это ошибка среза, не переход на обычный `read`. Источник: файловая система Gigabyte (`/home/bezoom/storage`), не Toshiba. Свой io_uring на syscall без liburing включён флагом `velad --shard --uring`, [ADR-0014](adr/0014-own-uring.md); по умолчанию работает `pread`.

## След

Кольцо 256 записей, затирает старые. Поля: код стадии, время `clock_gettime(CLOCK_MONOTONIC)`, `page_id`, `status`. Стадии: `Alloc`, `Free`, `Read`, `H2D`. p95/p99 считать в CLI, не на hot path. Срез 0 пишет след даже без CUDA. Чтение следа в кольцо не пишется. Продюсер `H2D` — `velad_cuda --shard`: промах выдаёт асинхронную копию страницы в GPU0 и пишет `Read`, затем `H2D`, [ADR-0012](adr/0012-pingpong-h2d.md). Статус `H2D` означает выдачу в очередь, не завершение; `pread` следующей страницы может идти, пока копия в полёте. Для клиентской страницы `Fill` статус `H2D` значит завершение копии, не постановку в очередь: `Ok` раньше события клиент не получает.

`Trace` отдаёт снимок одним ответом, от старой записи к новой. Запись на проводе 16 байт, little-endian: `ns` u64, `page_id` u32, `stage` u8, `status` u8, два нулевых байта. Пустое кольцо: `payload_len = 0`, лишних байт нет. Верх 4096. Клиент, который на `Trace` читает только 24 байта, рассинхронизируется; остальные операции этого не делают.

p95/p99: nearest-rank по разностям `ns` соседних записей, `ceil(0.95 * N) - 1` и `ceil(0.99 * N) - 1` после сортировки одного и того же ряда. Меньше двух записей: `p95_gap_us=na p99_gap_us=na`, статус команды всё равно `Ok`. p99 не может быть меньше p95.

## Рестарт

Смерть процесса не оставляет device- и pinned-память: их забирает драйвер. Цена рестарта другая: холодный кэш, повторное чтение с NVMe, клиенты подключаются заново.

## Шард

Файл экспертов, не safetensors. Заголовок 4096 байт, magic `SHRD`, version 1. Страница `i` по смещению `4096 + i * kPageBytes`. Хвост короче 4 МиБ не пишется. В заголовке один граф и sha256 исходного файла. Путь к исходнику не хранится. См. [ADR-0006](adr/0006-shard-and-lru.md). Флаг `--prefetch` снят: старт с ним даёт код 2 и строку `prefetch disabled until Hint`, сокет не поднимается. Упреждение теперь отдельная операция `Hint` на своём кольце, [ADR-0018](adr/0018-hint.md); [ADR-0013](adr/0013-lookahead-prefetch.md) отменён.

## Вытеснение

Кэш арены, не второй аллокатор. Он помнит, какой индекс шарда лежит в каком id пейджера и какой host-слот держал последнюю копию. `Alloc` при пустом стеке по-прежнему `Full`. Слотов host три, GPU-слотов два, и они больше не адрес назначения: назначение одно — `pages_[id].dev_addr`. Хвост из числа страниц демона не вычитается, число страниц равно `min(пулов)`. Повторный `Fill` той же пары (страница пейджера, индекс шарда) не делает `pread`, пока host-слот держит байты. Жертвой вытеснения бывает только страница с `owner == 0`.

## CLI

`vela [--socket PATH] hello|stat|alloc [gpu0|gpu1|host]|free PAGE_ID|trace|fill PAGE SHARD|hint SHARD|map PREFIX FILE|pack IN OUT ...`. Команды одного вызова идут через одно соединение: `owner` страниц — conn_id, и закрытие соединения возвращает незакрытые страницы. Вывод одной строкой на ответ, например `alloc Ok page=3 device=gpu0`; любой ответ кроме `Ok` даёт exit 1. `trace` при живом протоколе печатает `trace Ok records=N gaps=M p95_gap_us=… p99_gap_us=… reads=R` и не считается ошибкой, даже если записей меньше двух. `fill` выдаёт страницу, читает страницу шарда в неё и печатает `fill Ok page=N`; `hint` — `hint Ok shard=N`. `map` и `pack` сокет не открывают. `touch` из CLI убран вместе с операцией. По умолчанию путь из `$XDG_RUNTIME_DIR`.

## Чего здесь нет

Marlin, unit systemd, gRPC. Их нет в кадре v1 специально. Батч-планировщика в исходниках нет: файл удалён, [ADR-0015](adr/0015-batch-scheduler.md) отменён. Карта тензоров (`encoder.hpp`) собирается своим тестом и CLI `map`; протокол v1 её не расширяет.

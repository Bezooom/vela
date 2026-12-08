# ADR

Формат: [лёгкий ADR](template.md). Каталог `docs/adr/NNNN-slug.md`. Accepted не переоткрывать без нового замера или явной смены цели. Новое решение, которое отменяет старое, получает следующий номер и пишет, какой ADR оно сменяет.

| Номер | Статус | Решение |
| --- | --- | --- |
| [0001](0001-page-and-freelist.md) | Provisional | Страница 4 МиБ, LIFO-стек, без кучи на hot path |
| [0002](0002-device-placement.md) | Provisional | GPU0 арена, GPU1 резидент, шарды на Gigabyte, slack не оптимум |
| [0003](0003-socket-and-auth.md) | Accepted | Сокет в `$XDG_RUNTIME_DIR`, кадр запроса 24 байта, только свой uid. Ответ `Trace` снят [0008](0008-trace-payload.md) |
| [0004](0004-disk-io.md) | Accepted | Приёмка на `pread` и `O_DIRECT`, не на `io_uring` |
| [0005](0005-full-and-owner.md) | Accepted | `Full` без вытеснения. Страница принадлежит соединению и возвращается на EOF |
| [0006](0006-shard-and-lru.md) | Accepted | Шард с заголовком 4096, LRU: холодная страница в host, не на GPU1 |
| [0007](0007-two-workloads.md) | Accepted | Bonsai с MTP и Inkling с DSpark как два профиля; MTP включён, DSpark по умолчанию выключен |
| [0008](0008-trace-payload.md) | Accepted | Ответ Trace несёт снимок кольца; запрос по-прежнему 24 байта |
| [0009](0009-shard-touch.md) | Accepted | `velad --shard`: промах пишет `Read`, повтор не читает диск |
| [0010](0010-cuda-start.md) | Accepted | CUDA-старт отдельной сборкой `velad_cuda`; `--cuda` / `--strict`, пул до потоков |
| [0011](0011-shard-h2d.md) | Provisional | H2D шарда в зарезервированный слот GPU0, pinned-слоты и стадия в следе; синхронное ожидание снято [0012](0012-pingpong-h2d.md) |
| [0012](0012-pingpong-h2d.md) | Accepted | Ping-pong: `cuda_h2d_async` + event, pread следующей страницы перекрывается с копией |
| [0013](0013-lookahead-prefetch.md) | Superseded | `--prefetch` снят, старт с флагом даёт код 2 |
| [0014](0014-own-uring.md) | Accepted | Свой io_uring на syscall вместо liburing; `--uring` для шарда |
| [0015](0015-batch-scheduler.md) | Superseded | Батч-планировщик удалён: файла и теста нет |
| [0016](0016-encoder-adapter.md) | Accepted | Карта тензоров GGUF → страницы 4 МиБ, CLI `map` |
| [0017](0017-fill-address.md) | Accepted | `Fill` пишет в `pages_[id].dev_addr`; `Sum` доказывает байты, адрес на провод не идёт |
| [0018](0018-hint.md) | Accepted | `Hint`: чтение кольцом io_uring, ответ сразу, без потока демона |
| [0019](0019-gguf-kquant-dequant.md) | Accepted |
| [0020](0020-cpu-only-target.md) | Accepted | Целевое железо всегда CPU-only: путь Qwen3 в Vela host-only, GPU-срезы отложены | GGUF K-quant деквант Q4_K/Q6_K в хост-слое; в Q6_K `d` в хвосте блока; золото — реальные тензоры через пакет `gguf` |

Контракт, который код обязан повторить: [../contract.md](../contract.md).

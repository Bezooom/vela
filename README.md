# Vela

Детерминированный рантайм памяти для локальных мультиагентных MoE: страничный пейджер VRAM, свой
рантайм весов и арена рекуррентного состояния агента. Не обёртка над чужим движком: свой GGUF-ридер,
свой деквант PTQ1_0, свой forward Bonsai, сверенный с Prism по узлам и логитам.

Статус, доказательства и границы: [STATUS.md](STATUS.md). План: [ROADMAP.md](ROADMAP.md).

## Что работает

| Слой | Состояние | Доказательство |
| --- | --- | --- |
| Пейджер страниц 4 МиБ | готов | `ctest` pager, arena, socket, uring: индексный freelist, `Fill` в выданную страницу, `Sum` ядром, свой io_uring, `O_DIRECT` |
| Протокол и демон | готов | `velad` + `vela`, контракт в [docs/contract.md](docs/contract.md); `Hint` 0,2 мс против 101 мс промаха |
| Рантайм весов Bonsai | готов на хосте | `velart gguf-inspect/verify`, PTQ1_0, Hadamard FWHT 1024 |
| Forward Bonsai | готов, сверен | 64 слоя и голова; паритет с Prism по суммам узлов, логитам и top-1 |
| Арена KV/SSM агента | первый вертикал | страница 4 МиБ занята на 93%; окно свёртки + pending, журнал реплея, откат побитово равен прогону без черновика |

Набор тестов: 22/22 на хосте, 22/22 под TSan, ASan/UBSan чисто на арене и пейджере.

## Чего нет

- CUDA-сборка не собирается: на машине нет `nvcc` и заголовков CUDA (2026-12-03). Ядра и GPU-путь
  пейджера стоят до восстановления тулкита.
- Арена не подключена к forward и к бюджету демона: `velart layers` пока держит состояние в куче.
- Нет общего адресного пространства двух карт (P2P на этом стенде отсутствует, только PHB).
- Нет арены экспертов Nemotron, MTP-головы и forward Inkling.
- Хостовый forward медленный (около 40 с на токен): это проверочный путь, не продуктовый.

## Быстрый старт

```bash
cmake -S . -B build && cmake --build build -j8
ctest --test-dir build

build/velad --pages 16            # демон, сокет в $XDG_RUNTIME_DIR/vela/vela.sock
build/vela stat
build/velart gguf-inspect MODEL.gguf
build/velart logits MODEL.gguf --tokens 9419,1814
```

Паритет с движком Prism (нужен его бинарник и дамп):

```bash
tools/layer0_parity.sh MODEL "Hello world"
tools/attn_parity.sh MODEL "Hello world"          # ATTN_LAYER=7 для второго attention
tools/logits_parity.sh MODEL "Hello world"
```

## Документы

| Файл | Что внутри |
| --- | --- |
| [STATUS.md](STATUS.md) | доказательства по каждому требованию, риски, неизвестные |
| [ROADMAP.md](ROADMAP.md) | срезы, приёмка, порядок и блокеры |
| [docs/README.md](docs/README.md) | карта всей документации |
| [docs/contract.md](docs/contract.md) | протокол сокета и семантика страниц |
| [docs/runtime.md](docs/runtime.md) | веса, forward, паритет, S5–S7 |
| [docs/architecture.md](docs/architecture.md) | иерархия кэша и процессы |
| [docs/adr/](docs/adr/README.md) | решения с причинами |
| [docs/borrow.md](docs/borrow.md) | что взято из поля и что отклонено |
| [docs/stand.md](docs/stand.md) | железо и замеры стенда |
| [PITFALLS.md](PITFALLS.md) | пойманные ошибки и проверка, которая их ловит |
| [plan.md](plan.md) | история срезов 0–16 |

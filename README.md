# Vela

Цель, не текущее состояние: детерминированный пейджер VRAM для локального роя. Сейчас это пейджер страниц и сокет. Эксперты на второй карте и общее адресное пространство не сделаны.

Срезы 0–16 закрыты 2026-11-27 как проверки движка, не как приёмка продукта. Переработка R0–R8 ([docs/rework.md](docs/rework.md)) закрыта в тот же день: `Fill` пишет в страницу `alloc`, `Sum` считает её ядром, `Hint` не ждёт диск, `vela map` и `vela pack` работают без сокета. Набор сейчас: хост 12/12, CUDA 17/17, TSan 12/12.

Продукта (арена экспертов, инференс, peer двух карт) по-прежнему нет: это следующий проект, не срез.

Агенту в новой сессии: [AGENTS.md](AGENTS.md), затем [docs/rework.md](docs/rework.md), затем [plan.md](plan.md), затем [контракт](docs/contract.md).

Человеку, который будет писать код: [docs/rework.md](docs/rework.md), [контракт](docs/contract.md), [ADR](docs/adr/README.md), [словарь](docs/glossary.md).

Стенд и ошибки, которые уже поймали: [docs/stand.md](docs/stand.md), [PITFALLS.md](PITFALLS.md).

Демон `velad`, CLI `vela`. Рантайм весов `velart`: Bonsai — `gguf-inspect FILE`, `gguf-verify --tensor NAME --blocks N`; Inkling — `inspect FILE`, `verify --layer N --expert E`, `dump --row R` ([docs/runtime.md](docs/runtime.md)). Поднять демон: `build/velad --pages 16`; пользовать: `build/vela stat`, `build/vela alloc gpu0 stat`, `build/vela free 0`. Сокет разработки: `$XDG_RUNTIME_DIR/vela/vela.sock`. Все команды одного вызова `vela` идут через одно соединение — `alloc` и `free` из разных вызовов не работают вместе, страницу вернет закрытие сокета. Горячий контур – C++20 и CUDA, без Python.

Системный юнит с `/run/vela/vela.sock` лежит в [deploy/velad.service](deploy/velad.service). Файл только заготовка: установка в `/etc/systemd/system` требует root и здесь не выполнялась.

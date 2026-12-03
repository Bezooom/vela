# Vela

Рантайм Elastic VRAM. Демон `velad`, CLI `vela`. Сокет по умолчанию `$XDG_RUNTIME_DIR/vela/vela.sock`. Путь `/run/vela/vela.sock` только через systemd `RuntimeDirectory=vela`, это отдельное согласие, не срез.

## Язык и тон

- Ответы и документы на русском. Кавычки «». Не писать ALL CAPS. Типографику тире не переопределять: её задаёт общий `/home/bezoom/AGENTS.md`.
- Факт, вывод и предпочтение не смешивать. Числа из чужого чата не бюджет, пока файл не измерен.
- Рантайм весов и инференс (ридер safetensors, деквант, forward) – отдельный канон: [docs/runtime.md](docs/runtime.md). Пейджер и сокет – [docs/contract.md](docs/contract.md).
- Перед кодом читать [plan.md](plan.md), [docs/contract.md](docs/contract.md) и [docs/adr/README.md](docs/adr/README.md). Accepted ADR не переоткрывать без нового замера.

## Код

- Горячий контур: только C++20 и CUDA. Python в рантайме нет.
- На пути alloc/free и копирования страниц нет `new`, `malloc` и роста контейнеров.
- Страница 4 МиБ, выравнивание 4096. Пул и freelist фиксированного размера.
- Сборка через `/usr/bin/nvcc` 12.4, пока CUDA 13.0 не собирает тривиальный `.cu` (`rsqrt` noexcept).
- Срез диска проходит на `pread` и `O_DIRECT` без пакетов. `io_uring` включается, только если `liburing.h` уже есть. Ставить `liburing-dev` или класть исходники в `third_party` можно лишь после явного согласия.
- ASan/UBSan на хостовых тестах. TSan не гонять вместе с драйвером NVIDIA.

## Где правда

- Замеры только в [docs/stand.md](docs/stand.md). Решения только в [docs/adr/README.md](docs/adr/README.md). Интерфейс и политики только в [docs/contract.md](docs/contract.md).
- Сюда числа и роли карт не копировать. Provisional ADR не считать закрытым замером.

## Границы

- Не подменять Strata. Тяжёлый текстовый MoE остаётся снаружи, пока нет отдельного бэкенда.
- MAGI-2 и Nemotron не грузить и не скачивать без явной просьбы.
- Не ставить пакеты и не менять лимиты системы без просьбы.

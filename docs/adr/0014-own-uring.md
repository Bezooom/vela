# ADR-0014: Свой io_uring вместо liburing

**Status**: Accepted
**Date**: 2026-11-27
**Deciders**: Vela

## Context

В стенде есть `CONFIG_IO_URING=y` и `io_uring_disabled=0`, но нет `liburing.h`. Ставить пакет или тащить чужую библиотеку в `third_party` не нужно: ядро предоставляет UAPI-заголовок и системные вызовы напрямую.

## Decision

`src/vela/uring.cpp` использует `io_uring_setup`, `mmap` SQ/CQ и SQE, `io_uring_enter` с `IORING_ENTER_GETEVENTS`. Один `IORING_OP_READ` и один CQE на вызов, без очереди запросов и без аллокаций после `init`. Режим `velad --shard --uring` опционален; по умолчанию остаётся `pread` из ADR-0004.

Не выбрано: liburing, асинхронный конвейер из нескольких запросов, registered buffers, `io_uring` для CUDA-пути.

## Consequences

**Good**: набор идёт на голом ядре, без внешних зависимостей; риск из таблицы «что сдвигает даты» снят.

**Bad**: свой код работы с ring-буферами надо проверять отдельно; один запрос в полёте не даёт выигрыша в задержке против `pread`.

**Mitigations**: тест читает 4 МиБ с `O_DIRECT` и сверяет байты; второй тест поднимает демона с `--uring` и проверяет, что повторный `touch` не читает диск. При ошибке `io_uring_setup` демон отказывается стартовать, а не молча падает на `pread`.

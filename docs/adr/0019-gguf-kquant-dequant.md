# ADR-0019: GGUF K-quant деквант (Q4_K/Q6_K) в хост-слое Vela

**Status**: Accepted
**Date**: 2026-12-08
**Deciders**: koh (Vela), сторона NeuroControl (форк Qwen3)

## Context

Qwen3-4B-Instruct-2507 gguf (Q4_K 216 + Q6_K 37 + F32 145 тензоров) читается
`velart gguf-inspect`, но `velart generate` останавливался на
`prism.hadamard.block_size`: оркестрация привязана к PTQ1/Bonsai. Для
Qwen3-совместимого форка нужен деквант GGUF K-quant. Два референса: формулы
ggml-quants.c и пакет `gguf` (numpy). На реальном тензоре
`blk.0.attn_k.weight` (Q4_K) они сошлись бит-в-бит; на `blk.0.attn_v.weight`
(Q6_K) первый порт расходился: `d` брался из начала блока, смещения qh/scales
стояли 130/194 вместо 128/192, ветка субнормалы fp16 была сломана.

## Decision

Хост-скалярный деквант Q4_K и Q6_K живёт в `src/rt/gguf_dequant.hpp`;
формулы дословно из ggml-quants.c; раскладка Q6_K по ggml `block_q6_K`:
ql 0, qh 128, scales 192, d 208 (`d` в хвосте). fp16→fp32: нормы по битам,
субнормалы точным масштабированием на 2^-24. Золото теста — реальные
тензоры через пакет `gguf` (`scripts/vela_dequant_golden.py` в NeuroControl,
каталог `VELA_GGUF_GOLDEN`). Явно не выбраны: CUDA-деквант K-quant (резкий
срез позже) и своя квантованная раскладка для Qwen3.

## Consequences

**Good**: деквант Q4_K и Q6_K совпадает с пакетом бит-в-бит на реальных
тензорах; форк Qwen3 получает слой весов без новой квантованной раскладки.

**Bad**: хост-скалярная скорость не для горячего контура; K-quant на GPU
ещё впереди.

**Mitigations**: паритет закреплён `ctest -R rt_dequant_q4k` (синтетическое
золото + реальные тензоры через `VELA_GGUF_GOLDEN`); CUDA-срез открывается
отдельно из runtime.md.
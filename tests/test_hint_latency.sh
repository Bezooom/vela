#!/usr/bin/env bash
# R6: подсказка не должна ждать диск в потоке демона. Все pread демона спят
# 100 мс через LD_PRELOAD, ответ Hint и следующий Alloc обязаны быть < 5 мс.
set -euo pipefail

VELAD="$1"
TESTBIN="$2"
SRC_DIR="$3"
XRD="${XDG_RUNTIME_DIR:-/tmp}"
DIR="$XRD/vela-hint-prep-$$"
mkdir -p "$DIR"
trap 'rm -rf "$DIR"' EXIT

cc -shared -fPIC -O2 -o "$DIR/slow.so" "$SRC_DIR/tests/slow_pread.c" -ldl

VELAD_BIN="$VELAD" VELA_SLOW_PREAD="$DIR/slow.so" "$TESTBIN"

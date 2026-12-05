#!/usr/bin/env bash
# Приёмка среза 10: демон с --cuda и --shard на промахе делает pread в pinned
# слот, копирует H2D в зарезервированный слот GPU0 и пишет стадию в след.
set -euo pipefail

nvis=${CUDA_VISIBLE_DEVICES:-}
if [ -n "$nvis" ]; then
    nvis=$(awk -F, '{print NF}' <<<"$nvis")
else
    nvis=$(nvidia-smi -L 2>/dev/null | wc -l)
fi
if [ "${nvis:-0}" -lt 2 ]; then
    echo "SKIP: нужно две видимые CUDA-карты (видно ${nvis:-0})"
    exit 77
fi


VELAD="$1"
TESTBIN="$2"
XRD="${XDG_RUNTIME_DIR:-/tmp}"
DIR="$XRD/vela-h2d-test-$$"
mkdir -p "$DIR"
SOCK="$DIR/vela.sock"
SHARD="$DIR/t.shard"
LOG="$DIR/velad.log"
PID=""
cleanup() {
    if [ -n "$PID" ]; then kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; fi
    rm -rf "$DIR"
}
trap cleanup EXIT

python3 - "$SHARD" <<'PY'
import struct, sys
page = 4 * 1024 * 1024
n = 2
hdr = struct.pack('<IHHIIIIQ', 0x44524853, 1, 4096, page, n, 0, n, page * n)
hdr += b'\x00' * 32 + b'h2d-test'.ljust(64, b'\0')
hdr += b'\0' * (4096 - len(hdr))
with open(sys.argv[1], 'wb') as f:
    f.write(hdr)
    for i in range(n):
        f.write(bytes([0xA5 + i]) * page)
PY

"$VELAD" --cuda --shard "$SHARD" --socket "$SOCK" --pages 4 >"$LOG" 2>&1 &
PID=$!
for _ in $(seq 1 400); do [ -S "$SOCK" ] && break; sleep 0.05; done
[ -S "$SOCK" ] || { echo "FAIL: сокет не появился"; cat "$LOG"; exit 1; }
grep -q "velad cuda pools:" "$LOG" || { echo "FAIL: пулы не заданы"; cat "$LOG"; exit 1; }

"$TESTBIN" "$SOCK"

echo "OK: h2d start slice 10"

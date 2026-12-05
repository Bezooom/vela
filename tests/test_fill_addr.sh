#!/usr/bin/env bash
# Sum читает страницу с GPU. Если копия ушла в хвост, сумма не совпадёт.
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
DIR="$XRD/vela-fill-addr-$$"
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
hdr = struct.pack('<IHHIIIIQ', 0x44524853, 1, 4096, page, 1, 0, 1, page)
hdr += b'\x00' * 32 + b'fill-addr'.ljust(64, b'\0')
hdr += b'\0' * (4096 - len(hdr))
with open(sys.argv[1], 'wb') as f:
    f.write(hdr)
    f.write(b'\x44' * page)
PY

"$VELAD" --cuda --shard "$SHARD" --socket "$SOCK" --pages 4 >"$LOG" 2>&1 &
PID=$!
for _ in $(seq 1 400); do [ -S "$SOCK" ] && break; sleep 0.05; done
[ -S "$SOCK" ] || { echo "FAIL: сокет не появился"; cat "$LOG"; exit 1; }

"$TESTBIN" "$SOCK"
echo "OK: fill addr daemon"

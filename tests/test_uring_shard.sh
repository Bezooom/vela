#!/usr/bin/env bash
# Демон читает шард своим io_uring ( syscall, без liburing ).
set -euo pipefail
VELAD="$1"
VELA="$2"
XRD="${XDG_RUNTIME_DIR:-/tmp}"
DIR="$XRD/vela-uring-shard-$$"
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
hdr += b'\x00' * 32 + b'uring-test'.ljust(64, b'\0')
hdr += b'\0' * (4096 - len(hdr))
with open(sys.argv[1], 'wb') as f:
    f.write(hdr)
    for i in range(n):
        f.write(bytes([0x5A + i]) * page)
PY

"$VELAD" --shard "$SHARD" --uring --socket "$SOCK" --pages 4 >"$LOG" 2>&1 &
PID=$!
for _ in $(seq 1 300); do [ -S "$SOCK" ] && break; sleep 0.05; done
[ -S "$SOCK" ] || { echo "FAIL: сокет"; cat "$LOG"; exit 1; }
grep -q "uring up" "$LOG" || { echo "FAIL: кольцо не поднято"; cat "$LOG"; exit 1; }

out="$("$VELA" --socket "$SOCK" alloc gpu0 fill 3 0 trace)"
printf '%s\n' "$out" | grep -q "fill Ok page=3" || { echo "FAIL: fill: $out"; exit 1; }
printf '%s\n' "$out" | grep -q "reads=" || { echo "FAIL: trace: $out"; exit 1; }

echo "OK: uring shard slice 14"

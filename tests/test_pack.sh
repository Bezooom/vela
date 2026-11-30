#!/usr/bin/env bash
# Упаковщик шарда: 3 полные страницы + хвост короче 4 МиБ. Хвост не пишется.
# Байты первой и последней полной страницы совпадают, sha в заголовке — первых
# трёх страниц, а не всего файла.
set -euo pipefail

VELA="$1"
XRD="${XDG_RUNTIME_DIR:-/tmp}"
DIR="$XRD/vela-pack-test-$$"
mkdir -p "$DIR"
trap 'rm -rf "$DIR"' EXIT

SRC="$DIR/in.bin"
DST="$DIR/out.shard"

python3 - "$SRC" <<'PY'
import sys
page = 4 * 1024 * 1024
with open(sys.argv[1], 'wb') as f:
    for i in range(3):
        f.write(bytes([0x10 + i]) * page)
    f.write(b'\xEE' * 1234)  # хвост короче страницы
PY

"$VELA" pack "$SRC" "$DST" test-graph >"$DIR/pack.log"
grep -q '^pack Ok pages=3 ' "$DIR/pack.log" || { echo "FAIL: вывод pack"; cat "$DIR/pack.log"; exit 1; }

python3 - "$SRC" "$DST" <<'PY'
import hashlib, struct, sys
page = 4 * 1024 * 1024
src = open(sys.argv[1], 'rb').read()
shard = open(sys.argv[2], 'rb').read()

if len(shard) != 4096 + 3 * page:
    sys.exit(f"FAIL: размер шарда {len(shard)}, ожидался {4096 + 3 * page}")
if len(shard) != 4096 + 3 * page or shard[-1] == 0xEE:
    sys.exit("FAIL: хвост попал в шард")

magic, ver, hbytes, pbytes, pcount, gfirst, gpages, ssize = struct.unpack('<IHHIIIIQ', shard[:32])
if magic != 0x44524853 or ver != 1 or hbytes != 4096 or pbytes != page:
    sys.exit("FAIL: заголовок")
if pcount != 3 or gpages != 3:
    sys.exit(f"FAIL: страниц {pcount}, ожидалось 3")
if ssize != len(src):
    sys.exit("FAIL: размер исходника в заголовке")

want = hashlib.sha256(src[:3 * page]).digest()
if shard[32:64] != want:
    sys.exit("FAIL: sha в заголовке не совпал с первыми тремя страницами")

for i in (0, 2):
    off = 4096 + i * page
    if shard[off:off + page] != bytes([0x10 + i]) * page:
        sys.exit(f"FAIL: байты страницы {i}")
print("OK: pack pages=3 tail_dropped=yes sha=3pages")
PY

#!/usr/bin/env bash
# Сквозная приёмка CLI: демон v1, несколько команд на одном соединении,
# возврат страниц по EOF и отказ на чужом/несуществующем id.
set -euo pipefail

VELAD="$1"
VELA="$2"
XRD="${XDG_RUNTIME_DIR:-/tmp}"
DIR="$XRD/vela-test-$$"
SOCK="$DIR/vela.sock"
mkdir -p "$DIR"
LOG="$DIR/velad.log"
PID=""
cleanup() {
    if [ -n "$PID" ]; then kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; fi
    rm -rf "$DIR"
}
trap cleanup EXIT

"$VELAD" --pages 4 --socket "$SOCK" >"$LOG" 2>&1 &
PID=$!
for _ in $(seq 1 400); do
    [ -S "$SOCK" ] && break
    sleep 0.05
done
[ -S "$SOCK" ] || { echo ".socket не появился"; cat "$LOG"; exit 1; }

run() { "$VELA" --socket "$SOCK" "$@"; }
expect() { # ожидаемая строка, потом команды
    local want="$1"; shift
    local got
    got="$(run "$@")"
    if [ "$got" != "$want" ]; then
        echo "FAIL: [$*]"; echo "want: $want"; echo "got:  $got"; exit 1
    fi
}

expect "hello Ok" hello
expect "trace Ok records=0 gaps=0 p95_gap_us=na p99_gap_us=na reads=0 evicts=0" trace

expect "stat Ok free=4" stat
expect "$(printf 'alloc Ok page=3 device=gpu0\nalloc Ok page=2 device=gpu1\nstat Ok free=2\nfree Ok page=3\nstat Ok free=3')" \
    alloc gpu0 alloc gpu1 stat free 3 stat
# Закрытие соединения вернуло страницу 2 — новое соединение видит полный стек.
expect "stat Ok free=4" stat

set +e
bad="$(run free 999)"
bad_rc=$?
set -e
[ "$bad" = "free BadId page=999" ] && [ "$bad_rc" -eq 1 ] || {
    echo "FAIL: free BadId: [$bad] rc=$bad_rc"; exit 1;
}

base="$(run trace)"
base_n="${base#trace Ok records=}"
base_n="${base_n%% *}"
case "$base_n" in
    ''|*[!0-9]*) echo "FAIL: base trace: [$base]"; exit 1 ;;
esac
set +e
trace_out="$(run alloc gpu0 trace)"
trace_rc=$?
set -e
[ "$trace_rc" -eq 0 ] || { echo "FAIL: trace rc=$trace_rc"; printf '%s\n' "$trace_out"; exit 1; }
line1="$(printf '%s\n' "$trace_out" | head -n 1)"
line2="$(printf '%s\n' "$trace_out" | tail -n 1)"
case "$line1" in
    "alloc Ok page="*" device=gpu0") ;;
    *) echo "FAIL: alloc line: [$line1]"; exit 1 ;;
esac
want=$((base_n + 1))
case "$line2" in
    "trace Ok records=${want} gaps="*" p95_gap_us="[0-9]*" p99_gap_us="[0-9]*" evicts="[0-9]*) ;;
    *) echo "FAIL: trace line: [$line2] want records=$want"; printf '%s\n' "$trace_out"; exit 1 ;;
esac


# Срез 3: офлайн-план ёмкости считает по страницам 4 МиБ и не требует демона.
plan_out="$("$VELA" plan --vram 24G --ctx 4096)"
printf '%s\n' "$plan_out" | grep -qx "per_agent_mib=448" || {
    echo "FAIL: plan per_agent_mib"; printf '%s\n' "$plan_out"; exit 1;
}
printf '%s\n' "$plan_out" | grep -qx "max_agents=39" || {
    echo "FAIL: plan max_agents"; printf '%s\n' "$plan_out"; exit 1;
}
printf '%s\n' "$("$VELA" plan --vram 24576 --ctx 4096)" | grep -qx "max_agents=39" || {
    echo "FAIL: plan bare --vram must mean MiB"; exit 1;
}
printf '%s\n' "$("$VELA" plan --vram 24G --ctx 4096 --kv k8v4)" | grep -qx "max_agents=55" || {
    echo "FAIL: plan k8v4 max_agents"; exit 1;
}
if "$VELA" plan --vram 12G --ctx 4096 --agents 100 >/dev/null 2>&1; then
    echo "FAIL: plan accepted 100 agents on 12G"; exit 1
fi
echo "OK: plan"

echo "OK: cli slices 6-7"



#!/usr/bin/env bash
# Срез 5: soak PP=2 на суммарном бюджете ~44 ГБ.
# По 19 ГиБ арены на карту (VELA_ARENA_MIB=19456) плюс половина весов на каждой:
# арена резидентная, вытеснений нет (состояние B=8/ctx=4096 в бюджет влезает),
# проверяются 0 OOM, стабильность и p95/p99 шага за час нагрузки.
set -u

BIN=${VELA_BIN:-./build-cuda/velart_gpu}
MODEL=${VELA_MODEL:?set VELA_MODEL to the GGUF path}
OUT=${VELA_OUT:-build/soak-pp}
CTX=${VELA_CTX:-4096}
STEPS=${VELA_STEPS:-2000}
ARENA=${VELA_ARENA_MIB:-19456}
TARGET=${VELA_TARGET:-3480}
CARD0=${VELA_CARD0:-0}
CARD1=${VELA_CARD1:-1}
mkdir -p "$OUT"

P="1,2,3,4"
PROMPTS=$P
for _ in 1 2 3 4 5 6 7; do PROMPTS="$PROMPTS|$P"; done

: > "$OUT/runs.log"
: > "$OUT/card0.used"
: > "$OUT/card1.used"
(
    while :; do
        nvidia-smi --id="$CARD0" --query-gpu=memory.used --format=csv,noheader,nounits >> "$OUT/card0.used" || break
        sleep 5
    done
) &
S0=$!
(
    while :; do
        nvidia-smi --id="$CARD1" --query-gpu=memory.used --format=csv,noheader,nounits >> "$OUT/card1.used" || break
        sleep 5
    done
) &
S1=$!
trap 'kill "$S0" "$S1" 2>/dev/null' EXIT INT TERM

start=$(date +%s)
deadline=$(( start + TARGET ))
runs=0
ticks=0
max_p99=0
fail=0
while [ "$(date +%s)" -lt "$deadline" ]; do
    if ! VELA_TRACE_STEPS=1 CUDA_VISIBLE_DEVICES="$CARD0,$CARD1" "$BIN" batch "$MODEL" \
            --prompts "$PROMPTS" --max-new "$STEPS" --ctx "$CTX" --pp2 --arena \
            --arena-mib "$ARENA" > /dev/null 2> "$OUT/run.err"; then
        echo "FAIL: run $runs exited nonzero"
        tail -3 "$OUT/run.err"
        fail=1
        break
    fi
    grep '^gpu_batch batch=' "$OUT/run.err" >> "$OUT/runs.log"
    steps=$(grep -o 'gpu_batch steps=[0-9]*' "$OUT/run.err" | tail -1 | cut -d= -f2)
    p99=$(grep -o 'step_p99_ms=[0-9.]*' "$OUT/run.err" | tail -1 | cut -d= -f2)
    [ -n "${steps:-}" ] && ticks=$((ticks + steps))
    if [ -n "${p99:-}" ]; then
        max_p99=$(awk -v a="$max_p99" -v b="$p99" 'BEGIN { print (b > a) ? b : a }')
    fi
    runs=$((runs + 1))
done

kill "$S0" "$S1" 2>/dev/null
wait "$S0" "$S1" 2>/dev/null
trap - EXIT INT TERM

wall=$(( $(date +%s) - start ))
used0=$(sort -n "$OUT/card0.used" | tail -1)
used1=$(sort -n "$OUT/card1.used" | tail -1)
used0=${used0:-0}
used1=${used1:-0}

echo "== pp2 soak runs=$runs ticks=$ticks wall=${wall}s fail=$fail"
echo "peak_used_mib card$CARD0=$used0 card$CARD1=$used1 total=$((used0 + used1))"
echo "max_step_p99_ms=$max_p99"
grep -E '^gpu_batch batch=' "$OUT/runs.log" | tail -2
[ "$fail" -eq 0 ] && [ "$runs" -gt 0 ]

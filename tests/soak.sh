#!/usr/bin/env bash
# Срез 5: soak батча B=8 под принудительными вытеснениями арены.
# Фазы выбираются через VELA_PHASES (например, "budget44").
# Фазы 10 и 20 ГБ общего бюджета VRAM задают арену через --arena-mib
# (10 ГБ: 6 ГБ весов + 4 ГиБ арены -> streaming с вытеснением каждый слой;
# 20 ГБ: 6 + 14 ГиБ -> сразу resident, проверяется 0 OOM). Бюджет 44 ГБ - сумма
# двух карт; на одной карте арена упирается в free VRAM, поэтому третья фаза
# идёт на максимуме доступной арены и тоже resident. p50/p95/p99 шага пишет
# `VELA_TRACE_STEPS=1` в строке gpu_batch steps=.
set -u

BIN=${VELA_BIN:-./build-cuda/velart_gpu}
CARD=${VELA_CARD:-1}
MODEL=${VELA_MODEL:?set VELA_MODEL to the GGUF path}
OUT=${VELA_OUT:-build/soak}
CTX=${VELA_CTX:-12288}
mkdir -p "$OUT"

P="1,2,3,4"
PROMPTS=$P
for _ in 1 2 3 4 5 6 7; do PROMPTS="$PROMPTS|$P"; done

TOTAL=$(nvidia-smi --id="$CARD" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')
fail=0

phase() {
    local name=$1 arena=$2 target=$3 steps=$4
    local log="$OUT/$name.log" used="$OUT/$name.used"
    echo "== $name arena=${arena}MiB ctx=$CTX target=${target}s steps_per_run=$steps"
    : > "$log"
    : > "$used"
    (
        while :; do
            nvidia-smi --id="$CARD" --query-gpu=memory.used --format=csv,noheader,nounits >> "$used" || break
            sleep 5
        done
    ) &
    local sampler=$!
    trap 'kill "$sampler" 2>/dev/null' EXIT INT TERM
    local tstart deadline rc runs
    tstart=$(date +%s)
    deadline=$(( tstart + target ))
    rc=0
    runs=0
    while [ "$(date +%s)" -lt "$deadline" ]; do
        VELA_TRACE_STEPS=1 CUDA_VISIBLE_DEVICES="$CARD" "$BIN" batch "$MODEL" \
            --prompts "$PROMPTS" --max-new "$steps" --ctx "$CTX" \
            --arena --arena-mib "$arena" > /dev/null 2>> "$log"
        rc=$?
        runs=$((runs + 1))
        [ "$rc" -ne 0 ] && break
        # EOS может закончить все последовательности раньше шагов: добор по времени.
    done
    kill "$sampler" 2>/dev/null
    wait "$sampler" 2>/dev/null
    trap - EXIT INT TERM
    local dt used_max free_min
    dt=$(( $(date +%s) - tstart ))
    used_max=$(sort -n "$used" | tail -1)
    used_max=${used_max:-0}
    free_min=$(( TOTAL - used_max ))
    if [ "$rc" -ne 0 ] || ! grep -q '^gpu_batch steps=' "$log"; then
        echo "FAIL $name rc=$rc wall=${dt}s runs=$runs used_max=${used_max}MiB"
        fail=1
        return
    fi
    echo "$name wall=${dt}s runs=$runs used_max=${used_max}MiB free_min=${free_min}MiB"
    grep -E '^(gpu_batch batch=|gpu_batch steps=)' "$log" | tail -6
}

for ph in ${VELA_PHASES:-budget10 budget20 budget44}; do
    case "$ph" in
        budget10) phase budget10 4096 2100 900 ;;
        budget20) phase budget20 14336 330 4000 ;;
        budget44) phase budget44 17408 330 4000 ;;
        *) echo "unknown phase $ph"; fail=1 ;;
    esac
done

echo "== soak rc=$fail card=$CARD total=${TOTAL}MiB"
exit "$fail"

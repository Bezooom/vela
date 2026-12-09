#!/usr/bin/env bash
# Срез 6: prefix cache с чекпойнтами состояния.
# Проверяет попадание на общем префиксе, учёт памяти кэша и то, что токены
# после восстановления совпадают с холодным prefill. Префикс заметно короче
# ctx: KV лежит head-major (h*cap+pos), и плоская копия теряла бы старшие
# головы, поэтому случай pos=128 при ctx=512 различает раскладки. Оба режима
# KV (f16 и K8/V4) проверяются отдельно.
set -u
BIN=${1:?usage: test_prefix_cache.sh velart_gpu model.gguf}
MODEL=${2:?usage: test_prefix_cache.sh velart_gpu model.gguf}

PREFIX=$(seq 200 327 | paste -sd,)
SA=$(seq 400 407 | paste -sd,)
SB=$(seq 500 507 | paste -sd,)
PROMPTS="$PREFIX,$SA|$PREFIX,$SB"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

run_case() {
    local kv=$1
    local tag="cached.$kv"
    if ! "$BIN" batch "$MODEL" --prompts "$PROMPTS" --max-new 6 --ctx 512 \
            --prefix-cache --ckpt-stride 128 --kv "$kv" > "$TMP/$tag.out" \
            2> "$TMP/$tag.err"; then
        echo "FAIL: cached run ($kv) failed"
        tail -3 "$TMP/$tag.err"
        exit 1
    fi
    grep -q 'cache_hit=128' "$TMP/$tag.err" || {
        echo "FAIL: no prefix hit at 128 tokens ($kv)"
        grep -E 'prefill_ms|prefix_cache' "$TMP/$tag.err"
        exit 1
    }
    grep -q 'prefix_cache ckpts=1 bytes_mib=' "$TMP/$tag.err" || {
        echo "FAIL: cache stats missing ($kv)"
        exit 1
    }
    if ! "$BIN" batch "$MODEL" --prompts "$PROMPTS" --max-new 6 --ctx 512 \
            --kv "$kv" > "$TMP/cold.$kv.out" 2> /dev/null; then
        echo "FAIL: cold run ($kv) failed"
        exit 1
    fi
    awk '{print $1, $3}' "$TMP/$tag.out" | sort > "$TMP/$tag.tok"
    awk '{print $1, $3}' "$TMP/cold.$kv.out" | sort > "$TMP/cold.$kv.tok"
    if ! diff -q "$TMP/$tag.tok" "$TMP/cold.$kv.tok" > /dev/null; then
        echo "FAIL: cached tokens differ from cold prefill ($kv)"
        diff "$TMP/$tag.tok" "$TMP/cold.$kv.tok" | head -10
        exit 1
    fi
}

run_case f16
run_case k8v4
echo "OK: prefix cache hit at 128 tokens, token-major KV restored, tokens match cold prefill (f16, k8v4)"

# Шаг 2: ветвление на VMM-страницах - префиксы 1024 и 2048 в одном прогоне.
# Короткий холодный агент даёт чекпойнт 1024; средний (2048) восстанавливает его
# и снимает чекпойнт 2048 уже со своего состояния; длинный берёт 2048.
PREFIX_A=$(seq 1000 2023 | paste -sd,)
PREFIX_B=$(seq 1000 3047 | paste -sd,)
SA=$(seq 7000 7007 | paste -sd,)
SB=$(seq 7100 7107 | paste -sd,)
SC=$(seq 7200 7207 | paste -sd,)
SD=$(seq 7300 7307 | paste -sd,)
LP="$PREFIX_A,$SA|$PREFIX_A,$SB|$PREFIX_B,$SC|$PREFIX_B,$SD"
if ! VELA_CACHE_RAM_MIB=32 "$BIN" batch "$MODEL" --prompts "$LP" --max-new 4 --ctx 3072 \
        --prefix-cache --ckpt-stride 1024 > "$TMP/branch.out" 2> "$TMP/branch.err"; then
    echo "FAIL: branching run failed"
    tail -3 "$TMP/branch.err"
    exit 1
fi
grep -q 'shared_kv=1' "$TMP/branch.err" || { echo "FAIL: shared KV disabled"; exit 1; }
grep -q 'cache_hit=1024' "$TMP/branch.err" || { echo "FAIL: no hit at 1024"; exit 1; }
grep -q 'cache_hit=2048' "$TMP/branch.err" || { echo "FAIL: no hit at 2048"; exit 1; }
grep -q 'ckpts=2' "$TMP/branch.err" || { echo "FAIL: expected two checkpoints"; exit 1; }
grep -Eq 'spills=[1-9]' "$TMP/branch.err" || { echo "FAIL: no L3 spill"; exit 1; }
grep -Eq 'loads=[1-9]' "$TMP/branch.err" || { echo "FAIL: no L3 load"; exit 1; }
grep -q 'io_uring=1' "$TMP/branch.err" || { echo "FAIL: io_uring L3 not active"; exit 1; }
grep -Eq 'io_submit=[4-9]' "$TMP/branch.err" || { echo "FAIL: queued I/O missing"; exit 1; }
grep -Eq 'io_done=[4-9]' "$TMP/branch.err" || { echo "FAIL: queued I/O not completed"; exit 1; }
grep -q 'io_err=0' "$TMP/branch.err" || { echo "FAIL: queued I/O errors"; exit 1; }
if ! "$BIN" batch "$MODEL" --prompts "$LP" --max-new 4 --ctx 3072 \
        > "$TMP/branch_cold.out" 2> /dev/null; then
    echo "FAIL: branching cold run failed"
    exit 1
fi
awk '{print $1, $3}' "$TMP/branch.out" | sort > "$TMP/branch.tok"
awk '{print $1, $3}' "$TMP/branch_cold.out" | sort > "$TMP/branch_cold.tok"
if ! diff -q "$TMP/branch.tok" "$TMP/branch_cold.tok" > /dev/null; then
    echo "FAIL: branching/shared tokens differ from cold prefill"
    diff "$TMP/branch.tok" "$TMP/branch_cold.tok" | head
    exit 1
fi
echo "OK: shared prefixes 1024 and 2048 (branch checkpoint from a consumer), L3, tokens match cold prefill"

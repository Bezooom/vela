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

# Шаг 2: общий страйд-префикс на VMM-страницах + вытеснение снапшота в L3 NVMe.
PREFIX_L=$(seq 1000 2023 | paste -sd,)
LA=$(seq 7000 7007 | paste -sd,)
LB=$(seq 8000 8007 | paste -sd,)
LP="$PREFIX_L,$LA|$PREFIX_L,$LB"
if ! VELA_CACHE_RAM_MIB=32 "$BIN" batch "$MODEL" --prompts "$LP" --max-new 4 --ctx 2048 \
        --prefix-cache --ckpt-stride 1024 > "$TMP/shared.out" 2> "$TMP/shared.err"; then
    echo "FAIL: shared run failed"
    tail -3 "$TMP/shared.err"
    exit 1
fi
grep -q 'shared_kv=1' "$TMP/shared.err" || {
    echo "FAIL: shared KV was not enabled"
    exit 1
}
grep -q 'cache_hit=1024' "$TMP/shared.err" || {
    echo "FAIL: no shared-prefix hit at 1024 tokens"
    exit 1
}
grep -q 'spills=1' "$TMP/shared.err" || {
    echo "FAIL: snapshot did not spill to L3"
    exit 1
}
grep -q 'loads=1' "$TMP/shared.err" || {
    echo "FAIL: snapshot was not loaded back from L3"
    exit 1
}
if ! "$BIN" batch "$MODEL" --prompts "$LP" --max-new 4 --ctx 2048 \
        > "$TMP/shared_cold.out" 2> /dev/null; then
    echo "FAIL: shared cold run failed"
    exit 1
fi
awk '{print $1, $3}' "$TMP/shared.out" | sort > "$TMP/shared.tok"
awk '{print $1, $3}' "$TMP/shared_cold.out" | sort > "$TMP/shared_cold.tok"
if ! diff -q "$TMP/shared.tok" "$TMP/shared_cold.tok" > /dev/null; then
    echo "FAIL: shared/L3 tokens differ from cold prefill"
    diff "$TMP/shared.tok" "$TMP/shared_cold.tok" | head
    exit 1
fi
echo "OK: shared KV pages + L3 spill/reload, tokens match cold prefill"

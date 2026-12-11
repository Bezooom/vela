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
    if ! VELA_XPROC=0 VELA_CACHE_DIR="$TMP/cache-$kv" "$BIN" batch "$MODEL" \
            --prompts "$PROMPTS" --max-new 6 --ctx 512 \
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
    if ! VELA_XPROC=0 VELA_CACHE_DIR="$TMP/cold-$kv" "$BIN" batch "$MODEL" \
            --prompts "$PROMPTS" --max-new 6 --ctx 512 \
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
if ! VELA_XPROC=0 VELA_CACHE_RAM_MIB=32 VELA_CACHE_DIR="$TMP/branch-cache" "$BIN" batch "$MODEL" \
        --prompts "$LP" --max-new 4 --ctx 3072 --prefix-cache --ckpt-stride 1024 \
        > "$TMP/branch.out" 2> "$TMP/branch.err"; then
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
if ! VELA_XPROC=0 VELA_CACHE_DIR="$TMP/branch-cold" "$BIN" batch "$MODEL" \
        --prompts "$LP" --max-new 4 --ctx 3072 \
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

# K8/V4 с общими страницами: stride упаковки дополнен до 256 байт, гранула 1024.
KV_PREFIX=$(seq 1000 2023 | paste -sd,)
KVA=$(seq 7700 7707 | paste -sd,)
KVB=$(seq 7800 7807 | paste -sd,)
KP="$KV_PREFIX,$KVA|$KV_PREFIX,$KVB"
if ! VELA_XPROC=0 VELA_CACHE_DIR="$TMP/kvq-cache" "$BIN" batch "$MODEL" --prompts "$KP" \
        --max-new 4 --ctx 2048 --prefix-cache --ckpt-stride 1024 --kv k8v4 \
        > "$TMP/kvq.out" 2> "$TMP/kvq.err"; then
    echo "FAIL: kvq shared run failed"
    tail -3 "$TMP/kvq.err"
    exit 1
fi
grep -q 'shared_kv=1' "$TMP/kvq.err" || { echo "FAIL: kvq sharing disabled"; exit 1; }
grep -q 'cache_hit=1024' "$TMP/kvq.err" || { echo "FAIL: no kvq hit at 1024"; exit 1; }
if ! VELA_XPROC=0 VELA_CACHE_DIR="$TMP/kvq-cold" "$BIN" batch "$MODEL" --prompts "$KP" \
        --max-new 4 --ctx 2048 --kv k8v4 > "$TMP/kvq_cold.out" 2> /dev/null; then
    echo "FAIL: kvq cold run failed"
    exit 1
fi
awk '{print $1, $3}' "$TMP/kvq.out" | sort > "$TMP/kvq.tok"
awk '{print $1, $3}' "$TMP/kvq_cold.out" | sort > "$TMP/kvq_cold.tok"
diff -q "$TMP/kvq.tok" "$TMP/kvq_cold.tok" > /dev/null || {
    echo "FAIL: kvq shared tokens differ"; diff "$TMP/kvq.tok" "$TMP/kvq_cold.tok" | head; exit 1; }
echo "OK: K8/V4 shared prefix pages, tokens match cold prefill"

# Квота диска: две публикации 32/64 при квоте 200 МиБ вытесняют старейшую.
LRU_P=$(seq 100 163 | paste -sd,)
LRU_A=$(seq 200 207 | paste -sd,)
LRU_B=$(seq 300 307 | paste -sd,)
LRU="$LRU_P,$LRU_A|$LRU_P,$LRU_B"
LRUD="$TMP/lru"
if ! VELA_XPROC_MIB=200 VELA_CACHE_DIR="$LRUD" "$BIN" batch "$MODEL" --prompts "$LRU" \
        --max-new 4 --ctx 80 --prefix-cache --ckpt-stride 32 > "$TMP/lru_w.out" 2> "$TMP/lru_w.err"; then
    echo "FAIL: LRU writer failed"
    exit 1
fi
grep -q 'xproc evict' "$TMP/lru_w.err" || { echo "FAIL: quota did not evict"; exit 1; }
N=$(find "$LRUD/xproc" -maxdepth 2 -name meta | wc -l)
[ "$N" -eq 1 ] || { echo "FAIL: expected one entry after eviction, got $N"; exit 1; }
if ! VELA_XPROC_MIB=200 VELA_CACHE_DIR="$LRUD" "$BIN" batch "$MODEL" --prompts "$LRU" \
        --max-new 4 --ctx 80 --prefix-cache --ckpt-stride 32 > "$TMP/lru_r.out" 2> "$TMP/lru_r.err"; then
    echo "FAIL: LRU reader failed"
    exit 1
fi
grep -q 'cache_hit=64' "$TMP/lru_r.err" || { echo "FAIL: reader did not hit surviving entry"; exit 1; }
awk '{print $1, $3}' "$TMP/lru_r.out" | sort > "$TMP/lru_r.tok"
awk '{print $1, $3}' "$TMP/lru_w.out" | sort > "$TMP/lru_w.tok"
diff -q "$TMP/lru_r.tok" "$TMP/lru_w.tok" > /dev/null || {
    echo "FAIL: LRU reader tokens differ"; exit 1; }
echo "OK: disk quota evicted the oldest entry, survivor reused, tokens match"

# Межпроцессный кэш: первый процесс публикует снапшот на диск, второй
# (новый процесс, пустая RAM-история) поднимает его оттуда.
XP_PREFIX=$(seq 1000 2023 | paste -sd,)
XP_A=$(seq 9000 9007 | paste -sd,)
XP_B=$(seq 9100 9107 | paste -sd,)
XP="$XP_PREFIX,$XP_A|$XP_PREFIX,$XP_B"
XPD="$TMP/xproc"
if ! VELA_CACHE_DIR="$XPD" "$BIN" batch "$MODEL" --prompts "$XP" --max-new 4 --ctx 2048 \
        --prefix-cache --ckpt-stride 1024 > "$TMP/xw.out" 2> "$TMP/xw.err"; then
    echo "FAIL: xproc writer failed"
    tail -3 "$TMP/xw.err"
    exit 1
fi
grep -Eq 'xproc_pub=[1-9]' "$TMP/xw.err" || { echo "FAIL: xproc published nothing"; exit 1; }
if ! VELA_CACHE_DIR="$XPD" "$BIN" batch "$MODEL" --prompts "$XP" --max-new 4 --ctx 2048 \
        --prefix-cache --ckpt-stride 1024 > "$TMP/xr.out" 2> "$TMP/xr.err"; then
    echo "FAIL: xproc reader failed"
    tail -3 "$TMP/xr.err"
    exit 1
fi
grep -Eq 'xproc_hits=[1-9]' "$TMP/xr.err" || { echo "FAIL: reader used no disk entry"; exit 1; }
grep -q 'cache_hit=1024' "$TMP/xr.err" || { echo "FAIL: reader did not restore the shared prefix"; exit 1; }
if ! VELA_XPROC=0 VELA_CACHE_DIR="$TMP/xproc-cold" "$BIN" batch "$MODEL" --prompts "$XP" \
        --max-new 4 --ctx 2048 > "$TMP/xc.out" 2> /dev/null; then
    echo "FAIL: xproc cold run failed"
    exit 1
fi
awk '{print $1, $3}' "$TMP/xr.out" | sort > "$TMP/xr.tok"
awk '{print $1, $3}' "$TMP/xc.out" | sort > "$TMP/xc.tok"
if ! diff -q "$TMP/xr.tok" "$TMP/xc.tok" > /dev/null; then
    echo "FAIL: cross-process tokens differ from cold prefill"
    diff "$TMP/xr.tok" "$TMP/xc.tok" | head
    exit 1
fi
# Регрессия: промпт ровно по границе чекпойнта. Холодный прогон длинного
# промпта публикует чекпойнт на 128; затем короткий промпт ровно в 128 токенов
# не должен восстановиться целиком (иначе host_logits остались бы от прошлой
# последовательности). Токены обязаны совпасть с холодным прогоном.
BS="$(seq 400 463 | paste -sd,)"
BS2="$(seq 500 563 | paste -sd,)"
BC="$TMP/boundary"
if ! VELA_CACHE_DIR="$BC" "$BIN" batch "$MODEL" \
        --prompts "$PREFIX,$BS|$PREFIX,$BS2" --max-new 4 --ctx 512 --prefix-cache --ckpt-stride 128 \
        > /dev/null 2> "$TMP/bd-warm.err"; then
    echo "FAIL: boundary warm run failed"
    exit 1
fi
if ! VELA_CACHE_DIR="$BC" "$BIN" batch "$MODEL" --prompts "$PREFIX|$PREFIX" \
        --max-new 4 --ctx 512 --prefix-cache --ckpt-stride 128 \
        > "$TMP/bd.out" 2> "$TMP/bd.err"; then
    echo "FAIL: boundary probe run failed"
    tail -3 "$TMP/bd.err"
    exit 1
fi
if ! VELA_XPROC=0 VELA_CACHE_DIR="$TMP/bd-cold" "$BIN" batch "$MODEL" --prompts "$PREFIX|$PREFIX" \
        --max-new 4 --ctx 512 > "$TMP/bd-cold.out" 2> /dev/null; then
    echo "FAIL: boundary cold run failed"
    exit 1
fi
awk '{print $1, $3}' "$TMP/bd.out" | sort > "$TMP/bd.tok"
awk '{print $1, $3}' "$TMP/bd-cold.out" | sort > "$TMP/bd-cold.tok"
if ! diff -q "$TMP/bd.tok" "$TMP/bd-cold.tok" > /dev/null; then
    echo "FAIL: prompt at checkpoint boundary differs from cold prefill (stale logits)"
    diff "$TMP/bd.tok" "$TMP/bd-cold.tok" | head
    exit 1
fi
grep -Eq 'xproc_pub=[1-9]' "$TMP/bd-warm.err" || { echo "FAIL: boundary warm published nothing to xproc"; exit 1; }
grep -q 'cache_hit=0' "$TMP/bd.err" || { echo "FAIL: boundary probe must not take full hit"; exit 1; }
echo "OK: boundary-length prompt matches cold prefill (xproc path)"
echo "OK: cross-process cache published and reused by a new process, tokens match cold prefill"

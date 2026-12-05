#!/usr/bin/env bash
# M1: состояние SSM-слоёв в страницах арены даёт тот же след, что и куча.
# Слои 0..3: три SSM-страницы и одна KV-страница по 4 МиБ; stdout обязан совпасть.
set -euo pipefail
VELART=${1:?usage: test_layer_arena.sh VELART MODEL}
MODEL=${2:?usage: test_layer_arena.sh VELART MODEL}
if [ ! -f "$MODEL" ]; then
    echo "FAIL: model not found: $MODEL"
    exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

"$VELART" layers "$MODEL" --tokens 1 --last 3 >"$tmp/heap.out" 2>"$tmp/heap.err"
"$VELART" layers "$MODEL" --tokens 1 --last 3 --arena >"$tmp/arena.out" 2>"$tmp/arena.err"

if ! diff -u "$tmp/heap.out" "$tmp/arena.out" >"$tmp/diff.txt"; then
    echo "FAIL: heap and arena traces differ"
    head -20 "$tmp/diff.txt"
    exit 1
fi

# Три SSM-слоя (0, 1, 2) -> три страницы, attention-слой 3 -> одна KV-страница.
if ! grep -q "arena pages=3 bytes=12582912 evicts=0" "$tmp/arena.err"; then
    echo "FAIL: arena summary"
    cat "$tmp/arena.err"
    exit 1
fi
if ! grep -q "kv pages=1 max_per_layer=1 bytes=4194304" "$tmp/arena.err"; then
    echo "FAIL: kv summary"
    cat "$tmp/arena.err"
    exit 1
fi

echo "OK: layer arena"

#!/usr/bin/env bash
# M4a: генерация на host-forward. temp=0 даёт тот же токен, что argmax в logits;
# сэмплер с фиксированным seed детерминирован.
set -euo pipefail
VELART=${1:?usage: test_generate.sh VELART MODEL}
MODEL=${2:?usage: test_generate.sh VELART MODEL}
if [ ! -f "$MODEL" ]; then
    echo "FAIL: model not found: $MODEL"
    exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

"$VELART" logits "$MODEL" --tokens 1 --last 1 >"$tmp/logits.txt" 2>/dev/null
top=$(sed -n 's/^top5 t0 \([0-9][0-9]*\).*/\1/p' "$tmp/logits.txt" | head -1)
if [ -z "$top" ]; then
    echo "FAIL: no top5 in logits"
    cat "$tmp/logits.txt"
    exit 1
fi

"$VELART" generate "$MODEL" --tokens 1 --last 1 --max-new 1 --temp 0 >"$tmp/gen.txt" 2>/dev/null
tok=$(sed -n 's/^token \([0-9][0-9]*\).*/\1/p' "$tmp/gen.txt" | head -1)
if [ -z "$tok" ]; then
    echo "FAIL: no token from generate"
    cat "$tmp/gen.txt"
    exit 1
fi
if [ "$top" != "$tok" ]; then
    echo "FAIL: logits argmax $top vs generate $tok"
    exit 1
fi

for i in 1 2; do
    "$VELART" generate "$MODEL" --tokens 1 --last 1 --max-new 1 \
        --temp 0.8 --top-k 10 --top-p 0.9 --seed 7 >"$tmp/g$i.txt" 2>/dev/null
done
if ! cmp -s "$tmp/g1.txt" "$tmp/g2.txt"; then
    echo "FAIL: same seed gives different tokens"
    diff -u "$tmp/g1.txt" "$tmp/g2.txt" || true
    exit 1
fi

echo "OK: generate"

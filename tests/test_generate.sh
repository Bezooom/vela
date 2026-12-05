#!/usr/bin/env bash
# M4b: сессия держит состояние SSM/KV между шагами. temp=0 на двух шагах даёт те же
# токены, что argmax логитов по префиксу; страницы сессии и бюджет видны в stderr.
set -euo pipefail
VELART=${1:?usage: test_generate.sh VELART MODEL}
MODEL=${2:?usage: test_generate.sh VELART MODEL}
if [ ! -f "$MODEL" ]; then
    echo "FAIL: model not found: $MODEL"
    exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

top() { # файл, t
    sed -n "s/^top5 t$2 \([0-9][0-9]*\).*/\1/p" "$1" | head -1
}

"$VELART" logits "$MODEL" --tokens 1 --last 3 >"$tmp/l1.txt" 2>/dev/null
a1=$(top "$tmp/l1.txt" 0)
[ -n "$a1" ] || { echo "FAIL: no top5 at t0"; cat "$tmp/l1.txt"; exit 1; }

"$VELART" generate "$MODEL" --tokens 1 --last 3 --max-new 2 --temp 0 \
    >"$tmp/g.txt" 2>"$tmp/g.err"
t1=$(sed -n '1s/^token \([0-9][0-9]*\).*/\1/p' "$tmp/g.txt")
t2=$(sed -n '2s/^token \([0-9][0-9]*\).*/\1/p' "$tmp/g.txt")
[ -n "$t1" ] && [ -n "$t2" ] || { echo "FAIL: need two tokens"; cat "$tmp/g.txt"; exit 1; }
if [ "$a1" != "$t1" ]; then
    echo "FAIL: step1 logits $a1 vs generate $t1"
    exit 1
fi

"$VELART" logits "$MODEL" --tokens "1,$t1" --last 3 >"$tmp/l2.txt" 2>/dev/null
a2=$(top "$tmp/l2.txt" 1)
if [ -n "$a2" ] && [ "$a2" != "$t2" ]; then
    echo "FAIL: step2 logits $a2 vs generate $t2"
    exit 1
fi
grep -q "session pages=" "$tmp/g.err" || { echo "FAIL: no session summary"; cat "$tmp/g.err"; exit 1; }
grep -q "kv_cap=503" "$tmp/g.err" || { echo "FAIL: no kv pages"; cat "$tmp/g.err"; exit 1; }

# Детерминизм сэмплера на коротком стеке.
for i in 1 2; do
    "$VELART" generate "$MODEL" --tokens 1 --last 1 --max-new 1 \
        --temp 0.8 --top-k 10 --top-p 0.9 --seed 7 >"$tmp/s$i.txt" 2>/dev/null
done
if ! cmp -s "$tmp/s1.txt" "$tmp/s2.txt"; then
    echo "FAIL: same seed gives different tokens"
    diff -u "$tmp/s1.txt" "$tmp/s2.txt" || true
    exit 1
fi

echo "OK: generate session"

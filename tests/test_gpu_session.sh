#!/usr/bin/env bash
# M4c: резидентная GPU-сессия. Top-1 первого токена (prefill) и второго (decode-шаг)
# совпадают с host `velart logits` на том же стеке; сводка содержит TTFT и tok/s;
# высокий vocab-индекс проходит границу embedding.
set -euo pipefail

GPU=${1:?velart_gpu}
VELART=${2:?velart}
MODEL=${3:?model}

ERR=$(mktemp)
trap 'rm -f "$ERR"' EXIT

REF=$("$VELART" logits "$MODEL" --tokens 1,2,3,4 --last 15 2>/dev/null \
      | grep '^top5 t3 ' || true)
if [ -z "$REF" ]; then
  echo "FAIL: host top5 t3 not found"
  exit 1
fi
HOST_ID=$(printf '%s\n' "$REF" | awk '{print $3}')

OUT=$("$GPU" generate "$MODEL" --tokens 1,2,3,4 --last 15 --max-new 3 2>"$ERR")
GPU_ID=$(printf '%s\n' "$OUT" | head -n1 | awk '{print $2}')
GPU_ID2=$(printf '%s\n' "$OUT" | sed -n '2p' | awk '{print $2}')

cat "$ERR"
printf '%s\n' "$OUT"
echo "host top-1 t3: $HOST_ID, gpu first: $GPU_ID"

if [ "$HOST_ID" != "$GPU_ID" ]; then
  echo "FAIL: top-1 mismatch on prefill"
  exit 1
fi

# Второй токен: decode-шаг (pos++, слот KV, подача T1), а не повтор prefill.
REF2=$("$VELART" logits "$MODEL" --tokens "1,2,3,4,$GPU_ID" --last 15 2>/dev/null \
       | grep '^top5 t4 ' || true)
if [ -z "$REF2" ]; then
  echo "FAIL: host top5 t4 not found"
  exit 1
fi
HOST_ID2=$(printf '%s\n' "$REF2" | awk '{print $3}')
echo "host top-1 t4: $HOST_ID2, gpu second: $GPU_ID2"
if [ "$HOST_ID2" != "$GPU_ID2" ]; then
  echo "FAIL: top-1 mismatch on decode step"
  exit 1
fi

# Граница embedding: id выше третьей четверти словаря не должен падать.
HIGH=$("$GPU" generate "$MODEL" --tokens 100000 --max-new 1 --last 15 2>/dev/null || true)
if ! printf '%s\n' "$HIGH" | grep -q '^token '; then
  echo "FAIL: high vocab id 100000 did not produce a token"
  exit 1
fi

if ! grep -q 'ttft_ms=' "$ERR"; then
  echo "FAIL: ttft_ms not reported"
  exit 1
fi
if ! grep -q 'decode_tok_s=' "$ERR"; then
  echo "FAIL: decode_tok_s not reported"
  exit 1
fi
TOK_S=$(sed -n 's/.*decode_tok_s=\([0-9.]*\).*/\1/p' "$ERR")
if ! awk -v v="$TOK_S" 'BEGIN { exit !(v > 0) }'; then
  echo "FAIL: decode_tok_s is not positive ($TOK_S)"
  exit 1
fi
echo "OK: rt session gpu"

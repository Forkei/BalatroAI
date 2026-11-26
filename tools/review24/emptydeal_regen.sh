#!/usr/bin/env bash
# Regenerate engine/tests/fixtures/review24_emptydeal.tsv (a blind selected with an empty deck, the development log
# 29.26 package 4): gen_emptydeal.lua once per scenario, each in its own LuaJIT process (a game over leaks into the
# next scenario of one process). Needs luajit on PATH and BALATRO_SRC pointing at vendor/balatro_src/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="$ROOT/engine/tests/fixtures/review24_emptydeal.tsv"
: "${BALATRO_SRC:=$ROOT/vendor/balatro_src/}"
export BALATRO_SRC
: > "$OUT"
cd "$ROOT/tools/headless_oracle"
for s in deal deal_bones deal_big; do
  luajit ../review24/gen_emptydeal.lua "$s" | grep '^ED' | tr -d '\r' >> "$OUT"
done
wc -l "$OUT"

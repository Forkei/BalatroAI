#!/usr/bin/env bash
# Regenerate engine/tests/fixtures/gameover_ticks.tsv (the development log 29.28): the scenarios of gen_gameover.lua through the
# REAL game (headless oracle), one LuaJIT process per scenario. Needs luajit on PATH and BALATRO_SRC pointing at vendor/balatro_src/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
export BALATRO_SRC="${BALATRO_SRC:-$ROOT/vendor/balatro_src/}"
OUT="$ROOT/engine/tests/fixtures/gameover_ticks.tsv"
cd "$ROOT/tools/headless_oracle"
: > "$OUT"
for s in go_plain go_perish go_perish_last go_rental go_rental_perish_two go_bones_saved go_bones_lost; do
  luajit ../lockstep/gen_gameover.lua "$s" | grep '^GO' >> "$OUT"
done
wc -l "$OUT"

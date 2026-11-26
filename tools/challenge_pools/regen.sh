#!/usr/bin/env bash
# Regenerate engine/tests/fixtures/challenge_pool_vectors.tsv: the item pools under the restrictions of every
# challenge (tools/challenge_pools/gen_vectors.lua), 20 challenges x 2 seeds, ONE LuaJIT process per scenario.
#   tools/challenge_pools/regen.sh [jobs]
# Needs luajit on PATH and BALATRO_SRC pointing at vendor/balatro_src/ when vendor/ is not beside the repo root.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
JOBS="${1:-3}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
export TMP HERE
cd "$ROOT/tools/headless_oracle"
CHS="c_omelette_1 c_city_1 c_rich_1 c_knife_1 c_xray_1 c_mad_world_1 c_luxury_1 c_non_perishable_1 c_medusa_1 c_double_nothing_1 c_typecast_1 c_inflation_1 c_bram_poker_1 c_fragile_1 c_monolith_1 c_blast_off_1 c_five_card_1 c_golden_needle_1 c_cruelty_1 c_jokerless_1"
: > "$TMP/jobs"
for c in $CHS; do for s in POOLSEED1 POOLSEED2; do echo "$c $s" >> "$TMP/jobs"; done; done
cat "$TMP/jobs" | xargs -P "$JOBS" -L 1 sh -c \
  'nice -n 10 luajit "$HERE/gen_vectors.lua" "$0" "$1" 23 > "$TMP/$0.$1.out" 2>"$TMP/$0.$1.err" || { echo "failed: $0 $1" >&2; tail -5 "$TMP/$0.$1.err" >&2; exit 1; }'
OUT="$ROOT/engine/tests/fixtures/challenge_pool_vectors.tsv"
: > "$OUT"
while read -r c s; do cat "$TMP/$c.$s.out" >> "$OUT"; done < "$TMP/jobs"
grep -c '^RUN' "$OUT"

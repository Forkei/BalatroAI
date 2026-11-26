#!/usr/bin/env bash
# Regenerate engine/tests/fixtures/review_scenarios_full.tsv (the reviewer's extra scenarios,
# FULL observations; see the end of engine/tests/joker_branch_parity.rs).
#   tools/joker_branches/review_regen.sh
# Needs luajit on PATH and BALATRO_SRC pointing at vendor/balatro_src/. Nothing in
# gen_vectors.lua is edited: a patched copy is written to a temp dir and run from
# tools/headless_oracle.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
awk -v add="$HERE/review_custom.lua" '
  { if ($0 == "local CUSTOM = {") { print; while ((getline line < add) > 0) print line } else print }
' "$HERE/gen_vectors.lua" | sed -e 's/"JBY%03d"/"QZY%03d"/'   -e 's/^  local ok, err = D.new_run(seed)$/  local rdeck, rstake = id:match("^x%.rvdk_(b_%w+)_(%d)$"); local ok, err; if rdeck then clear_shop_areas(); G.shop_jokers, G.shop_vouchers, G.shop_booster = nil, nil, nil; ok, err = D.new_run(seed, { deck = rdeck, stake = tonumber(rstake) }) else ok, err = D.new_run(seed) end/' > "$TMP/gen_review.lua"
IDS="$(grep -o '^  rv[a-z0-9_]* =' "$HERE/review_custom.lua" | sed 's/ =//; s/^  /x./' | paste -sd,)"
cd "$ROOT/tools/headless_oracle"
nice -n 10 luajit "$TMP/gen_review.lua" --only "$IDS" --full > "$ROOT/engine/tests/fixtures/review_scenarios_full.tsv"
grep -c '^SC' "$ROOT/engine/tests/fixtures/review_scenarios_full.tsv"

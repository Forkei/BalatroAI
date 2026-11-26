#!/usr/bin/env bash
# Regenerate engine/tests/fixtures/handsize_scenarios_full.tsv (hand size at zero or below, the development log
# 29.24): the scenarios of handsize_custom.lua through the REAL game, FULL observations after every action, plus a
# last field `rhs=` (G.hand.config.real_card_limit, the signed hand size behind card_limit = max(0, real)).
#   tools/joker_branches/handsize_regen.sh [only,scenario,ids]     (ids like x.hs_a_zero)
# Needs luajit on PATH and BALATRO_SRC pointing at vendor/balatro_src/. Nothing in gen_vectors.lua is edited: a
# patched copy is written to a temp dir and run from tools/headless_oracle (same technique as review_regen.sh).
# With ids the output goes to stdout only (a quick check); without, the fixture is rewritten.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
awk -v add="$HERE/handsize_custom.lua" '
  { if ($0 == "local CUSTOM = {") { print; while ((getline line < add) > 0) print line } else print }
' "$HERE/gen_vectors.lua" | sed -e 's/"JBY%03d"/"HSZ%03d"/' \
  -e 's/^    "cons=" \.\. list(G\.consumeables, cons_obs),$/    "cons=" .. list(G.consumeables, cons_obs),\n    "rhs=" .. num(G.hand.config.real_card_limit or G.hand.config.card_limit),/' \
  -e 's/^  local ok, err = D.new_run(seed)$/  local rdeck, rstake = id:match("^x%.hsdk_(b_%w+)_(%d)$"); local ok, err; if rdeck then clear_shop_areas(); G.shop_jokers, G.shop_vouchers, G.shop_booster = nil, nil, nil; ok, err = D.new_run(seed, { deck = rdeck, stake = tonumber(rstake) }) else ok, err = D.new_run(seed) end/' > "$TMP/gen_handsize.lua"
grep -q 'rhs=' "$TMP/gen_handsize.lua" || { echo "observation patch did not apply" >&2; exit 1; }
IDS="${1:-$(grep -o '^  hs[a-z]*_[a-z0-9_]* =' "$HERE/handsize_custom.lua" | sed 's/ =//; s/^  /x./' | paste -sd,)}"
cd "$ROOT/tools/headless_oracle"
if [ $# -ge 1 ]; then
  nice -n 10 luajit "$TMP/gen_handsize.lua" --only "$IDS" --full
else
  nice -n 10 luajit "$TMP/gen_handsize.lua" --only "$IDS" --full > "$ROOT/engine/tests/fixtures/handsize_scenarios_full.tsv"
  grep -c '^SC' "$ROOT/engine/tests/fixtures/handsize_scenarios_full.tsv"
fi

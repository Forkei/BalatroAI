#!/usr/bin/env bash
# Regenerate engine/tests/fixtures/challenge_scenarios_full.tsv (the 20 challenges, the development log 29.26):
# the scenarios of challenge_custom.lua (start, runs, pinned Dagger), challenge_rules_custom.lua (package 2: the
# money and shop rules, one scenario per rule and trap, more full runs) and challenge_hand_custom.lua (package 3: the
# hand and scoring rules: the dollar cap, X-ray, Double or Nothing, Luxury Tax) through the REAL game (D.new_run(seed, {challenge = G.CHALLENGES[...]})),
# FULL observations after every action plus the challenge fields of CH_EXTRA (hand size, joker_rate, inflation,
# pinned flags, deck order / multiset digests, blind choices, shop rows with stickers).
#   tools/joker_branches/challenge_regen.sh [jobs] [id-substring-filter]
# Needs luajit on PATH and BALATRO_SRC pointing at vendor/balatro_src/ (when vendor/ is not beside the repo
# root). Nothing in gen_vectors.lua is edited: a patched copy is written to a temp dir and run from
# tools/headless_oracle, ONE LuaJIT process per scenario (the harness leaks state between runs in a
# process: events queued by one run fire in the next). With a filter the output goes to stdout only (a
# quick check); without, the fixture is rewritten.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
JOBS="${1:-3}"
FILTER="${2:-}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
awk -v add="$HERE/challenge_custom.lua" -v add2="$HERE/challenge_rules_custom.lua" -v add3="$HERE/challenge_hand_custom.lua" '
  { if ($0 == "local CUSTOM = {") { while ((getline line < add) > 0) print line; while ((getline line < add2) > 0) print line; while ((getline line < add3) > 0) print line; print } else print }
' "$HERE/gen_vectors.lua" | sed \
  -e 's/seed = string.format("JBY%03d", ni)/seed = CUSTOM[nm][3] or string.format("CHL%03d", ni)/' \
  -e 's/^    "cons=" \.\. list(G\.consumeables, cons_obs),$/    "cons=" .. list(G.consumeables, cons_obs),\n    CH_EXTRA(),/' \
  -e 's/^  local ok, err = D.new_run(seed)$/  local ok, err = CH_NEW_RUN(id, seed)/' \
  -e 's/^  for k in pairs(CUSTOM) do names\[#names + 1\] = k end$/  for nm, e in pairs(CH_SCENARIOS) do CUSTOM[nm] = e end\n  for k in pairs(CUSTOM) do names[#names + 1] = k end/' > "$TMP/gen_challenge.lua"
grep -q 'CH_EXTRA()' "$TMP/gen_challenge.lua" || { echo "observation patch did not apply" >&2; exit 1; }
grep -q 'CH_NEW_RUN(id, seed)' "$TMP/gen_challenge.lua" || { echo "new_run patch did not apply" >&2; exit 1; }
grep -q 'CH_SCENARIOS) do CUSTOM' "$TMP/gen_challenge.lua" || { echo "scenario merge patch did not apply" >&2; exit 1; }
cd "$ROOT/tools/headless_oracle"
IDS="$(CH_LIST=1 luajit "$TMP/gen_challenge.lua" --only __none__ | grep -F "x.ch_")"
if [ -n "$FILTER" ]; then IDS="$(printf '%s\n' "$IDS" | grep -F -- "$FILTER" || true)"; fi
export TMP
printf '%s\n' "$IDS" | xargs -P "$JOBS" -I{} sh -c \
  'nice -n 10 luajit "$TMP/gen_challenge.lua" --only "$1" --full 2>"$TMP/$1.err" | grep -v "^COV" > "$TMP/$1.out" || { echo "scenario $1 failed:" >&2; tail -5 "$TMP/$1.err" >&2; exit 1; }' _ {}
if [ -n "$FILTER" ]; then
  for id in $IDS; do cat "$TMP/$id.out"; done
else
  OUT="$ROOT/engine/tests/fixtures/challenge_scenarios_full.tsv"
  : > "$OUT"
  for id in $IDS; do cat "$TMP/$id.out" >> "$OUT"; done
  grep -c '^SC' "$OUT"
fi

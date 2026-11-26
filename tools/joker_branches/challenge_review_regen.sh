#!/usr/bin/env bash
# Regenerate engine/tests/fixtures/challenge_review_scenarios.tsv (the development log 29.26, "Review"): the scenarios of
# challenge_review_custom.lua (a random scripted policy over all 20 challenges, every boss, every joker x two rules, every Tarot and
# Spectral on a perma-debuffed card, the trap scenarios) through the REAL game, one LuaJIT process per scenario. The committed
# fixture stores the 8-hex FNV hash of the full observation (+ the CH_EXTRA fields) after every action; with FULL=path the full
# observations are written to `path` instead (replay them with CHALLENGE_REVIEW_FIXTURE=path to see which field differs).
#   tools/joker_branches/challenge_review_regen.sh [jobs] [id-substring-filter]
# Needs luajit on PATH and BALATRO_SRC pointing at vendor/balatro_src/. With a filter (and no FULL) the output goes to stdout only.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
JOBS="${1:-3}"
FILTER="${2:-}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
sed '/^if os.getenv("CH_LIST") then/,$d' "$HERE/challenge_hand_custom.lua" > "$TMP/hand_notail.lua"
awk -v add="$HERE/challenge_custom.lua" -v add2="$HERE/challenge_rules_custom.lua" -v add3="$TMP/hand_notail.lua" -v add4="$HERE/challenge_review_custom.lua" '
  { if ($0 == "local CUSTOM = {") { while ((getline line < add) > 0) print line; while ((getline line < add2) > 0) print line; while ((getline line < add3) > 0) print line; while ((getline line < add4) > 0) print line; print } else print }
' "$HERE/gen_vectors.lua" | sed \
  -e 's/seed = string.format("JBY%03d", ni)/seed = CUSTOM[nm][3] or string.format("CHL%03d", ni)/' \
  -e 's/^    "cons=" \.\. list(G\.consumeables, cons_obs),$/    "cons=" .. list(G.consumeables, cons_obs),\n    CH_EXTRA(),/' \
  -e 's/^  local ok, err = D.new_run(seed)$/  local ok, err = CH_NEW_RUN(id, seed)/' \
  -e 's/^  for k in pairs(CUSTOM) do names\[#names + 1\] = k end$/  for nm, e in pairs(CH_SCENARIOS) do CUSTOM[nm] = e end\n  for k in pairs(CUSTOM) do names[#names + 1] = k end/' > "$TMP/gen_review.lua"
grep -q 'CH_EXTRA()' "$TMP/gen_review.lua" || { echo "observation patch did not apply" >&2; exit 1; }
grep -q 'CH_NEW_RUN(id, seed)' "$TMP/gen_review.lua" || { echo "new_run patch did not apply" >&2; exit 1; }
grep -q 'CH_SCENARIOS) do CUSTOM' "$TMP/gen_review.lua" || { echo "scenario merge patch did not apply" >&2; exit 1; }
cd "$ROOT/tools/headless_oracle"
# the review scenarios only: kinds rv<k> (random runs), rtboss*, rtj_, rtcure_, rt_ (traps)
IDS="$(CH_LIST=1 luajit "$TMP/gen_review.lua" --only __none__ | grep -E "^x\.ch_[a-z_]+_(rv[abc]|rt)" || true)"
if [ -n "$FILTER" ]; then IDS="$(printf '%s\n' "$IDS" | grep -F -- "$FILTER" || true)"; fi
FULLFLAG=""
if [ -n "${FULL:-}" ]; then FULLFLAG="--full"; fi
export TMP FULLFLAG
printf '%s\n' "$IDS" | xargs -P "$JOBS" -I{} sh -c \
  'nice -n 10 luajit "$TMP/gen_review.lua" --only "$1" $FULLFLAG 2>"$TMP/$1.err" | grep -v "^COV" > "$TMP/$1.out" || { echo "scenario $1 failed:" >&2; tail -5 "$TMP/$1.err" >&2; exit 1; }' _ {}
if [ -n "$FILTER" ] && [ -z "${FULL:-}" ]; then
  for id in $IDS; do cat "$TMP/$id.out"; done
else
  OUT="$ROOT/engine/tests/fixtures/challenge_review_scenarios.tsv"
  if [ -n "${FULL:-}" ]; then OUT="$FULL"; fi
  : > "$OUT"
  for id in $IDS; do cat "$TMP/$id.out" >> "$OUT"; done
  grep -c '^SC' "$OUT"
fi

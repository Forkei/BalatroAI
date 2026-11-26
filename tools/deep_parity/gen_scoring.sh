#!/bin/sh
# Regenerates engine/tests/fixtures/deep_scoring_vectors.tsv (see gen_scoring.lua).
# ~1.6 s per scenario per process; JOBS (default 2) groups run in parallel.
# Usage: BALATRO_SRC=<.../vendor/balatro_src/> [JOBS=2] sh gen_scoring.sh [nojit]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../headless_oracle"
J="$1"
JOBS="${JOBS:-2}"
TMP="${TMPDIR:-/tmp}/deep_scoring.$$"
mkdir -p "$TMP"
OUT="$HERE/../../engine/tests/fixtures/deep_scoring_vectors.tsv"
GROUPS_LIST="levels levels_plasma xmult xmult_plasma copy copy_plasma cards cards_plasma obs obs_plasma money money_plasma edge edge_plasma held held_plasma"
running=0
for g in $GROUPS_LIST; do
  luajit ../deep_parity/gen_scoring.lua $J $g > "$TMP/$g.tsv" &
  running=$((running + 1))
  if [ "$running" -ge "$JOBS" ]; then wait; running=0; fi
done
wait
: > "$OUT"
for g in $GROUPS_LIST; do cat "$TMP/$g.tsv" >> "$OUT"; done
rm -rf "$TMP"
wc -l "$OUT"

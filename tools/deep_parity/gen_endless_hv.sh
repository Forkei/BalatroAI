#!/bin/sh
# Regenerates the hand-type endless fixtures (see gen_endless_hv.lua): RUNS (default 36)
# runs spread over every stake (1..8) and all 15 decks (stake = (i-1)%8+1, deck index
# (4(i-1))%15, hand-type rotation offset i), each to the ante-39 dead end, ~1.5-3 min
# per run, JOBS (default 3) in parallel.
# Usage: BALATRO_SRC=<.../vendor/balatro_src/> [JOBS=3] [RUNS=36] sh gen_endless_hv.sh <out.tsv> [nojit]
#   the full output is replayed with  ENDLESS_HV_FILE=<out.tsv> cargo test --release --test deep_endless_hv_parity
#   engine/tests/fixtures/deep_endless_hv_vectors.tsv is the committed subset (runs listed in
#   the development log section 10.6).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../headless_oracle"
OUT="$1"
J="$2"
JOBS="${JOBS:-3}"
RUNS="${RUNS:-36}"
TMP="${TMPDIR:-/tmp}/deep_endless_hv.$$"
mkdir -p "$TMP"
DECKS="b_red b_blue b_yellow b_green b_black b_magic b_nebula b_ghost b_abandoned b_checkered b_zodiac b_painted b_anaglyph b_plasma b_erratic"
i=1
running=0
while [ "$i" -le "$RUNS" ]; do
  stake=$(( ((i - 1) % 8) + 1 ))
  di=$(( ((i - 1) * 4) % 15 + 1 ))
  deck=$(echo $DECKS | cut -d' ' -f$di)
  luajit ../deep_parity/gen_endless_hv.lua $J "HV$(printf %02d $i)" "$stake" "$deck" "$i" 140 > "$TMP/$(printf %02d $i).tsv" &
  running=$((running + 1))
  if [ "$running" -ge "$JOBS" ]; then wait; running=0; fi
  i=$((i + 1))
done
wait
: > "$OUT"
cat "$TMP"/*.tsv >> "$OUT"
rm -rf "$TMP"
wc -l "$OUT"

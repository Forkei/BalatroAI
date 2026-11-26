#!/bin/sh
# Regenerates engine/tests/fixtures/deep_endless_vectors.tsv (see gen_endless.lua):
# one endless run per deck (all 15 Backs), the stake cycling 1..8 so every
# requirement table (scaling 1/2/3), Plasma's ante_scaling 2 and every sticker
# ladder is covered; ~45 s per run, JOBS (default 3) in parallel.
# Usage: BALATRO_SRC=<.../vendor/balatro_src/> [JOBS=3] sh gen_endless.sh [nojit]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../headless_oracle"
J="$1"
JOBS="${JOBS:-3}"
TMP="${TMPDIR:-/tmp}/deep_endless.$$"
mkdir -p "$TMP"
OUT="$HERE/../../engine/tests/fixtures/deep_endless_vectors.tsv"
DECKS="b_red b_blue b_yellow b_green b_black b_magic b_nebula b_ghost b_abandoned b_checkered b_zodiac b_painted b_anaglyph b_plasma b_erratic"
i=0
running=0
for d in $DECKS; do
  stake=$(( (i % 8) + 1 ))
  i=$((i + 1))
  luajit ../deep_parity/gen_endless.lua $J "ENDLESS$i" "$stake" "$d" 140 > "$TMP/$(printf %02d $i).tsv" &
  running=$((running + 1))
  if [ "$running" -ge "$JOBS" ]; then wait; running=0; fi
done
wait
: > "$OUT"
cat "$TMP"/*.tsv >> "$OUT"
rm -rf "$TMP"
wc -l "$OUT"

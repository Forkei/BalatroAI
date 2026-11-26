#!/bin/sh
# Regenerate engine/tests/fixtures/rev5_vectors.tsv (seven scenario groups of gen_vectors.lua) and
# rev5_play_vectors.tsv (the groups psychic and aura),
# at most 3 LuaJIT processes at a time, concatenated in a fixed order.
# Usage: BALATRO_SRC=<.../vendor/balatro_src/> sh tools/rev5_parity/regen.sh      (cwd anywhere)
# Needs luajit on PATH. About 4 minutes on one core per group; the tag groups are the slow ones.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../../engine/tests/fixtures/rev5_vectors.tsv"
TMP="${TMPDIR:-/tmp}/rev5_regen.$$"
mkdir -p "$TMP"
cd "$HERE/../headless_oracle"
# runn <seeds per scenario> <group>
runn() { R5_N="$1" luajit ../rev5_parity/gen_vectors.lua "$2" > "$TMP/$2.tsv" 2> "$TMP/$2.err"; }
run() { runn 6 "$1"; }
# R5_N seeds per group (vouch_given uses 10 so every tier-2 voucher is offered at least once)
(run vouch_full; run vouch_fresh; run reroll) &
(runn 10 vouch_given; run postboss) &
(run tags_full) &
wait
run tags_fresh
# The plays fixture (rows R5P): The Psychic and Aura on face-down cards.
(run psychic; run aura) &
wait
cat "$TMP/vouch_full.tsv" "$TMP/vouch_given.tsv" "$TMP/vouch_fresh.tsv" "$TMP/tags_full.tsv" \
    "$TMP/tags_fresh.tsv" "$TMP/reroll.tsv" "$TMP/postboss.tsv" > "$OUT"
cat "$TMP/psychic.tsv" "$TMP/aura.tsv" > "$HERE/../../engine/tests/fixtures/rev5_play_vectors.tsv"
rm -rf "$TMP"
wc -l "$OUT" "$HERE/../../engine/tests/fixtures/rev5_play_vectors.tsv"

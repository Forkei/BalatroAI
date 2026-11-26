#!/bin/sh
# Regenerates engine/tests/fixtures/deep_blind_vectors.tsv (see gen_blind.lua).
# Usage: BALATRO_SRC=<.../vendor/balatro_src/> sh gen_blind.sh [nojit]   (cwd anywhere)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../headless_oracle"
J="$1"
OUT="$HERE/../../engine/tests/fixtures/deep_blind_vectors.tsv"
{
  luajit ../deep_parity/gen_blind.lua $J ba
  for stake in 1 3 6; do
    for deck in b_red b_plasma; do
      luajit ../deep_parity/gen_blind.lua $J bb $stake $deck
    done
  done
  luajit ../deep_parity/gen_blind.lua $J misc
} > "$OUT"
wc -l "$OUT"

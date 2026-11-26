#!/usr/bin/env bash
# Debug one scenario family against the engine:
#   tools/joker_branches/jbdiff.sh <joker key|extra key> [program,...]
# Regenerates the oracle observation (full text) for the key and prints the
# first differing fields of the first failing row of every scenario.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${JB_TMP:-$ROOT/scratchpad}"
mkdir -p "$OUT"
cd "$ROOT/tools/headless_oracle"
args=(--only "$1" --full)
[ -n "${2:-}" ] && args+=(--programs "$2")
luajit ../joker_branches/gen_vectors.lua "${args[@]}" > "$OUT/jbdiff.tsv" 2> "$OUT/jbdiff.err" || { cat "$OUT/jbdiff.err"; exit 1; }
cd "$ROOT/engine"
JB_FULL="$OUT/jbdiff.tsv" JB_MAX="${JB_MAX:-20}" cargo test --release -j 4 --test joker_branch_parity 2>&1 \
  | grep -E "^[a-z_0-9.]+ #|^      (oracle|engine)" | cut -c1-"${JB_COLS:-700}" || true

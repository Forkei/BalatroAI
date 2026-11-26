#!/usr/bin/env bash
# Regenerate the joker-branch fidelity fixtures with ONE command:
#   tools/joker_branches/regen.sh [shards]        (default 4 shards)
# Writes engine/tests/fixtures/joker_branch_vectors.tsv (hashed observations),
# engine/tests/fixtures/joker_branch_coverage.tsv (which (joker, context)
# branches of Card:calculate_joker the battery reached / fired) and
# engine/tests/fixtures/joker_branch_branches.tsv (the static branch list).
# Needs luajit on PATH; BALATRO_SRC must point at vendor/balatro_src/ when the
# checkout has no vendor/ beside it. The shards run at below-normal priority.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FIX="$ROOT/engine/tests/fixtures"
N="${1:-4}"
TMP="$(mktemp -d)"
cd "$ROOT/tools/headless_oracle"
luajit ../joker_branches/parse_branches.lua > "$FIX/joker_branch_branches.tsv"
pids=()
for ((i = 0; i < N; i++)); do
  ( nice -n 10 luajit ../joker_branches/gen_vectors.lua --shard "$i/$N" "${@:2}" > "$TMP/shard$i.tsv" 2> "$TMP/shard$i.err" ) &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
cat "$TMP"/shard*.err >&2
if [ "$fail" != 0 ]; then echo "a shard failed" >&2; exit 1; fi
shards=()
for ((i = 0; i < N; i++)); do shards+=("$TMP/shard$i.tsv"); done
# JB_UPDATE=1: the shards were a partial run (extra args select jokers /
# programs / families); replace just those scenarios in the existing fixture.
luajit ../joker_branches/merge.lua ${JB_UPDATE:+--update} "$FIX/joker_branch_vectors.tsv" "$FIX/joker_branch_coverage.tsv" "${shards[@]}"
rm -rf "$TMP"

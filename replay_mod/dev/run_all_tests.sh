#!/usr/bin/env bash
# All offline tests of the mod. Usage: replay_mod/dev/run_all_tests.sh REPLAYS_DIR [WORKDIR]
#   REPLAYS_DIR holds replay folders of this project's AI runs (e.g. .../showcase/replays with BLK00002 and VL18P82N)
# One thread, no game window. Needs luajit and python on the PATH.
set -u
REPLAYS="${1:?usage: run_all_tests.sh REPLAYS_DIR [WORKDIR]}"
WORK="${2:-${TMPDIR:-/tmp}/replay_mod_tests}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
export BALATRO_SRC="$REPO/vendor/balatro_src/"
fail=0
run() {
  echo "=== $*"
  "$@" || { echo "!!! FAILED: $*"; fail=1; }
}
rm -rf "$WORK"; mkdir -p "$WORK"
python "$HERE/check_no_game_files.py" || fail=1
(cd "$HERE" && run luajit t_fpnum.lua)
(cd "$HERE" && run luajit t_readsave.lua)
(cd "$HERE" && run luajit t_json.lua "$REPLAYS/BLK00002/replay.json")
(cd "$HERE" && run luajit t_moments.lua "$REPLAYS/BLK00002/replay.json" "$REPLAYS/VL18P82N/replay.json")
for n in BLK00002 VL18P82N; do
  python "$HERE/prep_headless_replay.py" "$REPLAYS/$n" "$WORK/ai" --snaps >/dev/null
done
cd "$REPO/tools/headless_oracle" || exit 1
for n in BLK00002 VL18P82N; do
  run luajit ../../replay_mod/dev/t_play.lua "$WORK/ai" "$n"
done
run luajit ../../replay_mod/dev/t_heal.lua "$WORK/ai" BLK00002
run luajit ../../replay_mod/dev/t_snap_config.lua "$WORK/ai" BLK00002
# optional: TWIN_REPLAY=<replay folder with same-rank-and-suit cards that differ by seal> also runs t_twin
TW="${TWIN_REPLAY:-}"
if [ -n "$TW" ] && [ -d "$TW" ]; then
  python "$HERE/prep_headless_replay.py" "$TW" "$WORK/tw" --snaps >/dev/null
  run luajit ../../replay_mod/dev/t_twin.lua "$WORK/tw" "$(basename "$TW")" 400
fi
mkdir -p "$WORK/rec"
run luajit ../../replay_mod/dev/t_record.lua "$WORK/rec" 9 250
python "$HERE/prep_headless_replay.py" "$REPLAYS/BLK00002" "$WORK/main" --snaps >/dev/null
run luajit ../../replay_mod/dev/t_main.lua "$WORK/main"
[ $fail -eq 0 ] && echo "ALL TESTS PASSED" || echo "SOME TESTS FAILED"
exit $fail

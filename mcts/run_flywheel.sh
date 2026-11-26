#!/usr/bin/env bash
# Compounding expert-iteration flywheel (AWAC config B: kappa=0.2 beta=0.7
# min-ante=3). Round k discovers with the CURRENT net, builds an AWAC
# advantage-weighted corpus, updates the net (anchored to the round's starting
# net), evals on the FIXED held-out Gold set. Round k+1 discovers with the net
# improved in round k. All outcome-driven; no tactic prescription.
#
# Round 1 is pre-seeded from tune_B.pt (already discovered with run9 + trained
# config B); this script continues rounds START..ROUNDS.
set -u
cd /workspace/balatro
source "$HOME/.cargo/env"

ROUNDS="${ROUNDS:-3}"; START="${START:-2}"
DSTART="${DSTART:-200}"; DEND="${DEND:-400}"
HSTART="${HSTART:-100}"; HEND="${HEND:-160}"
TCAP="${TCAP:-90}"; TRIES="${TRIES:-16}"; WORKERS="${WORKERS:-26}"
EPOCHS="${EPOCHS:-10}"; SAMPLES="${SAMPLES:-5}"
KAPPA="${KAPPA:-0.2}"; BETA="${BETA:-0.7}"; MINANTE="${MINANTE:-3}"
BASE=training/priors/run9_gold_latest.pt
OUT=scratchpad/fly
mkdir -p "$OUT"

PREV="$OUT/net_$((START-1)).pt"
for k in $(seq "$START" "$ROUNDS"); do
  echo "======== ROUND $k : discover with $PREV ========"
  python mcts/gx_corpus.py --start "$DSTART" --end "$DEND" --ckpt "$PREV" \
    --tries "$TRIES" --time-cap "$TCAP" --workers "$WORKERS" \
    --out "$OUT/corpus_$k.npz" > "$OUT/corpus_$k.log" 2>&1
  echo "  corpus: $(grep 'seeds=' $OUT/corpus_$k.log | tail -1)"

  python mcts/bc_train.py --corpus "$OUT/corpus_$k.npz" --init "$PREV" \
    --out "$OUT/net_$k.pt" --epochs "$EPOCHS" --kappa "$KAPPA" --beta "$BETA" \
    --min-ante "$MINANTE" > "$OUT/train_$k.log" 2>&1
  echo "  train: $(grep 'corpus P=' $OUT/train_$k.log | tail -1)"

  python mcts/bc_eval.py --base "$BASE" --bc "$OUT/net_$k.pt" \
    --start "$HSTART" --end "$HEND" --stake 8 --samples "$SAMPLES" \
    --label "ROUND$k" > "$OUT/eval_$k.log" 2>&1
  echo "  eval:"; grep -E 'run9_gold|net_' "$OUT/eval_$k.log"
  PREV="$OUT/net_$k.pt"
done
echo "FLYWHEEL DONE"

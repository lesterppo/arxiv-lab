#!/bin/bash
# PRM retry 2026-12-04: retry cyc236es (explicit, --max-accounts 1) up to
# 3x with 5-min gaps on PROVISION_FAILED; then ONE recorded fallback to
# cyc236ha (explicit, --max-accounts 1; NOT --rotate, NOT tomorrow's pick
# kyu009009). Rotation file must stay "2026-12-04 kyu008008".
export PYTHONPATH="$HOME/.local/lib/python3.12/site-packages"
DRIVER="$HOME/workspace/arxiv-lab-build/sessions/2026-12-03-2612.04036-pessimistic-prm/colab_pessimistic_prm_retry.py"
REG="$HOME/workspace/goals/arxiv-daily-read-and-test/hidden_files/colab-registry-pessprm-1204-retry.json"
OUT="$HOME/workspace/goals/arxiv-daily-read-and-test/hidden_files/train-1204-pessprm-retry-out"
run_train() {
  python3 "$HOME/workspace/hermes-colab-cli/colab.py" train \
    --driver "$DRIVER" -s pessprm-1204-retry --gpu T4 --account "$1" --max-accounts 1 \
    --registry-file "$REG" \
    --results /content/pess_prm_metrics.csv /content/pess_prm_results.json /content/pess_prm_progress.json \
    --out-dir "$OUT" --done-marker "TRAIN_DONE" --poll 120 --monitor-timeout 14400 --json
}
outcome_of() { python3 -c "import json;print(json.load(open('$OUT/train-run.json'))['outcome'])"; }
for i in 1 2 3; do
  echo "=== cyc236es attempt $i $(date -u +%H:%M:%S) UTC ==="
  run_train cyc236es
  cp "$OUT/train-run.json" "$OUT/train-run-retry-cyc236es-attempt$i.json"
  oc=$(outcome_of); echo "outcome=$oc"
  [ "$oc" != "PROVISION_FAILED" ] && echo "RUN FINISHED (outcome $oc)" && exit 0
  [ "$i" = "3" ] && break
  sleep 300
done
echo "=== recorded fallback: cyc236ha $(date -u +%H:%M:%S) UTC ==="
run_train cyc236ha
cp "$OUT/train-run.json" "$OUT/train-run-retry-cyc236ha-fallback.json"
echo "fallback outcome=$(outcome_of)"

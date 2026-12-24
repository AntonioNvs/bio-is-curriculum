#!/usr/bin/env bash
#
# run_pod_experiment.sh — one pod, one experiment of the advisor's 24/12 package,
# start to finish, and the pod stops itself when there is nothing left to run.
#
#   bash scripts/run_pod_experiment.sh rare       # Y19  WOS11967 induced scarcity
#   bash scripts/run_pod_experiment.sh budget     # Y20a + calibration + Y20
#   bash scripts/run_pod_experiment.sh stability  # Y21  seeds 1042/2042, externals
#
# WHAT IT DOES, in order
#   1. scripts/pod_bootstrap.sh, with the datasets that experiment needs
#      (reuters90 for the bootstrap's own dry-run gate, plus the atcBench
#      corpora via scripts/prepare_atcbench.py).
#   2. the campaign(s), through scripts/run_campaign.py, which is resumable: a
#      pod that dies mid-campaign resumes from its ledger on /workspace.
#   3. the collection / calibration step that belongs to that experiment.
#   4. scripts/stop_pod.sh — chained with `;`, never `&&`, so a failed or
#      poisoned campaign stops the pod too. A pod that is not running anything
#      must not stay up: the GPU bills by the second.
#
# Everything it prints goes to /workspace/logs/<experiment>.log, and each
# campaign's own output to /workspace/logs/<experiment>-<campaign>.log.
#
# ON A FRESH POD, two steps — this script lives in the repo, so the repo has to
# be there before it can run. REPO_REF must name the revision you want; the
# bootstrap defaults to main, and a clone at main would not contain the 24/12
# campaigns until the branch is merged:
#
#   export REPO_REF=feat/extension-24dez-experiments
#   mkdir -p /workspace/logs && git clone --branch "$REPO_REF" \
#       https://github.com/AntonioNvs/bio-is-curriculum.git /workspace/bio-is-curriculum
#
# LAUNCH IT DETACHED, so an ssh drop does not kill the run. REPO_REF has to be
# exported (or given as a prefix here) so the bootstrap's checkout sees it:
#   cd /workspace/bio-is-curriculum
#   nohup bash scripts/run_pod_experiment.sh rare > /workspace/logs/rare.nohup.log 2>&1 &
#
# ~/.bashrc is not read by `nohup bash -c`, so this script sources
# /workspace/env.sh itself before every uv call (BIO_IS_IN_DOCKER=1 and
# CUDA_VISIBLE_DEVICES=0; without them run_campaign.py refuses at preflight and
# the CLI would pin GPU 7 and train on CPU).
#
# ENV
#   SKIP_BOOTSTRAP=1   skip step 1 (a pod already bootstrapped on this volume)
#   NO_STOP=1          leave the pod running at the end (debugging only)
#   REPO_REF=<ref>     pin a revision for the bootstrap's clone/checkout

set -uo pipefail

EXPERIMENT="${1:-}"
WORKSPACE="${WORKSPACE:-/workspace}"
REPO_DIR="${REPO_DIR:-$WORKSPACE/bio-is-curriculum}"
LOG_DIR="$WORKSPACE/logs"
ENV_FILE="$WORKSPACE/env.sh"

case "$EXPERIMENT" in
  rare)       CAMPAIGNS="y19"      ; ATC="wos11967" ;;
  budget)     CAMPAIGNS="y20a y20" ; ATC="ohsumed twitter wos11967" ;;
  stability)  CAMPAIGNS="y21"      ; ATC="ohsumed twitter wos11967" ;;
  *)
    echo "usage: $0 {rare|budget|stability}" >&2
    exit 2
    ;;
esac

mkdir -p "$LOG_DIR"
MAIN_LOG="$LOG_DIR/$EXPERIMENT.log"

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$MAIN_LOG"; }

log "experiment=$EXPERIMENT campaigns='$CAMPAIGNS' atcbench='$ATC'"

# --------------------------------------------------------------------------- #
# 1. Bootstrap
# --------------------------------------------------------------------------- #
if [ "${SKIP_BOOTSTRAP:-0}" = "1" ]; then
  log "bootstrap skipped (SKIP_BOOTSTRAP=1)"
else
  log "bootstrap starting -> $LOG_DIR/$EXPERIMENT-bootstrap.log"
  # reuters90 only: the bootstrap's step-9 gate dry-runs Y1 on it. The corpora
  # this experiment trains on come from prepare_atcbench.py, via ATCBENCH_DATASETS.
  if ! DATASETS="reuters90" ATCBENCH_DATASETS="$ATC" \
        bash "$REPO_DIR/scripts/pod_bootstrap.sh" \
        > "$LOG_DIR/$EXPERIMENT-bootstrap.log" 2>&1; then
    log "BOOTSTRAP FAILED — see $LOG_DIR/$EXPERIMENT-bootstrap.log; stopping the pod"
    tail -n 40 "$LOG_DIR/$EXPERIMENT-bootstrap.log" | tee -a "$MAIN_LOG"
    [ "${NO_STOP:-0}" = "1" ] || bash "$REPO_DIR/scripts/stop_pod.sh"
    exit 1
  fi
  log "bootstrap complete"
fi

cd "$REPO_DIR" || { log "FAIL: $REPO_DIR is missing"; exit 1; }

# --------------------------------------------------------------------------- #
# 2-3. Campaigns, with the calibration step wedged into the budget experiment
# --------------------------------------------------------------------------- #
FAILED=""

run_campaign() {
  local camp="$1"
  local log_file="$LOG_DIR/$EXPERIMENT-$camp.log"
  log "campaign $camp starting -> $log_file"
  if bash -c "source '$ENV_FILE' && uv run python scripts/run_campaign.py --campaign $camp" \
      >> "$log_file" 2>&1; then
    log "campaign $camp finished ok"
    return 0
  fi
  log "campaign $camp FAILED (see $log_file)"
  tail -n 30 "$log_file" | tee -a "$MAIN_LOG"
  FAILED="$FAILED $camp"
  return 1
}

# The rare-class campaign stands or falls on the dataset matching the hashes the
# masks were drawn from. Check that on CPU, in seconds, before the GPU work.
if [ "$EXPERIMENT" = "rare" ]; then
  log "preflight: WOS11967 hashes and masks"
  if bash -c "source '$ENV_FILE' && uv run python scripts/preflight_wos_rare.py" \
      > "$LOG_DIR/$EXPERIMENT-preflight.log" 2>&1; then
    log "preflight ok"
  else
    log "PREFLIGHT FAILED — see $LOG_DIR/$EXPERIMENT-preflight.log; stopping the pod"
    tail -n 30 "$LOG_DIR/$EXPERIMENT-preflight.log" | tee -a "$MAIN_LOG"
    [ "${NO_STOP:-0}" = "1" ] || bash "$REPO_DIR/scripts/stop_pod.sh"
    exit 1
  fi
fi

for camp in $CAMPAIGNS; do
  # Y20's step caps are TODO(placeholder) until Y20a has been measured; the
  # runner refuses the campaign otherwise, so calibrate between the two.
  if [ "$camp" = "y20" ]; then
    log "calibrating the Y20 step caps from the Y20a measurement"
    if bash -c "source '$ENV_FILE' && uv run python scripts/calibrate_budget_steps.py \
          --results-dir results/raw_budget_external --write" \
        >> "$LOG_DIR/$EXPERIMENT-calibration.log" 2>&1; then
      log "caps filled (see $LOG_DIR/$EXPERIMENT-calibration.log)"
    else
      log "CALIBRATION FAILED — skipping $camp"
      tail -n 30 "$LOG_DIR/$EXPERIMENT-calibration.log" | tee -a "$MAIN_LOG"
      FAILED="$FAILED calibration"
      continue
    fi
  fi
  run_campaign "$camp"
done

# The rare-class experiment's predictions are laid out for the advisor's
# evaluator here; the evaluator itself is run by hand, against the original data.
if [ "$EXPERIMENT" = "rare" ]; then
  log "collecting predictions for avaliar_wos.py"
  bash -c "source '$ENV_FILE' && uv run python scripts/collect_wos_rare_predictions.py --overwrite" \
      >> "$LOG_DIR/$EXPERIMENT-collect.log" 2>&1 \
      || log "collection reported a problem (see $LOG_DIR/$EXPERIMENT-collect.log)"
fi

# --------------------------------------------------------------------------- #
# 4. Status snapshot, then stop the pod
# --------------------------------------------------------------------------- #
for camp in $CAMPAIGNS; do
  bash -c "source '$ENV_FILE' && uv run python scripts/run_campaign.py --campaign $camp --status" \
      >> "$LOG_DIR/$EXPERIMENT-status.log" 2>&1 || true
done

if [ -n "$FAILED" ]; then
  log "DONE WITH FAILURES:$FAILED"
else
  log "DONE — all campaigns complete"
fi

sync
if [ "${NO_STOP:-0}" = "1" ]; then
  log "pod left running (NO_STOP=1)"
else
  log "stopping the pod"
  bash "$REPO_DIR/scripts/stop_pod.sh" 2>&1 | tee -a "$MAIN_LOG"
fi

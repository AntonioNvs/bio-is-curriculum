#!/usr/bin/env bash
#
# stop_pod.sh — stop the RunPod pod this runs on, so an unattended campaign does
# not keep billing GPU time after its last shard.
#
# Chain it after the campaign with `;`, not `&&`, so a failed or poisoned
# campaign stops the pod too:
#
#   nohup bash -c "source /workspace/env.sh && \
#       uv run python scripts/run_campaign.py --campaign y9; \
#       bash scripts/stop_pod.sh" > /workspace/logs/y9.log 2>&1 &
#
# WHAT SURVIVES A STOP
# /workspace (the pod volume: repo, results/, state/ ledger and done-markers,
# logs/) is kept; the container disk is wiped. So nothing a campaign writes is
# lost, and a restarted pod resumes the campaign from its ledger. A stopped pod
# still bills for its volume — remove it once the results are copied off.
#
# ENV
#   STOP_POD_DELAY_S  grace period before stopping (default 30), to Ctrl-C an
#                     interactive call.

set -o pipefail

# RunPod injects RUNPOD_POD_ID and a pod-scoped RUNPOD_API_KEY into the container
# environment. A shell that did not inherit them can recover them from here.
if [ -z "${RUNPOD_POD_ID:-}" ] && [ -f /etc/rp_environment ]; then
  # shellcheck disable=SC1091
  . /etc/rp_environment
fi

if [ -z "${RUNPOD_POD_ID:-}" ]; then
  echo "stop_pod: RUNPOD_POD_ID is unset — not on a RunPod pod; nothing stopped." >&2
  exit 1
fi
if ! command -v runpodctl >/dev/null 2>&1; then
  echo "stop_pod: runpodctl not found; stop pod $RUNPOD_POD_ID from the console." >&2
  exit 1
fi

delay="${STOP_POD_DELAY_S:-30}"
echo "stop_pod: stopping pod $RUNPOD_POD_ID in ${delay}s ($(date -u +%FT%TZ))"
sleep "$delay"
sync  # flush results to the volume before the container goes away

# runpodctl >= 2 spells it `pod stop <id>`; older builds shipped in some images
# only know `stop pod <id>`.
runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"

#!/usr/bin/env bash
# FastEvo overnight queue. Runs the first line of runs/queue/pending.txt (a shell command, executed from
# the repository root), moves it to done.txt with exit code and timestamps, and repeats. Before each job it
# waits until no evo_*_search.py is running (no overlapping GPU jobs, clean timings). When pending.txt is
# empty it polls for new lines for IDLE_MIN minutes, then exits. Lines starting with # are skipped.
#
#   nohup scripts/queue_runner.sh > runs/queue/runner.log 2>&1 &
set -uo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
Q="$REPO_DIR/runs/queue"
IDLE_MIN=${IDLE_MIN:-180}
touch "$Q/pending.txt" "$Q/done.txt"
idle=0
while true; do
    while pgrep -f "python evo_(drop|quant|prune)_search.py" > /dev/null; do sleep 60; done
    job=$(flock "$Q/pending.txt" bash -c 'l=$(grep -v "^\s*\(#\|$\)" "$0" | head -1); if [ -n "$l" ]; then grep -vxF -- "$l" "$0" > "$0.tmp"; cat "$0.tmp" > "$0"; rm "$0.tmp"; fi; printf "%s" "$l"' "$Q/pending.txt")
    if [ -z "$job" ]; then
        idle=$((idle + 1))
        [ "$idle" -gt "$IDLE_MIN" ] && { echo "$(date -Is) queue idle, exiting"; exit 0; }
        sleep 60
        continue
    fi
    idle=0
    start=$(date -Is)
    echo "$start START $job"
    (cd "$REPO_DIR" && bash -c "$job")
    rc=$?
    echo "$(date -Is) END rc=$rc $job"
    echo "$start $(date -Is) rc=$rc $job" >> "$Q/done.txt"
done

#!/bin/bash
# Phase 7 quota-aware completion loop: waits for the Gemini daily quota
# reset (08:00 UTC), runs the resume chain, then repeats daily (max 5
# rounds) until every category is complete. Each round aborts a category
# after 6 consecutive provider errors, so a round never burns hours
# against an exhausted quota.
cd ~/workspace/security-assistant/backend
for round in 1 2 3 4 5; do
  NOW=$(date -u +%s)
  TARGET=$(date -u -d "today 08:02" +%s)
  if [ "$NOW" -ge "$TARGET" ]; then TARGET=$(date -u -d "tomorrow 08:02" +%s); fi
  WAIT=$((TARGET - NOW))
  echo "[loop] round $round: sleeping ${WAIT}s until 08:02 UTC"
  sleep "$WAIT"
  echo "[loop] round $round: starting chain $(date -u)"
  bash tests/eval/run_chain.sh
  # stop early if nothing remains: no infra_error rows left anywhere
  if ! grep -lq '"status": "infra_error"' tests/eval/results/*.jsonl 2>/dev/null \
     && [ -f tests/eval/results/db.jsonl ] \
     && [ "$(wc -l < tests/eval/results/db.jsonl)" -ge 640 ]; then
    echo "[loop] all categories complete; exiting"
    break
  fi
done
echo LOOP_DONE

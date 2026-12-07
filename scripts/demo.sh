#!/usr/bin/env bash
# End-to-end demo over HTTP against a running API + worker (docker compose up, or `cre api` + `cre worker`).
# Usage: API=http://localhost:8000 KEY=dev-admin-key scripts/demo.sh data/generated/leases/lease_005.pdf
set -euo pipefail
API=${API:-http://localhost:8000}
KEY=${KEY:-dev-admin-key}
FILE=${1:-data/generated/leases/lease_000.pdf}
H=(-H "X-API-Key: $KEY")

echo "1) upload $FILE"
DOC=$(curl -sf "${H[@]}" -F "file=@$FILE" "$API/v1/documents" | python -c 'import sys,json; print(json.load(sys.stdin)["doc_id"])')
echo "   doc_id=$DOC"

echo "2) create job (Idempotency-Key makes retries safe)"
JOB=$(curl -sf "${H[@]}" -H "Idempotency-Key: demo-$DOC" -H 'Content-Type: application/json' \
  -d "{\"type\":\"lease_extraction\",\"doc_id\":\"$DOC\"}" "$API/v1/jobs" | python -c 'import sys,json; print(json.load(sys.stdin)["id"])')
echo "   job_id=$JOB"

echo "3) wait for the worker"
for _ in $(seq 1 60); do
  STATUS=$(curl -sf "${H[@]}" "$API/v1/jobs/$JOB" | python -c 'import sys,json; print(json.load(sys.stdin)["status"])')
  [[ "$STATUS" == queued || "$STATUS" == running ]] || break
  sleep 1
done
curl -sf "${H[@]}" "$API/v1/jobs/$JOB" | python -c '
import sys, json
j = json.load(sys.stdin); r = j["result"]
print("   status:", j["status"], "| confidence:", r.get("confidence"), "| cost $", j["cost_usd"])
for k, v in r.get("comp", {}).items():
    if k != "citations": print(f"     {k}: {v}")
for why in r.get("escalation_reasons", []): print("   escalated:", why)'

if [[ "$STATUS" == awaiting_review ]]; then
  TASK=$(curl -sf "${H[@]}" "$API/v1/jobs/$JOB" | python -c 'import sys,json; print(json.load(sys.stdin)["result"]["review_task_id"])')
  echo "4) reviewer approves task $TASK (resumes the paused graph)"
  curl -sf "${H[@]}" -H 'Content-Type: application/json' -d '{"decision":"approve","note":"checked against PDF"}' \
    "$API/v1/reviews/$TASK/decision"; echo
fi

COMP=$(curl -sf "${H[@]}" "$API/v1/jobs/$JOB" | python -c 'import sys,json; print(json.load(sys.stdin)["result"]["comp_id"])')
echo "5) audit log for $COMP"
curl -sf "${H[@]}" "$API/v1/audit?record_id=$COMP" | python -c '
import sys, json
for a in json.load(sys.stdin):
    print("   #%s %s by %s via %s v%s prompt %s" % (a["id"], a["action"], a["reviewer"], a["agent_name"], a["agent_version"], a["prompt_version"]))'

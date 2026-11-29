#!/usr/bin/env bash
# Start the built image, check that it scores a request, and that a retry after a
# container restart is recognised as a duplicate.
set -euo pipefail

IMAGE="${IMAGE:-fraudshield}"
PORT="${PORT:-8000}"
KEY="smoke-test-key"
NAME="fraudshield-smoke-$$"

cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then docker logs "$NAME" || true; fi
  docker rm -f -v "$NAME" >/dev/null 2>&1 || true
  exit "$status"
}
trap cleanup EXIT

wait_until_ready() {
  for _ in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:$PORT/ready" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  echo "service did not become ready" >&2
  return 1
}

score() {
  curl -fsS "http://127.0.0.1:$PORT/v1/predict" -H "x-api-key: $KEY" -d '{
    "transaction_id": "smoke-1", "customer_id": "smoke", "timestamp": "2026-07-01T10:00:00Z",
    "amount": 25, "merchant_id": "M-grocery-001", "category": "grocery",
    "channel": "pos", "country": "IN"}'
}

docker run -d --name "$NAME" -p "127.0.0.1:$PORT:8000" \
  -e FRAUDSHIELD_API_KEY="$KEY" "$IMAGE" >/dev/null
wait_until_ready
score | grep -q '"duplicate":false'
docker restart "$NAME" >/dev/null
wait_until_ready
score | grep -q '"duplicate":true'
echo "smoke test passed"

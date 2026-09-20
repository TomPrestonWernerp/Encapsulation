#!/usr/bin/env sh
set -eu
: "${API_KEY:?Set API_KEY before running}"
API_BASE="${API_BASE:-http://127.0.0.1:14541}"
curl --fail-with-body "$API_BASE/health"
curl --fail-with-body "$API_BASE/api/v2/model/status" -H "X-API-Key: $API_KEY"
if [ "$#" -gt 0 ]; then
  curl --fail-with-body "$API_BASE/api/v2/validate" -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" --data-binary "@$1"
fi
# The real model bundle is mounted by docker-compose; readiness must succeed.
curl --fail-with-body "$API_BASE/ready"

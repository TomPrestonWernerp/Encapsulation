#!/usr/bin/env bash
set -euo pipefail

: "${API_BASE_URL:=http://127.0.0.1:8000}"
: "${API_KEY:?请先 export API_KEY=固定密钥}"

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_file="${project_dir}/output.json"

curl --fail-with-body --silent --show-error \
  -H "X-API-Key: ${API_KEY}" \
  -F "radar_file=@${project_dir}/examples/radar.json;type=application/json" \
  -F "air_quality_file=@${project_dir}/examples/air_quality.json;type=application/json" \
  -F "weather_file=@${project_dir}/examples/weather.json;type=application/json" \
  "${API_BASE_URL}/api/v1/inversions/files" \
  -o "${output_file}"

python3 - "${output_file}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    data = json.load(stream)
print("period_id:", data["period_id"])
print("algorithm mode:", data["algorithm"]["mode"])
print("PM25 rays:", len(data["results"].get("PM25", [])))
print("PM10 rays:", len(data["results"].get("PM10", [])))
print("output:", sys.argv[1])
PY

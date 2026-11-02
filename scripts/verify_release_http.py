"""Local HTTP release acceptance. Reads a protected env file without printing secrets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def request(port, path, key=None, data=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-API-Key"] = key
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=180) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--baseline-port", type=int)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--request", type=Path, action="append", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--version", default="0.1.9")
    args = parser.parse_args()
    key = next(line.split("=", 1)[1].strip().strip('"\'')
               for line in args.env_file.read_text(encoding="utf-8-sig").splitlines() if line.startswith("API_KEY="))
    report = {"passed": False, "port": args.port, "checks": {}, "cases": []}
    checks = report["checks"]
    for _ in range(30):
        try:
            if request(args.port, "/ready")[0] == 200:
                break
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(2)
    status, body = request(args.port, "/health")
    checks["health_version"] = status == 200 and json.loads(body)["version"] == args.version
    status, body = request(args.port, "/ready")
    checks["two_models_ready"] = status == 200 and json.loads(body)["model_count"] == 2
    checks["unauthorized"] = request(args.port, "/api/v2/model/status")[0] == 401
    checks["wrong_key"] = request(args.port, "/api/v2/model/status", "release-test-invalid-key")[0] == 401
    status, body = request(args.port, "/api/v2/model/status", key)
    checks["authenticated_status"] = status == 200
    report["model_status"] = json.loads(body) if status == 200 else None
    status, docs = request(args.port, "/docs")
    checks["lightweight_swagger"] = status == 200 and all(x in docs.decode() for x in (
        '"syntaxHighlight": false', '"defaultModelsExpandDepth": -1', '"docExpansion": "none"'))
    qz_results = []
    for path in args.request:
        payload = path.read_bytes()
        status, body = request(args.port, "/api/v2/inversions", key, payload)
        result = json.loads(body)
        passed = status == 200
        case = {"request_file": path.name, "http_status": status,
                "request_sha256": hashlib.sha256(payload).hexdigest()}
        if passed:
            rows = result["results"]
            passed = len(rows) == 500 and all(len(row[k]) == 250 for row in rows
                     for k in ("DistanceArray", "AlphaArray", "PM25Array", "PM10Array"))
            case.update(period_id=result["period_id"], algorithm=result["algorithm"],
                        result_sha256=digest(rows), warnings_sha256=digest(result["warnings"]),
                        result_count=len(rows), warning_count=len(result["warnings"]),
                        processing_ms=result["processing_ms"])
            args.report.with_name(path.stem + "-response.json").write_text(
                json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            if result["algorithm"]["region_id"] == "dongyang" and args.baseline_port:
                old_status, old_body = request(args.baseline_port, "/api/v2/inversions", key, payload)
                old = json.loads(old_body)
                checks["dongyang_results_unchanged"] = old_status == 200 and rows == old.get("results")
                checks["dongyang_warnings_unchanged"] = result["warnings"] == old.get("warnings")
            if "quzhou-reference" in path.stem or "quzhou-reordered" in path.stem:
                qz_results.append(rows)
        case["passed"] = passed
        report["cases"].append(case)
    if len(qz_results) > 1:
        checks["metric_reordering_unchanged"] = qz_results[0] == qz_results[1]
    report["passed"] = all(checks.values()) and all(x["passed"] for x in report["cases"])
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checks": checks,
                      "cases": [{k: v for k, v in x.items() if k != "algorithm"} for x in report["cases"]]}, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()

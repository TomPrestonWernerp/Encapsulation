"""API_KEY=... python examples/client_v2.py request.json [--validate] [--url ...]"""
import argparse
import json
import os
from pathlib import Path
import urllib.error
import urllib.request


def main():
    p = argparse.ArgumentParser()
    p.add_argument("request_file")
    p.add_argument("--validate", action="store_true")
    p.add_argument("--url", default="http://127.0.0.1:14541")
    p.add_argument("--output", default="response-v2.json")
    args = p.parse_args()
    secret = os.environ["API_KEY"]
    endpoint = "/api/v2/validate" if args.validate else "/api/v2/inversions"
    request = urllib.request.Request(
        args.url.rstrip("/") + endpoint,
        data=Path(args.request_file).read_bytes(),
        headers={"Content-Type": "application/json", "X-API-Key": secret}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}")
        raise SystemExit(1)
    with Path(args.output).open("xb") as f:
        f.write(body)
    print(f"已保存响应: {args.output}")


if __name__ == "__main__":
    main()

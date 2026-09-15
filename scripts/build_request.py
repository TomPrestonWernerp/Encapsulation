"""Wrap a complete RAW ray list plus aligned station observations."""
import argparse
import json
from pathlib import Path
from app.schemas import InversionRequest
from app.services.bundle import strict_json


def main():
    parser = argparse.ArgumentParser()
    for name in ("radar", "air", "weather", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--expected-ray-count", required=True, type=int,
                        help="调用方从设备/消息元数据确认的完整周期射线数")
    parser.add_argument("--deduplicate-angles", choices=("keep-first", "keep-last"),
                        help="按HAngle去重；仅用于调用方已确认重复消息的周期")
    args = parser.parse_args()
    radar = strict_json(Path(args.radar).read_bytes())
    if args.deduplicate_angles:
        items = radar if args.deduplicate_angles == "keep-first" else reversed(radar)
        by_angle = {}
        for ray in items:
            by_angle.setdefault(ray["HAngle"], ray)
        radar = list(by_angle.values())
        if args.deduplicate_angles == "keep-last":
            radar.reverse()
        print(f"HAngle去重后剩余 {len(radar)} 条射线")
    payload = InversionRequest.model_validate({
        "radar": {"complete": True, "expected_ray_count": args.expected_ray_count, "rays": radar},
        "air_quality": strict_json(Path(args.air).read_bytes()),
        "weather": strict_json(Path(args.weather).read_bytes()),
    })
    output = Path(args.output)
    # Avoid overwriting caller data.
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload.model_dump(mode="json"), stream, ensure_ascii=False, allow_nan=False)
    print(f"输入合同校验通过，已生成 {output}；此步骤未运行模型")


if __name__ == "__main__":
    main()

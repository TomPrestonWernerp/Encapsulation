from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _read_secret() -> str:
    secret_file = os.getenv("API_KEY_FILE", "").strip()
    if secret_file:
        try:
            return Path(secret_file).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise RuntimeError(f"无法读取 API_KEY_FILE: {exc}") from exc
    return os.getenv("API_KEY", "").strip()


@dataclass(frozen=True)
class Settings:
    app_name: str
    api_key: str
    max_request_body_mb: int
    default_max_range_km: float
    output_precision: int
    docs_enabled: bool
    model_bundle_dir: str = "model_bundles"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        app_name=os.getenv("APP_NAME", "光量子雷达颗粒物浓度网格化反演 API"),
        api_key=_read_secret(),
        max_request_body_mb=int(os.getenv("MAX_REQUEST_BODY_MB", "64")),
        default_max_range_km=float(os.getenv("DEFAULT_MAX_RANGE_KM", "7.5")),
        output_precision=int(os.getenv("OUTPUT_PRECISION", "4")),
        docs_enabled=os.getenv("ENABLE_DOCS", "true").lower() == "true",
        model_bundle_dir=os.getenv("MODEL_BUNDLE_DIR", "model_bundles"),
    )


def validate_startup_settings(settings: Settings) -> None:
    if not settings.api_key.isascii() or any(c.isspace() for c in settings.api_key):
        raise RuntimeError("API_KEY 必须为无空白的 ASCII 字符串")
    if len(settings.api_key) < 16:
        raise RuntimeError("必须通过 API_KEY 或 API_KEY_FILE 配置至少 16 个字符的固定密钥")
    if settings.api_key.lower() in {
        "change-me",
        "changeme",
        "your-api-key",
        "replace-with-a-long-random-fixed-key",
    }:
        raise RuntimeError("API_KEY 仍是示例值，请替换为真实固定密钥")
    if not 1 <= settings.max_request_body_mb <= 1024:
        raise RuntimeError("MAX_REQUEST_BODY_MB 必须在 1 到 1024 之间")
    if not 0.3 <= settings.default_max_range_km <= 15.0:
        raise RuntimeError("DEFAULT_MAX_RANGE_KM 必须在 0.3 到 15.0 km 之间")
    if not 0 <= settings.output_precision <= 8:
        raise RuntimeError("OUTPUT_PRECISION 必须在 0 到 8 之间")

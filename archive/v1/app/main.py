from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app import __version__
from app.auth import require_api_key
from app.config import get_settings, validate_startup_settings
from app.schemas import ErrorResponse, InversionRequest, InversionResponse
from app.services.inversion import InputContractError, run_inversion


settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    validate_startup_settings(settings)
    yield


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description="接收雷达 PPI、空气质量站和气象站三部分数据，输出 PM2.5/PM10 网格化反演结果。",
    docs_url="/docs" if settings.docs_enabled else None,
    redoc_url="/redoc" if settings.docs_enabled else None,
    openapi_url="/openapi.json" if settings.docs_enabled else None,
    lifespan=lifespan,
)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or str(uuid.uuid4())


def _error(request: Request, status_code: int, code: str, message: str, details=None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=jsonable_encoder(
            {"error": {"code": code, "message": message, "request_id": _request_id(request), "details": details}}
        ),
        headers={
            "X-Request-ID": _request_id(request),
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


@app.middleware("http")
async def request_context(request: Request, call_next):
    supplied_id = request.headers.get("X-Request-ID", "")
    request.state.request_id = supplied_id[:64] if supplied_id and supplied_id.isascii() else str(uuid.uuid4())
    content_length = request.headers.get("content-length")
    max_bytes = settings.max_request_body_mb * 1024 * 1024
    if content_length:
        try:
            if int(content_length) > max_bytes:
                return _error(request, 413, "REQUEST_TOO_LARGE", f"请求体不能超过 {settings.max_request_body_mb} MB")
        except ValueError:
            return _error(request, 400, "INVALID_CONTENT_LENGTH", "Content-Length 不是有效整数")
    # Enforce the same limit for chunked requests that omit Content-Length.
    # Starlette caches the body, so downstream JSON/multipart parsing can replay it.
    if request.method in {"POST", "PUT", "PATCH"}:
        body = await request.body()
        if len(body) > max_bytes:
            return _error(request, 413, "REQUEST_TOO_LARGE", f"请求体不能超过 {settings.max_request_body_mb} MB")
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(RequestValidationError)
async def request_validation_handler(request: Request, exc: RequestValidationError):
    return _error(request, 422, "VALIDATION_ERROR", "请求结构或字段校验失败", exc.errors())


@app.exception_handler(InputContractError)
async def contract_error_handler(request: Request, exc: InputContractError):
    return _error(request, 422, "INPUT_CONTRACT_ERROR", str(exc))


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException):
    message = str(exc.detail)
    code = "AUTHENTICATION_ERROR" if exc.status_code == 401 else "HTTP_ERROR"
    response = _error(request, exc.status_code, code, message)
    for key, value in (exc.headers or {}).items():
        response.headers[key] = value
    return response


@app.get("/health", tags=["system"])
async def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/ready", tags=["system"])
async def ready() -> dict:
    validate_startup_settings(settings)
    return {"status": "ready", "algorithm_mode": "station-anchored-physics-runtime"}


@app.post(
    "/api/v1/inversions",
    response_model=InversionResponse,
    responses={401: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    tags=["inversion"],
    dependencies=[Depends(require_api_key)],
)
def invert_json(payload: InversionRequest, request: Request):
    return run_inversion(payload, _request_id(request), settings)


async def _load_json_upload(upload: UploadFile, label: str) -> object:
    max_bytes = settings.max_request_body_mb * 1024 * 1024
    content = await upload.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise InputContractError(f"{label} 文件超过 {settings.max_request_body_mb} MB")
    try:
        return json.loads(content.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputContractError(f"{label} 不是有效的 UTF-8 JSON 文件: {exc}") from exc


@app.post(
    "/api/v1/inversions/files",
    response_model=InversionResponse,
    responses={401: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    tags=["inversion"],
    dependencies=[Depends(require_api_key)],
)
async def invert_files(
    request: Request,
    radar_file: UploadFile = File(..., description="雷达 PPI JSON 文件"),
    air_quality_file: UploadFile = File(..., description="空气质量站 JSON 文件"),
    weather_file: UploadFile = File(..., description="气象站 JSON 文件"),
):
    raw = {
        "radar": await _load_json_upload(radar_file, "radar_file"),
        "air_quality": await _load_json_upload(air_quality_file, "air_quality_file"),
        "weather": await _load_json_upload(weather_file, "weather_file"),
    }
    try:
        payload = InversionRequest.model_validate(raw)
    except ValidationError as exc:
        return _error(request, 422, "VALIDATION_ERROR", "上传文件内容校验失败", exc.errors())
    return run_inversion(payload, _request_id(request), settings)

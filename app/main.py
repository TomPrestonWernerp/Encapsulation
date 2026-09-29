from __future__ import annotations
import logging
import secrets
import threading
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app import __version__
from app.config import get_settings, validate_startup_settings
from app.schemas import InversionRequest, InversionResponse
from app.services.bundle import strict_json
from app.services.inversion import InputContractError, ComputationError
from app.services.registry import ModelRuntimeRegistry

logger = logging.getLogger("lidar-api")
key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


def create_app(settings=None, runtime_factory=ModelRuntimeRegistry):
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application):
        validate_startup_settings(settings)
        application.state.runtime = None
        application.state.model_error = None
        try:
            application.state.runtime = await run_in_threadpool(runtime_factory, settings.model_bundle_dir)
        except Exception as exc:
            # Service remains inspectable, but no successful calculation is possible.
            application.state.model_error = str(exc)
            logger.warning("Model is not ready: %s", type(exc).__name__)
        yield

    application = FastAPI(
        title=settings.app_name, version=__version__,
        description="完整周期 RAW + 可变站点/指标的空气质量与气象数据 -> 模型网格反演。服务根据请求中已有的 LidarSN 选择部署模型，无需额外区域字段。",
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        # Full-cycle requests/responses are several MB. Keep the interactive docs
        # lightweight; syntax highlighting such payloads can stall a browser tab.
        swagger_ui_parameters={
            "syntaxHighlight": False,
            "defaultModelsExpandDepth": -1,
            "docExpansion": "none",
            "deepLinking": False,
            "validatorUrl": None,
        },
        lifespan=lifespan,
    )
    application.state.runtime = None
    application.state.model_error = "服务尚未初始化"
    gate = threading.BoundedSemaphore(1)

    def error(request, status, code, message, details=None):
        rid = getattr(request.state, "request_id", "")
        return JSONResponse(
            status_code=status,
            content={"error": {"code": code, "message": message, "request_id": rid, "details": details}},
            headers={"X-Request-ID": rid, "Cache-Control": "no-store",
                     "X-Content-Type-Options": "nosniff"},
        )

    def valid_key(request):
        candidate = request.headers.get("X-API-Key")
        if candidate is None:
            scheme, _, token = request.headers.get("Authorization", "").partition(" ")
            candidate = token if scheme.lower() == "bearer" else ""
        return bool(candidate) and secrets.compare_digest(candidate.encode("utf-8"), settings.api_key.encode("utf-8"))

    @application.middleware("http")
    async def boundaries(request, call_next):
        request.state.request_id = str(uuid.uuid4())
        if request.url.path.startswith("/api/") and not valid_key(request):
            response = error(request, 401, "AUTHENTICATION_ERROR", "API 密钥缺失或无效")
            response.headers["WWW-Authenticate"] = "ApiKey"
            return response
        reserved = request.method == "POST" and (
            request.url.path.startswith("/api/v2/inversions") or request.url.path == "/api/v2/validate"
        )
        if reserved and not gate.acquire(blocking=False):
            response = error(request, 429, "BUSY", "当前计算槽已占用，请稍后重试")
            response.headers["Retry-After"] = "5"
            return response
        try:
            max_bytes = settings.max_request_body_mb * 1024 * 1024
            length = request.headers.get("content-length")
            if length is not None:
                try:
                    size = int(length)
                    if size < 0:
                        raise ValueError()
                except ValueError:
                    return error(request, 400, "INVALID_CONTENT_LENGTH", "Content-Length 无效")
                if size > max_bytes:
                    return error(request, 413, "REQUEST_TOO_LARGE", "请求体超过大小限制")
            if request.method in {"POST", "PUT", "PATCH"}:
                body = bytearray()
                async for chunk in request.stream():
                    if len(body) + len(chunk) > max_bytes:
                        return error(request, 413, "REQUEST_TOO_LARGE", "请求体超过大小限制")
                    body.extend(chunk)
                request._body = bytes(body)
                if request.headers.get("content-type", "").split(";")[0] == "application/json":
                    try:
                        strict_json(request._body)
                    except (ValueError, UnicodeError):
                        return error(request, 400, "INVALID_JSON", "JSON 无效、含重复键或非有限数值")
            response = await call_next(request)
            response.headers["X-Request-ID"] = request.state.request_id
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            return response
        finally:
            if reserved:
                gate.release()

    def validation_details(exc):
        # Do not echo potentially huge input arrays or sensitive caller data.
        return [{"loc": list(e["loc"]), "message": e["msg"], "type": e["type"]} for e in exc.errors()[:20]]

    @application.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return error(request, 422, "VALIDATION_ERROR", "输入合同校验失败", validation_details(exc))

    @application.exception_handler(InputContractError)
    async def contract_error(request, exc):
        return error(request, 422, "INPUT_CONTRACT_ERROR", str(exc), exc.details)

    @application.exception_handler(ComputationError)
    async def computation_error(request, exc):
        return error(request, 500, "COMPUTATION_FAILED", str(exc))

    @application.exception_handler(HTTPException)
    async def http_error(request, exc):
        return error(request, exc.status_code, "HTTP_ERROR", str(exc.detail))

    async def secured(request: Request, key=Depends(key_scheme)):
        # Also protects direct route invocation if middleware is later reorganized.
        if not valid_key(request):
            raise HTTPException(401, "API 密钥缺失或无效")

    @application.get("/health", tags=["system"])
    async def health():
        return {"status": "ok", "version": __version__}

    @application.get("/ready", tags=["system"])
    async def ready(request: Request):
        if application.state.runtime is None:
            return error(request, 503, "MODEL_NOT_READY", "模型包未就绪；请查看鉴权后的 /api/v2/model/status")
        runtime = application.state.runtime
        count = len(runtime.runtimes) if hasattr(runtime, "runtimes") else 1
        return {"status": "ready", "engine": "multi-model-registry", "model_count": count,
                "selection_key": "radar.rays[*].LidarSN"}

    @application.get("/api/v2/model/status", dependencies=[Depends(secured)], tags=["system"])
    async def model_status():
        runtime = application.state.runtime
        if runtime is not None and hasattr(runtime, "model_statuses"):
            models = runtime.model_statuses()
            return {
                "ready": True, "reason": application.state.model_error,
                "selection_key": "radar.rays[*].LidarSN", "region_field_required": False,
                "models": models, "input_contracts": [item["input_contract"] for item in models],
                # Preserve the single-bundle response fields for existing clients/tests.
                "model_id": models[0]["model_id"] if len(models) == 1 else None,
                "input_contract": models[0]["input_contract"] if len(models) == 1 else None,
                "required_assets": ["经算法方确认的配置", "与适配器结构严格匹配的训练权重",
                                    "训练集归一化统计量", "系统标定参数", "遮挡区间"],
            }
        return {
            "ready": runtime is not None,
            "model_id": runtime.manifest.model_id if runtime else None,
            "reason": application.state.model_error,
            "reviewed_by_algorithm_owner": runtime.manifest.reviewed_by_algorithm_owner if runtime else None,
            "assumptions": runtime.manifest.assumptions if runtime else [],
            "input_contract": runtime.input_contract() if runtime else None,
            "required_assets": ["经算法方确认的配置", "与09兼容的训练权重", "训练集归一化统计量",
                                "系统标定参数", "遮挡区间"],
        }

    @application.post("/api/v2/validate", dependencies=[Depends(secured)], tags=["inversion"])
    def validate(payload: InversionRequest):
        runtime = application.state.runtime
        selected = runtime.for_payload(payload) if runtime is not None and hasattr(runtime, "for_payload") else runtime
        return {
            "valid": True, "model_ready": selected is not None,
            "period_id": payload.radar.rays[0].PeriodId,
            "lidar_sn": payload.radar.rays[0].LidarSN,
            "model_id": selected.manifest.model_id if selected is not None else None,
            "ray_count": len(payload.radar.rays),
            "note": "仅检查通用输入结构和周期，不检查模型必需站点/指标；正式计算仍可能返回422，不返回浓度数据",
        }

    def compute(payload, request):
        runtime = application.state.runtime
        if runtime is None:
            return error(request, 503, "MODEL_NOT_READY", "缺少或不兼容的模型包，不能进行真实模型计算")
        try:
            return runtime.compute(payload, request.state.request_id, settings.output_precision)
        except (InputContractError, ComputationError):
            raise
        except Exception as exc:
            logger.exception("Computation failed request_id=%s", request.state.request_id)
            raise ComputationError("原算法执行失败；请管理员按 request_id 查看日志") from exc

    responses = {401: {"description": "无效密钥"}, 413: {"description": "请求过大"},
                 422: {"description": "输入不符"}, 429: {"description": "忙"},
                 503: {"description": "模型未就绪"}, 500: {"description": "计算失败"}}

    @application.post("/api/v2/inversions", response_model=InversionResponse,
                      dependencies=[Depends(secured)], responses=responses, tags=["inversion"])
    def invert(payload: InversionRequest, request: Request):
        return compute(payload, request)

    @application.post("/api/v2/inversions/files", response_model=InversionResponse,
                      dependencies=[Depends(secured)], responses=responses, tags=["inversion"])
    async def invert_files(request: Request, radar_file: UploadFile = File(...),
                           air_quality_file: UploadFile = File(...), weather_file: UploadFile = File(...)):
        try:
            raw = {}
            for key, upload in (("radar", radar_file), ("air_quality", air_quality_file), ("weather", weather_file)):
                content = await upload.read(settings.max_request_body_mb * 1024 * 1024 + 1)
                raw[key] = strict_json(content)
            payload = InversionRequest.model_validate(raw)
        except ValidationError as exc:
            return error(request, 422, "VALIDATION_ERROR", "文件内容不符合合同", validation_details(exc))
        except (ValueError, UnicodeError):
            return error(request, 400, "INVALID_JSON", "文件必须为有效 UTF-8 JSON，不允许重复键")
        finally:
            await radar_file.close()
            await air_quality_file.close()
            await weather_file.close()
        return await run_in_threadpool(compute, payload, request)

    @application.post("/api/v1/inversions", deprecated=True, dependencies=[Depends(secured)])
    @application.post("/api/v1/inversions/files", deprecated=True, dependencies=[Depends(secured)])
    async def retired(request: Request):
        return error(request, 410, "API_VERSION_RETIRED",
                     "v1 简化物理引擎已停用，请迁移 v2；不再作为原机器学习模型结果提供")

    return application


app = create_app()

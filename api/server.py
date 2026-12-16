from __future__ import annotations

from collections.abc import Callable
import ipaddress
import json
import inspect
import logging
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from api.deployment import cors_allow_origin_regex
from api.auth import RequestIdentity, local_request_identity
from api.provider_setup import ProviderSetupController
from api.runtime import (
    CancellationRestoreError,
    ModelReplacementRequiredError,
    ReportAgentApiRuntime,
    StaleInterruptError,
    ThreadAlreadyRunningError,
    ThreadAwaitingReviewError,
)
from api.schemas import (
    ApiThreadState,
    AttachmentUploadResult,
    CompletedAnalysisResult,
    ConversationHistoryResponse,
    CreateThreadRequest,
    CreateThreadResponse,
    DatasetPreview,
    DatasetProvenance,
    DatasetSchemaResponse,
    ResetThreadResponse,
    RenameConversationRequest,
    ResumeInterruptRequest,
    RuntimeInfo,
    RuntimeOptions,
    SubmitMessageRequest,
    TablePreview,
)
from utils.attachment_artifacts import AttachmentError, AttachmentLimits
from utils.provider_setup import KEY_PROVIDERS, ProviderSetupError
from utils.review_interrupts import InvalidInterruptDecisionError
from utils.upload_plug import (
    CONTRACT_VERSION as UPLOAD_PLUG_CONTRACT,
    LEASE_NO_KEY_MESSAGE,
    LeaseKey,
    UploadPlugError,
    UploadPlugSettings,
    fetch_delivery,
    is_thread_id,
    lease_upload_key,
    quiet_http_logs,
    release_upload_key,
)

_LOGGER = logging.getLogger(__name__)

# Resolves the key the plug borrows for one upload window in this conversation. Raises
# UploadPlugError with LEASE_PROVIDER_UNSUPPORTED or LEASE_NO_KEY, KeyError for an unknown thread.
UploadPlugLeaseKey = Callable[[RequestIdentity, str], LeaseKey]


class UploadPlugCaps(BaseModel):
    """This app's attachment caps, sent to the plug so it can refuse an over-cap ZIP early."""

    max_files: int
    max_file_bytes: int
    max_total_bytes: int
    max_table_rows: int
    max_table_columns: int
    max_table_cells: int
    # optional since contract 4: data tables only; the checker counts its other files itself
    max_data_files: int


class UploadPlugInfo(BaseModel):
    origin: str
    contract: str
    caps: UploadPlugCaps


class UploadPlugUnconfigured(BaseModel):
    """The upload checker is required but not configured: attaching is off until it is."""

    required: Literal[True] = True
    configured: Literal[False] = False


class PlugAttachmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    handle: str


class PassedFilesRequest(BaseModel):
    """The staged files that passed the upload checker to download as one ZIP: ids only, in the body."""

    model_config = ConfigDict(extra="forbid")

    attachment_ids: list[str]


_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024
_PLUG_UPLOAD_REFUSAL = (
    "UPLOAD_PLUG_REQUIRED: uploads go through the upload "
    "plug; attach a ZIP with the paperclip"
)
_UNCONFIGURED_UPLOAD_REFUSAL = (
    "UPLOAD_PLUG_REQUIRED: uploads are disabled until the upload "
    "checker is configured"
)
_MULTIPART_OVERHEAD_BYTES = 1024 * 1024
# Room for the longest accepted key (8192 characters) plus JSON framing.
_PROVIDER_KEY_BODY_MAX_BYTES = 16 * 1024
# A lease request holds one conversation id.
_LEASE_BODY_MAX_BYTES = 1024
_LOOPBACK_HOST_NAMES = {"localhost", "127.0.0.1", "::1"}


class _RequestBodyTooLarge(Exception):
    pass


def _content_disposition(disposition: str, filename: str) -> str:
    clean = "".join(
        character
        for character in filename
        if character not in {"\x00", "\r", "\n"}
    )
    ascii_fallback = "".join(
        character if 32 <= ord(character) < 127 and character not in {'"', "\\"}
        else "_"
        for character in clean
    ) or "attachment"
    return (
        f'{disposition}; filename="{ascii_fallback}"; '
        f"filename*=UTF-8''{quote(clean, safe='')}"
    )


class AttachmentRequestBodyLimitMiddleware:
    def __init__(
        self,
        app: Any,
        *,
        max_bytes: int,
        refuse_uploads: bool = False,
        refusal_detail: str = _PLUG_UPLOAD_REFUSAL,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        # With the upload plug on (or required but not configured), plain uploads are refused
        # before any of the body is read, so raw file bytes never reach this process (no
        # multipart parsing, no temp files).
        self.refuse_uploads = refuse_uploads
        self.refusal_detail = refusal_detail

    async def __call__(self, scope, receive, send) -> None:
        is_attachment_upload = (
            scope.get("type") == "http"
            and scope.get("method") == "POST"
            and str(scope.get("path") or "").endswith("/attachments")
        )
        if not is_attachment_upload:
            await self.app(scope, receive, send)
            return
        if self.refuse_uploads:
            response = JSONResponse(
                status_code=409,
                content={"detail": self.refusal_detail},
                headers={"Connection": "close"},
            )
            await response(scope, receive, send)
            return

        headers = {
            key.lower(): value
            for key, value in list(scope.get("headers") or [])
        }
        declared_length = headers.get(b"content-length")
        if declared_length is not None:
            try:
                if int(declared_length) > self.max_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={"detail": "Attachment request body is too large"},
                    )
                    await response(scope, receive, send)
                    return
            except ValueError:
                pass

        received = 0
        response_started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body") or b"")
            if received > self.max_bytes:
                raise _RequestBodyTooLarge
            return message

        async def tracked_send(message):
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _RequestBodyTooLarge:
            if response_started:
                raise
            response = JSONResponse(
                status_code=413,
                content={"detail": "Attachment request body is too large"},
            )
            await response(scope, receive, send)


async def _read_bounded_attachment_uploads(
    files: list[UploadFile],
    limits: AttachmentLimits,
) -> list[tuple[str, str, bytes]]:
    if len(files) > limits.max_files_per_message:
        raise AttachmentError(
            "TOO_MANY_FILES",
            "upload exceeds the configured attachment count limit",
        )
    uploads: list[tuple[str, str, bytes]] = []
    aggregate_bytes = 0
    try:
        for upload in files:
            content = bytearray()
            while True:
                chunk = await upload.read(_UPLOAD_READ_CHUNK_BYTES)
                if not chunk:
                    break
                content.extend(chunk)
                aggregate_bytes += len(chunk)
                if len(content) > limits.max_bytes:
                    raise AttachmentError(
                        "FILE_TOO_LARGE",
                        (
                            f"{upload.filename or 'attachment'} exceeds the "
                            "configured attachment size limit"
                        ),
                    )
                if aggregate_bytes > limits.max_message_bytes:
                    raise AttachmentError(
                        "MESSAGE_ATTACHMENTS_TOO_LARGE",
                        "upload exceeds the configured total attachment size limit",
                    )
            uploads.append(
                (
                    upload.filename or "attachment",
                    upload.content_type or "",
                    bytes(content),
                )
            )
        return uploads
    finally:
        for upload in files:
            await upload.close()


def _forbidden(message: str) -> HTTPException:
    return HTTPException(
        status_code=403,
        detail={"code": "REQUEST_NOT_LOCAL", "field": None, "message": message},
    )


def _host_name(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):
        return host[1:].partition("]")[0]
    return host.rpartition(":")[0] if host.count(":") == 1 else host


def _require_loopback_host_and_own_origin(
    request: Request,
    extra_origins: frozenset[str],
) -> None:
    """Host must name this machine, and any Origin must be this exact page.

    The loopback Host defeats DNS rebinding (a foreign name resolved to
    127.0.0.1). The Origin must equal ``http://<Host header>``, the page this
    server serves, unless it is listed in REPORT_AGENT_KEY_SCREEN_EXTRA_ORIGINS
    (for a dev server); other local ports are other programs and are refused.
    """
    host_header = request.headers.get("host", "").strip().lower()
    if _host_name(host_header) not in _LOOPBACK_HOST_NAMES:
        raise _forbidden("Open the app at http://127.0.0.1 or http://localhost to change provider keys.")
    origin = request.headers.get("origin")
    if origin is not None:
        normalized = origin.strip().lower()
        if normalized != f"http://{host_header}" and normalized not in extra_origins:
            raise _forbidden("Provider keys can only be changed from this app's own page.")


def _require_local_browser_request(
    request: Request,
    extra_origins: frozenset[str],
) -> None:
    """Admit only this computer's own app page or a local client.

    This guard is not a login. ``local_request_identity`` is a fixed identity
    and CORS does not stop a cross-site POST that needs no preflight, so the
    key routes check: a loopback peer, a loopback Host and the app's own Origin.
    A request with no Origin header (a non-browser program such as curl on
    this computer) is admitted, because anything running as this user can
    already read the project .env file.
    """
    client_host = request.client.host if request.client else ""
    try:
        is_loopback_peer = ipaddress.ip_address(client_host).is_loopback
    except ValueError:
        is_loopback_peer = False
    if not is_loopback_peer:
        raise _forbidden("Provider keys can only be changed from this computer.")
    _require_loopback_host_and_own_origin(request, extra_origins)


async def _read_provider_request(request: Request, fields: str) -> dict[str, object]:
    """Parse a provider setup request by hand: FastAPI's 422 would echo the input back.

    ``fields`` names the expected text fields for the error message only.
    """
    return await _read_json_object(
        request,
        fields,
        max_bytes=_PROVIDER_KEY_BODY_MAX_BYTES,
        too_large={
            "code": "REQUEST_TOO_LARGE",
            "field": "api_key",
            "message": "The request is too large to hold an API key.",
        },
    )


async def _read_json_object(
    request: Request,
    fields: str,
    *,
    max_bytes: int,
    too_large: dict[str, str | None],
) -> dict[str, object]:
    """Read a JSON object body of at most ``max_bytes`` by hand, echoing nothing back.

    A JSON content type is required, so a cross-site page cannot send this
    without a preflight, which the Origin check refuses.
    """
    content_type = request.headers.get("content-type", "")
    if content_type.split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(
            status_code=415,
            detail={"code": "REQUEST_INVALID", "field": None, "message": "Send the request as JSON."},
        )
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > max_bytes:
            raise HTTPException(status_code=413, detail=too_large)
    try:
        payload = json.loads(bytes(body))
    except (ValueError, RecursionError):
        # RecursionError: a body of deeply nested arrays fits under the size cap.
        payload = None
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400,
            detail={
                "code": "REQUEST_INVALID",
                "field": None,
                "message": f"Send a JSON object with {fields}.",
            },
        )
    return payload


_PROVIDER_SETUP_STATUS_CODES = {
    "WEB_SETUP_UNAVAILABLE": 403,
    "KEY_READ_ONLY": 409,
    "KEYCHAIN_UNAVAILABLE": 409,
    "KEY_NOT_IN_FILE": 409,
    "SAVE_FAILED": 500,
    "MOVE_FAILED": 500,
}


def _provider_setup_http_error(error: ProviderSetupError) -> HTTPException:
    status_code = _PROVIDER_SETUP_STATUS_CODES.get(error.code, 400)
    return HTTPException(status_code=status_code, detail=error.as_detail())


def create_app(
    runtime: ReportAgentApiRuntime,
    *,
    provider_api_key: str,
    static_dir: Path | None = None,
    cors_origin_regex: str | None = None,
    upload_plug: UploadPlugSettings | None = None,
    provider_setup: ProviderSetupController | None = None,
    upload_plug_lease_key: UploadPlugLeaseKey | None = None,
) -> FastAPI:
    app = FastAPI(title="RePORT Agent API")
    attachment_limits = runtime.attachment_limits
    plug = upload_plug if upload_plug is not None else UploadPlugSettings.from_env()
    plug.validate()
    if plug.enabled:
        quiet_http_logs()
    upload_refusal = (
        _PLUG_UPLOAD_REFUSAL if plug.enabled else _UNCONFIGURED_UPLOAD_REFUSAL
    )

    app.add_middleware(
        AttachmentRequestBodyLimitMiddleware,
        max_bytes=(
            attachment_limits.max_message_bytes
            + _MULTIPART_OVERHEAD_BYTES
        ),
        refuse_uploads=plug.refuses_direct_uploads,
        refusal_detail=upload_refusal,
    )

    def provider_key_for_work(
        identity: RequestIdentity,
        thread_id: str,
    ) -> str:
        try:
            runtime.authorize_thread(identity, thread_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found",
            ) from exc
        return provider_api_key

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=cors_origin_regex or cors_allow_origin_regex(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    api = APIRouter(dependencies=[Depends(local_request_identity)])

    @api.get("/api/conversations", response_model=ConversationHistoryResponse)
    def list_conversations(
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> ConversationHistoryResponse:
        return ConversationHistoryResponse(
            items=[item.__dict__ for item in runtime.list_conversations(identity)]
        )

    @api.patch("/api/conversations/{thread_id}")
    def rename_conversation(
        thread_id: str,
        request: RenameConversationRequest,
        identity: RequestIdentity = Depends(local_request_identity),
    ):
        record = runtime.rename_conversation(identity, thread_id, request.title)
        if record is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return record

    @api.post("/api/conversations/{thread_id}/open")
    def open_conversation(
        thread_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ):
        record = runtime.open_conversation(identity, thread_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return record

    @api.post("/api/conversations/{thread_id}/archive")
    def archive_conversation(
        thread_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ):
        try:
            record = runtime.archive_conversation(identity, thread_id)
        except (
            ThreadAlreadyRunningError,
            ThreadAwaitingReviewError,
        ) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if record is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return record

    @api.post("/api/conversations/{thread_id}/restore")
    def restore_conversation(
        thread_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ):
        try:
            record = runtime.restore_conversation(identity, thread_id)
        except (
            ThreadAlreadyRunningError,
            ThreadAwaitingReviewError,
        ) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if record is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return record

    @api.delete("/api/conversations/{thread_id}", status_code=204)
    def delete_conversation(
        thread_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> Response:
        try:
            deleted = runtime.delete_conversation(identity, thread_id)
        except (ThreadAlreadyRunningError, ThreadAwaitingReviewError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return Response(status_code=204)

    @api.post("/api/threads")
    def create_thread(
        request: CreateThreadRequest | None = None,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> CreateThreadResponse:
        settings = {"model_name": request.model_name} if request and request.model_name else None
        try:
            return CreateThreadResponse(thread_id=runtime.create_thread(identity, settings))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/runtime")
    def runtime_info(
        _identity: RequestIdentity = Depends(local_request_identity),
    ) -> RuntimeInfo:
        return runtime.runtime_info()

    @api.get("/api/runtime/options")
    def runtime_options(
        _identity: RequestIdentity = Depends(local_request_identity),
    ) -> RuntimeOptions:
        return runtime.runtime_options()

    @api.get("/api/threads/{thread_id}/state")
    def get_thread_state(
        thread_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> ApiThreadState:
        try:
            return runtime.state(
                identity,
                thread_id,
                provider_api_key=provider_api_key,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc

    @api.post(
        "/api/threads/{thread_id}/attachments",
        response_model=AttachmentUploadResult,
    )
    async def stage_attachments(
        thread_id: str,
        http_request: Request,
        files: list[UploadFile] = File(...),
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> AttachmentUploadResult:
        try:
            runtime.authorize_thread(identity, thread_id)
            if plug.refuses_direct_uploads:
                raise HTTPException(status_code=409, detail=upload_refusal)
            declared_length = http_request.headers.get("content-length")
            try:
                content_length = (
                    int(declared_length)
                    if declared_length is not None
                    else None
                )
            except ValueError:
                content_length = None
            if (
                content_length is not None
                and content_length
                > attachment_limits.max_message_bytes + _MULTIPART_OVERHEAD_BYTES
            ):
                raise HTTPException(
                    status_code=413,
                    detail="Attachment request body is too large",
                )
            uploads = await _read_bounded_attachment_uploads(
                files,
                runtime.attachment_limits,
            )
            return runtime.stage_attachments(identity, thread_id, uploads)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        except AttachmentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/upload-plug")
    def upload_plug_info(
        _identity: RequestIdentity = Depends(local_request_identity),
    ) -> UploadPlugInfo | UploadPlugUnconfigured | None:
        if not plug.enabled:
            # Required but not configured: say so, so the UI shows that uploads are off.
            return UploadPlugUnconfigured() if plug.required else None
        limits = runtime.attachment_limits
        return UploadPlugInfo(
            origin=plug.origin,
            contract=UPLOAD_PLUG_CONTRACT,
            caps=UploadPlugCaps(
                max_files=limits.max_files_per_message,
                max_file_bytes=limits.max_bytes,
                max_total_bytes=limits.max_message_bytes,
                max_table_rows=limits.max_table_rows,
                max_table_columns=limits.max_table_columns,
                max_table_cells=limits.max_table_cells,
                max_data_files=limits.max_gate_data_files,
            ),
        )

    # The key lease (contract 6). These routes handle a model key, so they take the key
    # routes' guard: a loopback peer, a loopback Host and the app's own Origin.
    def lease_browser_only(request: Request) -> None:
        extra_origins = (
            provider_setup.extra_page_origins if provider_setup is not None else frozenset()
        )
        _require_local_browser_request(request, extra_origins)

    def lease_thread(identity: RequestIdentity, thread_id: object) -> str:
        if not plug.enabled:
            raise HTTPException(status_code=404, detail="No upload plug is configured")
        if not is_thread_id(thread_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        try:
            runtime.authorize_thread(identity, thread_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Conversation not found") from None
        return thread_id

    def resolve_lease_key(identity: RequestIdentity, thread_id: str) -> LeaseKey:
        if upload_plug_lease_key is None:
            raise UploadPlugError("LEASE_NO_KEY", LEASE_NO_KEY_MESSAGE)
        return upload_plug_lease_key(identity, thread_id)

    @api.post(
        "/api/upload-plug/lease",
        status_code=204,
        dependencies=[Depends(lease_browser_only)],
    )
    async def lease_upload_plug_key(
        request: Request,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> Response:
        """Lend the plug the key of this conversation's provider for one upload window.

        Answers 204 and nothing else on success: the key never reaches the browser.
        """
        if not plug.enabled:
            raise HTTPException(status_code=404, detail="No upload plug is configured")
        payload = await _read_json_object(
            request,
            "a thread_id text field",
            max_bytes=_LEASE_BODY_MAX_BYTES,
            too_large={
                "code": "REQUEST_TOO_LARGE",
                "field": "thread_id",
                "message": "The request is too large to hold a conversation id.",
            },
        )
        if set(payload) != {"thread_id"} or not isinstance(payload["thread_id"], str):
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "REQUEST_INVALID",
                    "field": None,
                    "message": "Send a JSON object with a thread_id text field.",
                },
            )
        thread_id = lease_thread(identity, payload["thread_id"])
        try:
            lease = await run_in_threadpool(resolve_lease_key, identity, thread_id)
            await run_in_threadpool(lease_upload_key, plug, thread_id, lease)
        except KeyError:
            raise HTTPException(status_code=404, detail="Conversation not found") from None
        except UploadPlugError as exc:
            status_code = 502 if exc.code == "PLUG_UNREACHABLE" else 422
            raise HTTPException(
                status_code=status_code,
                detail=f"{exc.code}: {exc.message}",
            ) from None
        return Response(status_code=204)

    @api.delete(
        "/api/upload-plug/lease/{thread_id}",
        status_code=204,
        dependencies=[Depends(lease_browser_only)],
    )
    def release_upload_plug_key(
        thread_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> Response:
        """Ask the plug to drop this conversation's lease: best effort, idempotent.

        The plug drops the key itself at Accept, cancel, refusal or expiry; this is the
        safety net for a window closed another way, so a plug error is logged, not raised.
        """
        lease_thread(identity, thread_id)
        try:
            release_upload_key(plug, thread_id)
        except UploadPlugError as exc:
            _LOGGER.info("The upload checker did not confirm a key lease release (%s).", exc.code)
        return Response(status_code=204)

    @api.post(
        "/api/threads/{thread_id}/plug-attachments",
        response_model=AttachmentUploadResult,
    )
    def stage_plug_attachments(
        thread_id: str,
        request: PlugAttachmentRequest,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> AttachmentUploadResult:
        if not plug.enabled:
            raise HTTPException(status_code=404, detail="No upload plug is configured")
        try:
            runtime.authorize_thread(identity, thread_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        limits = runtime.attachment_limits
        try:
            delivery = fetch_delivery(
                plug,
                request.handle,
                thread_id,
                max_files=limits.max_files_per_message,
                max_file_bytes=limits.max_bytes,
                max_total_bytes=limits.max_message_bytes,
                max_data_files=limits.max_gate_data_files,
            )
        except UploadPlugError as exc:
            status_code = 502 if exc.code == "PLUG_UNREACHABLE" else 422
            raise HTTPException(
                status_code=status_code,
                detail=f"{exc.code}: {exc.message}",
            ) from exc
        try:
            result = runtime.stage_attachments(
                identity,
                thread_id,
                delivery.files,
                deidentified=True,
                deidentification=delivery.summaries,
            )
        except AttachmentError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"PLUG_REJECTED: the app could not stage the prepared files ({exc.code})",
            ) from None
        if result.errors:
            # All or nothing: never leave part of a prepared upload staged.
            for attachment in result.attachments:
                try:
                    runtime.discard_staged_attachment(identity, thread_id, attachment.id)
                except (AttachmentError, KeyError):
                    # Unreferenced staged files expire with the staging TTL and
                    # their ids never reach the browser, so they cannot be sent.
                    pass
            # Codes only (fixed enums): the delivery is already spent, so say why it failed.
            codes = sorted(
                {
                    str(error["code"] if isinstance(error, dict) else error.code)
                    for error in result.errors
                }
            )
            raise HTTPException(
                status_code=422,
                detail=(
                    "PLUG_REJECTED: the app could not stage every prepared file "
                    f"({', '.join(codes)}); upload the ZIP again"
                ),
            )
        return result

    @api.post("/api/threads/{thread_id}/plug-attachments/archive")
    def download_passed_files(
        thread_id: str,
        request: PassedFilesRequest,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> Response:
        """The chosen staged files that passed the upload checker, as one ZIP. Only this
        conversation's files that the checker delivered and that are still staged."""
        if not plug.enabled:
            raise HTTPException(status_code=404, detail="No upload plug is configured")
        try:
            runtime.authorize_thread(identity, thread_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        try:
            content = runtime.plug_attachments_archive(identity, thread_id, request.attachment_ids)
        except AttachmentError as exc:  # a ValueError: caught first
            if exc.code == "ATTACHMENT_NOT_FOUND":
                raise HTTPException(status_code=404, detail="Passed files not found") from None
            if exc.code == "TOO_MANY_FILES":
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "PASSED_FILES_TOO_MANY: more files were chosen than one message may hold; "
                        "remove some of them and download again"
                    ),
                ) from None
            if exc.code == "MESSAGE_ATTACHMENTS_TOO_LARGE":
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "PASSED_FILES_TOO_LARGE: the chosen files are larger than one message may hold; "
                        "remove some of them and download again"
                    ),
                ) from None
            if exc.code == "NAME_CLASH":
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "PASSED_FILES_NAME_CLASH: two of these files have the same name; "
                        "remove one of them and download again"
                    ),
                ) from None
            raise HTTPException(
                status_code=409,
                detail="PASSED_FILES_UNREADABLE: a passed file failed its check; upload the study ZIP again",
            ) from None
        except (KeyError, ValueError):  # an id that is not a staged checker file here; an unsafe thread id
            raise HTTPException(status_code=404, detail="Passed files not found") from None
        return Response(
            content=content,
            media_type="application/zip",
            headers={
                "Content-Disposition": _content_disposition("attachment", "passed_files.zip"),
                "Cache-Control": "no-store",
            },
        )

    @api.get("/api/threads/{thread_id}/plug-attachments/{attachment_id}/download")
    def download_passed_file(
        thread_id: str,
        attachment_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> Response:
        """One staged file that passed the upload checker, under its staged name."""
        if not plug.enabled:
            raise HTTPException(status_code=404, detail="No upload plug is configured")
        try:
            runtime.authorize_thread(identity, thread_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        try:
            name, content = runtime.plug_attachment_file(identity, thread_id, attachment_id)
        except AttachmentError as exc:
            if exc.code == "ATTACHMENT_NOT_FOUND":
                raise HTTPException(status_code=404, detail="Passed file not found") from None
            raise HTTPException(
                status_code=409,
                detail="PASSED_FILES_UNREADABLE: a passed file failed its check; upload the study ZIP again",
            ) from None
        except (KeyError, ValueError):  # not a staged checker file here; an unsafe id
            raise HTTPException(status_code=404, detail="Passed file not found") from None
        return Response(
            content=content,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": _content_disposition("attachment", name),
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @api.delete(
        "/api/threads/{thread_id}/attachments/{attachment_id}",
        status_code=204,
    )
    def discard_staged_attachment(
        thread_id: str,
        attachment_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> Response:
        try:
            runtime.discard_staged_attachment(identity, thread_id, attachment_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        except AttachmentError as exc:
            status_code = 404 if exc.code == "ATTACHMENT_NOT_FOUND" else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        return Response(status_code=204)

    @api.get("/api/threads/{thread_id}/attachments/{attachment_id}")
    def get_conversation_attachment(
        thread_id: str,
        attachment_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> Response:
        try:
            artifact = runtime.conversation_attachment_bytes(
                identity,
                thread_id,
                attachment_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Attachment not found") from exc
        return Response(
            content=artifact.content,
            media_type=artifact.mime,
            headers={
                "Content-Disposition": _content_disposition(
                    "inline",
                    artifact.filename,
                ),
            },
        )

    @api.get(
        "/api/threads/{thread_id}/datasets/{dataset_id}/preview",
        response_model=DatasetPreview,
    )
    def dataset_preview(
        thread_id: str,
        dataset_id: str,
        limit: int = 100,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> DatasetPreview:
        try:
            return runtime.dataset_preview(identity, thread_id, dataset_id, limit=limit)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Dataset not found") from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail="Dataset file not found",
            ) from exc

    @api.get(
        "/api/threads/{thread_id}/datasets/{dataset_id}/schema",
        response_model=DatasetSchemaResponse,
    )
    def dataset_schema(
        thread_id: str,
        dataset_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> DatasetSchemaResponse:
        try:
            return runtime.dataset_schema(identity, thread_id, dataset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Dataset not found") from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail="Dataset file not found",
            ) from exc

    @api.get(
        "/api/threads/{thread_id}/datasets/{dataset_id}/provenance",
        response_model=DatasetProvenance,
    )
    def dataset_provenance(
        thread_id: str,
        dataset_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> DatasetProvenance:
        try:
            return runtime.dataset_provenance(identity, thread_id, dataset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Dataset not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @api.get(
        "/api/threads/{thread_id}/analysis-runs/{analysis_id}",
        response_model=CompletedAnalysisResult,
    )
    def analysis_result(
        thread_id: str,
        analysis_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> CompletedAnalysisResult:
        try:
            return runtime.analysis_result(identity, thread_id, analysis_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Analysis result not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @api.get("/api/threads/{thread_id}/datasets/{dataset_id}/download")
    def dataset_download(
        thread_id: str,
        dataset_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> Response:
        try:
            content = runtime.dataset_csv_bytes(identity, thread_id, dataset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Dataset not found") from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail="Dataset file not found",
            ) from exc
        return Response(
            content=content,
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{dataset_id}.csv"',
            },
        )

    @api.get("/api/threads/{thread_id}/artifacts/{artifact_id}")
    def file_artifact(
        thread_id: str,
        artifact_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> Response:
        try:
            artifact = runtime.file_artifact_bytes(identity, thread_id, artifact_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Artifact not found") from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail="Artifact file not found",
            ) from exc
        return Response(
            content=artifact.content,
            media_type=artifact.mime,
            headers={
                "Content-Disposition": _content_disposition(
                    "inline",
                    artifact.filename,
                ),
            },
        )

    @api.get(
        "/api/threads/{thread_id}/artifacts/{artifact_id}/table-preview",
        response_model=TablePreview,
    )
    def table_preview(
        thread_id: str,
        artifact_id: str,
        limit: int = 100,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> TablePreview:
        try:
            return runtime.table_preview(identity, thread_id, artifact_id, limit=limit)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Table artifact not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/threads/{thread_id}/messages")
    def submit_message(
        thread_id: str,
        request: SubmitMessageRequest,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> ApiThreadState:
        provider_key = provider_key_for_work(identity, thread_id)
        try:
            runtime.submit_message(
                identity,
                thread_id,
                request.text,
                request.attachment_ids,
                request.model_name,
                provider_api_key=provider_key,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        except (
            ThreadAlreadyRunningError,
            ThreadAwaitingReviewError,
            ModelReplacementRequiredError,
        ) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except AttachmentError as exc:
            status_code = 404 if exc.code == "ATTACHMENT_NOT_FOUND" else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return runtime.state(identity, thread_id)

    @api.post("/api/threads/{thread_id}/cancel")
    def cancel_run(
        thread_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> ApiThreadState:
        try:
            cancel_run_parameters = inspect.signature(runtime.cancel_run).parameters
            if len(cancel_run_parameters) == 1:
                return runtime.cancel_run(thread_id)
            return runtime.cancel_run(identity, thread_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        except CancellationRestoreError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "CANCELLATION_RESTORE_FAILED",
                    "message": str(exc),
                },
            ) from exc

    @api.post("/api/threads/{thread_id}/interrupts/{interrupt_id}/resume")
    def resume_interrupt(
        thread_id: str,
        interrupt_id: str,
        request: ResumeInterruptRequest,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> ApiThreadState:
        provider_key = provider_key_for_work(identity, thread_id)
        try:
            runtime.resume_interrupt(
                identity,
                thread_id,
                interrupt_id,
                request.model_dump(exclude_defaults=True),
                provider_api_key=provider_key,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        except (ThreadAlreadyRunningError, ModelReplacementRequiredError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InvalidInterruptDecisionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StaleInterruptError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return runtime.state(identity, thread_id)

    @api.post("/api/threads/{thread_id}/reset")
    def reset_thread(
        thread_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> ResetThreadResponse:
        try:
            return ResetThreadResponse(thread_id=runtime.reset(identity, thread_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc

    @api.get("/api/threads/{thread_id}/export")
    def export_thread(
        thread_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> Response:
        try:
            content = json.dumps(runtime.export_thread(identity, thread_id), indent=2).encode("utf-8")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        return Response(
            content=content,
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{thread_id}-thread.json"',
            },
        )

    @api.get("/api/threads/{thread_id}/export.zip")
    def export_thread_archive(
        thread_id: str,
        identity: RequestIdentity = Depends(local_request_identity),
    ) -> Response:
        try:
            content = runtime.export_thread_archive(identity, thread_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc
        return Response(
            content=content,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{thread_id}-thread.zip"',
            },
        )

    if provider_setup is not None:
        _add_provider_setup_routes(api, provider_setup)
    app.include_router(api)
    _mount_static_frontend(app, static_dir)

    return app


def _add_provider_setup_routes(
    api: APIRouter,
    provider_setup: ProviderSetupController,
) -> None:
    def local_browser_only(request: Request) -> None:
        _require_local_browser_request(request, provider_setup.extra_page_origins)

    def own_page_only(request: Request) -> None:
        _require_loopback_host_and_own_origin(request, provider_setup.extra_page_origins)

    guarded = [Depends(local_browser_only)]

    # The status route holds no key material (saved or not, working or not,
    # region). It gets the Host and Origin checks, so a DNS-rebinding page is
    # refused, but not the loopback-peer check: inside a container the page
    # loads through the published port, so the peer is the bridge address
    # while the Host is still 127.0.0.1 or localhost.
    @api.get("/api/providers/status", dependencies=[Depends(own_page_only)])
    def provider_status() -> dict[str, Any]:
        return provider_setup.status()

    async def run_setup(change: Callable[..., dict[str, Any]], *args: object) -> dict[str, Any]:
        # Verification is a network call: keep it off the event loop.
        try:
            return await run_in_threadpool(change, *args)
        except ProviderSetupError as error:
            raise _provider_setup_http_error(error) from None

    @api.post("/api/providers/bedrock", dependencies=guarded)
    async def save_bedrock_key(request: Request) -> dict[str, Any]:
        payload = await _read_provider_request(request, "api_key and region text fields")
        return await run_setup(provider_setup.save_bedrock, payload.get("api_key"), payload.get("region"))

    @api.delete("/api/providers/bedrock", dependencies=guarded)
    async def remove_bedrock_key() -> dict[str, Any]:
        return await run_setup(provider_setup.remove_bedrock)

    # Compatible endpoints: only an id from config/custom_models.json is
    # accepted; the controller checks it against the registered list.
    @api.post("/api/providers/compatible/enable", dependencies=guarded)
    async def enable_compatible_endpoint(request: Request) -> dict[str, Any]:
        payload = await _read_provider_request(request, "an endpoint_id text field")
        return await run_setup(provider_setup.enable_endpoint, payload.get("endpoint_id"))

    @api.post("/api/providers/compatible/disable", dependencies=guarded)
    async def disable_compatible_endpoint(request: Request) -> dict[str, Any]:
        payload = await _read_provider_request(request, "an endpoint_id text field")
        return await run_setup(provider_setup.disable_endpoint, payload.get("endpoint_id"))

    # One fixed route pair per key provider, never a path parameter, so no
    # other name can reach the controller.
    for provider in KEY_PROVIDERS:
        _add_key_provider_routes(api, provider, guarded, run_setup, provider_setup)
    for provider in (*KEY_PROVIDERS, "bedrock"):
        _add_move_to_keychain_route(api, provider, guarded, run_setup, provider_setup)


def _add_key_provider_routes(
    api: APIRouter,
    provider: str,
    guarded: list[Any],
    run_setup: Callable[..., Any],
    provider_setup: ProviderSetupController,
) -> None:
    async def save_key(request: Request) -> dict[str, Any]:
        payload = await _read_provider_request(request, "an api_key text field")
        return await run_setup(provider_setup.save_key, provider, payload.get("api_key"))

    async def remove_key() -> dict[str, Any]:
        return await run_setup(provider_setup.remove_key, provider)

    path = f"/api/providers/{provider}"
    api.add_api_route(path, save_key, methods=["POST"], dependencies=guarded, name=f"save_{provider}_key")
    api.add_api_route(path, remove_key, methods=["DELETE"], dependencies=guarded, name=f"remove_{provider}_key")


def _add_move_to_keychain_route(
    api: APIRouter,
    provider: str,
    guarded: list[Any],
    run_setup: Callable[..., Any],
    provider_setup: ProviderSetupController,
) -> None:
    # The body carries nothing, but it must still be JSON: a cross-site page
    # cannot send that without a preflight, which the Origin check refuses.
    async def move_to_keychain(request: Request) -> dict[str, Any]:
        await _read_provider_request(request, "nothing in it")
        return await run_setup(provider_setup.move_to_keychain, provider)

    api.add_api_route(
        f"/api/providers/{provider}/move-to-keychain",
        move_to_keychain,
        methods=["POST"],
        dependencies=guarded,
        name=f"move_{provider}_key_to_keychain",
    )


def _mount_static_frontend(app: FastAPI, static_dir: str | Path | None) -> None:
    if static_dir is None:
        return

    root = Path(static_dir)
    index_path = root / "index.html"
    if not index_path.exists():
        return

    assets_path = root / "assets"
    if assets_path.exists():
        app.mount(
            "/assets",
            StaticFiles(directory=assets_path),
            name="frontend-assets",
        )

    @app.get("/", include_in_schema=False)
    def frontend_index() -> FileResponse:
        return FileResponse(index_path)

    @app.get("/{frontend_path:path}", include_in_schema=False)
    def frontend_route(frontend_path: str) -> FileResponse:
        if frontend_path == "api" or frontend_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not Found")
        return FileResponse(index_path)

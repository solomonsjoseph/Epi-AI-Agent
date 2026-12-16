"""Upload plug switch tests.

Baseline section: the plain attachments route behaves as before when no upload
plug is configured. These tests run against a fake runtime so they need no
model provider, database or network.
"""

from __future__ import annotations

import hashlib
import io
import json
import warnings
import zipfile
from dataclasses import dataclass, field

import httpx
import pytest
from fastapi.testclient import TestClient

from api.schemas import (
    AttachmentManifestSummary,
    AttachmentUploadResult,
    RuntimeInfo,
)
from api.server import create_app
from utils.attachment_artifacts import AttachmentLimits
from utils.upload_plug import UploadPlugSettings

THREAD_ID = "thread-1"
# A conversation id as the app makes them (uuid4 hex): the only kind a key lease accepts.
LEASE_THREAD = "0123456789abcdef" * 2


@dataclass
class FakeRuntime:
    attachment_limits: AttachmentLimits = field(default_factory=AttachmentLimits)
    staged: list[tuple[str, list[tuple[str, str, bytes]]]] = field(
        default_factory=list
    )
    deidentified: list[bool] = field(default_factory=list)
    deidentification: list[dict | None] = field(default_factory=list)

    def authorize_thread(self, identity, thread_id: str) -> None:
        if thread_id not in {THREAD_ID, LEASE_THREAD}:
            raise KeyError(thread_id)

    def runtime_info(self) -> RuntimeInfo:
        return RuntimeInfo(model_name="fake-model")

    def stage_attachments(
        self, identity, thread_id, uploads, *, deidentified=False, deidentification=None
    ):
        self.staged.append((thread_id, list(uploads)))
        self.deidentified.append(deidentified)
        self.deidentification.append(deidentification)
        return AttachmentUploadResult(
            attachments=[
                AttachmentManifestSummary.model_validate(
                    _summary(index, name, content, deidentified)
                )
                for index, (name, _mime, content) in enumerate(uploads)
            ]
        )


def _summary(index: int, name: str, content: bytes, deidentified: bool = False) -> dict:
    fields = AttachmentManifestSummary.model_fields
    values = {
        "id": f"attachment-{index:032x}",
        "filename": name,
        "kind": "table",
        "mime": "text/csv",
        "byte_size": len(content),
        "status": "staged",
        "deidentified": deidentified,
    }
    return {key: value for key, value in values.items() if key in fields}


@pytest.fixture
def runtime() -> FakeRuntime:
    return FakeRuntime()


@pytest.fixture
def client(runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.delenv("REPORT_AGENT_UPLOAD_PLUG_URL", raising=False)
    monkeypatch.delenv("REPORT_AGENT_UPLOAD_PLUG_SECRET", raising=False)
    monkeypatch.delenv("REPORT_AGENT_UPLOAD_PLUG_REQUIRED", raising=False)
    return TestClient(create_app(runtime, provider_api_key="unused"))


def test_baseline_plain_upload_stages_files(
    client: TestClient, runtime: FakeRuntime
) -> None:
    response = client.post(
        f"/api/threads/{THREAD_ID}/attachments",
        files=[("files", ("study.csv", b"a,b\n1,2\n", "text/csv"))],
    )
    assert response.status_code == 200
    body = response.json()
    assert [item["filename"] for item in body["attachments"]] == ["study.csv"]
    assert runtime.staged == [
        (THREAD_ID, [("study.csv", "text/csv", b"a,b\n1,2\n")])
    ]


def test_baseline_unknown_thread_is_404(client: TestClient) -> None:
    response = client.post(
        "/api/threads/other/attachments",
        files=[("files", ("study.csv", b"a\n", "text/csv"))],
    )
    assert response.status_code == 404


def test_baseline_too_many_files_is_400(client: TestClient) -> None:
    files = [
        ("files", (f"f{i}.csv", b"a\n", "text/csv")) for i in range(11)
    ]
    response = client.post(f"/api/threads/{THREAD_ID}/attachments", files=files)
    assert response.status_code == 400


def test_baseline_runtime_info_shape(client: TestClient) -> None:
    response = client.get("/api/runtime")
    assert response.status_code == 200
    assert response.json()["model_name"] == "fake-model"


# --- Plug on -----------------------------------------------------------------


PLUG_URL = "http://127.0.0.1:8090"
SECRET = "s" * 40
HANDLE = "h" * 32

# Synthetic study files only. Repetitive rows keep DEFLATE well under the raw
# size, so a fixture with one broken rule still fits the archive size bound and
# is refused by the unzip checks, not before the fetch.
DATASET = b"id,year,visit\n" + b"".join(
    b"S%03d,2020,%d\n" % (row, row % 3) for row in range(200)
)
DICTIONARY = json.dumps(
    {"variables": [{"name": "year", "label": "Year of visit"}] * 40}
).encode()
# A PDF form arrives as a PDF (the checker rewrites only its author fields). Staging needs only
# its signature.
FORM_PDF = b"%PDF-1.4\n% synthetic blank form\n" + b"0" * 64 + b"\n%%EOF\n"
# Since contract 4 the researcher's own file names are kept (spaces, parentheses and all).
DATASET_PATH = "dataset/Riverbend Heart (v2)_DATA.csv"
DATASET_NAME = "Riverbend Heart (v2)_DATA.csv"
# What the record names the same file by: its path in the uploaded ZIP.
UPLOADED_DATASET_PATH = "data/Riverbend Heart (v2)_DATA.CSV"
MEMBERS = [
    (DATASET_PATH, "text/csv", DATASET),
    ("dictionary/Data Dictionary.json", "application/json", DICTIONARY),
    ("forms/baseline_crf_blank.pdf", "application/pdf", FORM_PDF),
]
STAGED_NAMES = [DATASET_NAME, "Data Dictionary.json", "baseline_crf_blank.pdf"]
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def _zip(entries, *, method=zipfile.ZIP_DEFLATED) -> bytes:
    """Build a ZIP in memory from ``(name, content)`` or ``(name, content, method)``."""
    buffer = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # duplicate-name fixtures warn on write
        with zipfile.ZipFile(buffer, "w") as bundle:
            for name, content, *rest in entries:
                info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
                info.compress_type = rest[0] if rest else method
                bundle.writestr(info, content)
    return buffer.getvalue()


RECORD_PATH = "record/columns.json"


def _column(file: str, header: str, action: str = "keep", written: str = "unchanged", **override) -> dict:
    """One record column, as the checker writes it (header and fixed words only)."""
    return {
        "action": action,
        "cells_changed": 0 if action == "keep" else 200,
        "file": file,
        "header": header,
        "note": "",
        "reason": "model_choice",
        "sheet": 0,
        "source": "model",
        "written": written,
        **override,
    }


def _risk(file: str, **override) -> dict:
    return {
        "classes": 3,
        "columns": ["visit"],
        "file": file,
        "rows": 200,
        "sheet": 0,
        "small_rows": 0,
        "unique_rows": 0,
        "with_dates": False,
        **override,
    }


def _uploaded(path: str) -> str:
    # the record names each dataset by its path in the uploaded ZIP: here a "data" folder
    return UPLOADED_DATASET_PATH if path == DATASET_PATH else path


def _record_body(members=MEMBERS, **override) -> dict:
    """The checker's per-column record for ``members`` (since contract 4)."""
    columns: list[dict] = []
    risk: list[dict] = []
    for path, _mime, _content in members:
        if path.startswith("dataset/"):
            file = _uploaded(path)
            columns += [
                _column(
                    file,
                    "id",
                    "participant_id",
                    "a random study code per participant",
                    reason="header_participant_id",
                    source="header",
                ),
                _column(file, "year"),
                _column(file, "visit"),
            ]
            risk.append(_risk(file))
    return {
        "columns": columns,
        "contract": "6",
        "gate": "0.44.0",
        "method": "safe_harbor",
        "model": "test-model",
        "not_sent": ["README.txt"],
        "prompt_version": "2026-11-25.1",
        "request_sha256": "ab" * 32,
        "risk": risk,
        "statement": "Columns were changed as listed, following the HIPAA Safe Harbor identifier list.",
        "unchanged_files": [path for path, _m, _c in members if not path.startswith("dataset/")],
        **override,
    }


def _encode(body) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("ascii")


def _record(members=MEMBERS, **override) -> bytes:
    return _encode(_record_body(members, **override))


def _member_zip(members=MEMBERS, *, method=zipfile.ZIP_DEFLATED, record: bytes | None = None) -> bytes:
    record = _record(members) if record is None else record
    return _zip([(path, content) for path, _mime, content in members] + [(RECORD_PATH, record)], method=method)


def _size_bound(members, record: bytes | None = None) -> int:
    """v1_design 15.2: sum(sizes) + 22 + sum(76 + 2 * len(path)), the record counted as an entry."""
    record = _record(members) if record is None else record
    entries = [(path, content) for path, _mime, content in members] + [(RECORD_PATH, record)]
    return sum(len(content) for _path, content in entries) + 22 + sum(76 + 2 * len(path) for path, _c in entries)


def _manifest(members=MEMBERS, archive: bytes | None = None, contract="6", record: bytes | None = None) -> dict:
    record = _record(members) if record is None else record
    archive = _member_zip(members, record=record) if archive is None else archive
    return {
        "contract": contract,
        "archive": {
            "size": len(archive),
            "sha256": hashlib.sha256(archive).hexdigest(),
        },
        "members": [
            {
                "path": path,
                "mime": mime,
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
            for path, mime, content in members
        ],
        "record": {
            "path": RECORD_PATH,
            "mime": "application/json",
            "size": len(record),
            "sha256": hashlib.sha256(record).hexdigest(),
        },
    }


def _patch_first_entry(
    archive: bytes, local_at: int, central_at: int | None, value: bytes
) -> bytes:
    """Overwrite bytes of the first entry in its local header and, unless None, its central entry."""
    data = bytearray(archive)
    data[local_at : local_at + len(value)] = value
    if central_at is not None:
        central = int.from_bytes(data[-6:-2], "little")  # end record: central directory offset
        data[central + central_at : central + central_at + len(value)] = value
    return bytes(data)


class FakePlug:
    """A contract-6 plug: the manifest at the delivery URL, the ZIP at ``/archive``."""

    def __init__(
        self,
        members=MEMBERS,
        *,
        archive: bytes | None = None,
        manifest: dict | None = None,
        status: int = 200,
        archive_status: int = 200,
        body: bytes = b"",
    ):
        self.archive = _member_zip(members) if archive is None else archive
        self.manifest = manifest if manifest is not None else _manifest(members, self.archive)
        self.status = status
        self.archive_status = archive_status
        self.body = body
        self.requests: list[httpx.Request] = []

    @property
    def archive_requested(self) -> bool:
        return any(r.url.path.endswith("/archive") for r in self.requests)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.headers.get("authorization") != f"Bearer {SECRET}":
            return httpx.Response(401)
        if request.url.params.get("thread_id") != THREAD_ID:
            return httpx.Response(404)
        if self.status != 200:
            return httpx.Response(self.status, content=self.body)
        path = request.url.path
        base = f"/v1/deliveries/{HANDLE}"
        if path == base:
            return httpx.Response(200, content=json.dumps(self.manifest).encode())
        if path == base + "/archive":
            if self.archive_status != 200:
                return httpx.Response(self.archive_status, content=self.body)
            return httpx.Response(200, content=self.archive)
        return httpx.Response(404)


def _plug_client(runtime: FakeRuntime, plug: FakePlug) -> TestClient:
    settings = UploadPlugSettings(
        url=PLUG_URL, secret=SECRET, transport=httpx.MockTransport(plug)
    )
    return TestClient(
        create_app(runtime, provider_api_key="unused", upload_plug=settings)
    )


def _pull(client: TestClient, handle: str = HANDLE, thread: str = THREAD_ID):
    return client.post(
        f"/api/threads/{thread}/plug-attachments", json={"handle": handle}
    )


def _download(client: TestClient, thread: str = THREAD_ID):
    ids = ["attachment-" + "0" * 32]
    return client.post(f"/api/threads/{thread}/plug-attachments/archive", json={"attachment_ids": ids})


def test_plug_off_hides_plug_routes(client: TestClient) -> None:
    assert client.get("/api/upload-plug").json() is None
    assert _pull(client).status_code == 404
    assert _download(client).status_code == 404


def test_plug_on_reports_origin_only() -> None:
    client = _plug_client(FakeRuntime(), FakePlug())
    limits = AttachmentLimits()
    assert client.get("/api/upload-plug").json() == {
        "origin": PLUG_URL,
        "contract": "6",
        "caps": {
            "max_files": limits.max_files_per_message,
            "max_file_bytes": limits.max_bytes,
            "max_total_bytes": limits.max_message_bytes,
            "max_table_rows": limits.max_table_rows,
            "max_table_columns": limits.max_table_columns,
            "max_table_cells": limits.max_table_cells,
            "max_data_files": limits.max_gate_data_files,
        },
    }


def test_plug_caps_follow_the_configured_limits() -> None:
    runtime = FakeRuntime(attachment_limits=AttachmentLimits(max_files_per_message=3))
    caps = _plug_client(runtime, FakePlug()).get("/api/upload-plug").json()["caps"]
    assert caps["max_files"] == 3


def test_plug_on_refuses_plain_upload() -> None:
    runtime = FakeRuntime()
    client = _plug_client(runtime, FakePlug())
    response = client.post(
        f"/api/threads/{THREAD_ID}/attachments",
        files=[("files", ("raw.csv", b"name\nJane\n", "text/csv"))],
    )
    assert response.status_code == 409
    assert response.json()["detail"].startswith("UPLOAD_PLUG_REQUIRED")
    assert runtime.staged == []


def test_plug_pull_unzips_and_stages_members_under_their_uploaded_names() -> None:
    runtime = FakeRuntime()
    plug = FakePlug()
    response = _pull(_plug_client(runtime, plug))
    assert response.status_code == 200
    assert [a["filename"] for a in response.json()["attachments"]] == STAGED_NAMES
    assert runtime.staged == [
        (
            THREAD_ID,
            [
                (DATASET_NAME, "text/csv", DATASET),
                ("Data Dictionary.json", "application/json", DICTIONARY),
                ("baseline_crf_blank.pdf", "application/pdf", FORM_PDF),
            ],
        )
    ]
    # Since contract 4: the manifest, then the one archive; never the per-file route.
    assert [r.url.path for r in plug.requests] == [
        f"/v1/deliveries/{HANDLE}",
        f"/v1/deliveries/{HANDLE}/archive",
    ]
    assert all(r.headers["x-gate-contract"] == "6" for r in plug.requests)
    assert all(r.url.params["thread_id"] == THREAD_ID for r in plug.requests)


def test_plug_pull_stages_files_flagged_deidentified() -> None:
    runtime = FakeRuntime()
    response = _pull(_plug_client(runtime, FakePlug()))
    assert response.status_code == 200
    assert runtime.deidentified == [True]
    assert [a["deidentified"] for a in response.json()["attachments"]] == [True, True, True]


def test_plug_pull_passes_each_dataset_its_record_summary() -> None:
    runtime = FakeRuntime()
    assert _pull(_plug_client(runtime, FakePlug())).status_code == 200
    # Keyed by staged file name; only dataset files have one.
    assert runtime.deidentification == [
        {
            DATASET_NAME: {
                "method": "safe_harbor",
                "kept_columns": 2,
                "changed_columns": [
                    {
                        "header": "id",
                        "action": "participant_id",
                        "written": "a random study code per participant",
                    }
                ],
                "risk": [
                    {
                        "classes": 3,
                        "columns": ["visit"],
                        "rows": 200,
                        "sheet": 0,
                        "small_rows": 0,
                        "unique_rows": 0,
                        "with_dates": False,
                    }
                ],
            }
        }
    ]


def test_plain_upload_is_never_flagged_even_if_the_form_asks(
    client: TestClient, runtime: FakeRuntime
) -> None:
    # The multipart route has no such field; an extra form field changes nothing.
    response = client.post(
        f"/api/threads/{THREAD_ID}/attachments",
        files=[("files", ("study.csv", b"a,b\n1,2\n", "text/csv"))],
        data={"deidentified": "true", "deidentification": json.dumps({"method": "safe_harbor"})},
    )
    assert response.status_code == 200
    assert runtime.deidentified == [False]
    assert runtime.deidentification == [None]
    assert response.json()["attachments"][0]["deidentified"] is False


@pytest.mark.parametrize(
    "extra",
    [
        {"deidentified": True},
        {"record": {"contract": "6", "columns": []}},
        {"deidentification": {"method": "safe_harbor", "kept_columns": 0, "changed_columns": []}},
    ],
)
def test_plug_request_refuses_client_supplied_fields(extra: dict) -> None:
    runtime = FakeRuntime()
    plug = FakePlug()
    response = _plug_client(runtime, plug).post(
        f"/api/threads/{THREAD_ID}/plug-attachments",
        json={"handle": HANDLE, **extra},
    )
    assert response.status_code == 422
    assert plug.requests == []
    assert runtime.staged == []


@pytest.mark.parametrize("field_name", ["deidentified", "record", "deidentification"])
def test_message_request_refuses_client_supplied_fields(client: TestClient, field_name: str) -> None:
    response = client.post(
        f"/api/threads/{THREAD_ID}/messages",
        json={"text": "hello", "attachment_ids": [], field_name: True},
    )
    assert response.status_code == 422
    assert field_name in json.dumps(response.json())


def test_plug_pull_accepts_a_stored_archive_at_the_size_bound() -> None:
    archive = _member_zip(method=zipfile.ZIP_STORED)
    assert len(archive) == _size_bound(MEMBERS)
    runtime = FakeRuntime()
    response = _pull(_plug_client(runtime, FakePlug(archive=archive)))
    assert response.status_code == 200
    assert [name for name, _mime, _content in runtime.staged[0][1]] == STAGED_NAMES


def test_plug_pull_stages_in_manifest_order_whatever_the_archive_order() -> None:
    runtime = FakeRuntime()
    archive = _member_zip(list(reversed(MEMBERS)), record=_record(MEMBERS))
    response = _pull(_plug_client(runtime, FakePlug(archive=archive)))
    assert response.status_code == 200
    assert [name for name, _mime, _content in runtime.staged[0][1]] == STAGED_NAMES


@pytest.mark.parametrize(
    "handle", ["short", "../" + "a" * 30, "a" * 200, "a b" + "c" * 20]
)
def test_plug_bad_handle_never_calls_plug(handle: str) -> None:
    plug = FakePlug()
    response = _pull(_plug_client(FakeRuntime(), plug), handle=handle)
    assert response.status_code == 422
    assert plug.requests == []


def test_plug_unknown_thread_is_404() -> None:
    plug = FakePlug()
    assert _pull(_plug_client(FakeRuntime(), plug), thread="other").status_code == 404
    assert plug.requests == []
    # the passed-files download: ownership is checked before any file is looked up
    response = _download(_plug_client(FakeRuntime(), plug), thread="other")
    assert (response.status_code, response.json()["detail"]) == (404, "Conversation not found")


def _refused(plug: FakePlug, runtime: FakeRuntime | None = None) -> str:
    """Pull, require a 422 with nothing staged, and return the detail."""
    runtime = runtime or FakeRuntime()
    response = _pull(_plug_client(runtime, plug))
    assert response.status_code == 422
    assert runtime.staged == []
    return response.json()["detail"]


# Manifest refusals: refused before the archive is fetched, so the delivery is not spent.


def _with_paths(*paths: object) -> dict:
    manifest = _manifest()
    manifest["members"] = [
        {**manifest["members"][0], "path": path} for path in paths
    ]
    return manifest


@pytest.mark.parametrize(
    "path",
    [
        "data/visits.csv",
        "form/visits.pdf",
        "Dataset/visits.csv",
        "record/columns.json",
        "report/report.json",
        "dataset/.visits.csv",
        "dataset/ visits.csv",
        "dataset/-visits.csv",
        "dataset/visits.CSV",
        "dataset/visits.xls",
        "dataset/visits.png",
        "dataset/visits.zip",
        "dataset/visits",
        "dataset/visits.csv ",
        "dataset/visits.csv\n",
        "dataset/vis\tits.csv",
        "dataset/caf\u00e9.csv",
        "dataset/" + "a" * 201 + ".csv",
        "dataset/visits.csv/",
        "visits.csv",
        "study/dataset/visits.csv",
        "/dataset/visits.csv",
        "dataset/../visits.csv",
        "dataset\\visits.csv",
        "dataset/sub\\visits.csv",
        "dataset//visits.csv",
        # a colon names a drive or a stream on Windows; such a file could stage but never download
        "dataset/a:b.csv",
        "dataset/C:visits.csv",
        "",
        5,
        None,
    ],
)
def test_plug_bad_path_is_refused_before_fetch(path: object) -> None:
    plug = FakePlug(manifest=_with_paths(path))
    assert _refused(plug).startswith("PLUG_REJECTED")
    assert not plug.archive_requested


@pytest.mark.parametrize(
    "path, mime",
    [
        ("dataset/Riverbend Heart (v2)_DATA.csv", "text/csv"),
        ("dataset/(draft) visits [v3] ~final.tsv", "text/tab-separated-values"),
        ("dataset/" + "a" * 200 + ".xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ("forms/Baseline CRF, blank.pdf", "application/pdf"),
        ("dictionary/Data Dictionary 2025-02-10.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("metadata/README.md", "text/markdown"),
        ("metadata/study.xml", "application/xml"),
        ("metadata/notes.txt", "text/plain"),
    ],
)
def test_plug_uploaded_file_names_are_staged_as_they_are(path: str, mime: str) -> None:
    content = DATASET if path.startswith("dataset/") else b"synthetic content\n"
    members = [(path, mime, content)]
    if not path.startswith("dataset/"):
        members = [MEMBERS[0], *members]
    runtime = FakeRuntime()
    response = _pull(_plug_client(runtime, FakePlug(members)))
    assert response.status_code == 200, response.text
    assert [name for name, _mime, _content in runtime.staged[0][1]][-1] == path.split("/", 1)[1]


def test_plug_duplicate_path_is_refused_before_fetch() -> None:
    plug = FakePlug(manifest=_with_paths(DATASET_PATH, DATASET_PATH))
    assert _refused(plug).startswith("PLUG_REJECTED")
    assert not plug.archive_requested


@pytest.mark.parametrize(
    "paths",
    [
        ("dataset/visits.csv", "dataset/VISITS.csv"),
        # unique ignoring case across the whole delivery, not only within a folder
        ("dataset/visits.csv", "metadata/Visits.csv"),
    ],
)
def test_plug_names_equal_ignoring_case_are_refused_before_fetch(paths) -> None:
    plug = FakePlug(manifest=_with_paths(*paths))
    assert _refused(plug).startswith("PLUG_REJECTED")
    assert not plug.archive_requested


def test_plug_basename_check_ignores_case() -> None:
    # The path pattern allows upper case; the name check still holds on its own.
    from utils.upload_plug import UploadPlugError, _unique_names

    _unique_names(["visits.csv", "visits_2.csv"])
    with pytest.raises(UploadPlugError) as caught:
        _unique_names(["Visits.csv", "VISITS.csv"])
    assert caught.value.code == "PLUG_REJECTED"


def _many_members(count: int) -> list[tuple[str, str, bytes]]:
    return [(f"dataset/visits {i}.csv", "text/csv", b"a\n1\n") for i in range(1, count + 1)]


@pytest.mark.parametrize(
    "limits, members, code, counts",
    [
        (AttachmentLimits(), _many_members(26), "TOO_MANY_FILES", "26 checked data tables, 25 allowed"),
        (AttachmentLimits(max_gate_data_files=3), _many_members(4), "TOO_MANY_FILES", "4 checked data tables, 3 allowed"),
        (AttachmentLimits(max_bytes=len(DATASET) - 1), MEMBERS, "FILE_TOO_LARGE", ""),
        (
            AttachmentLimits(
                max_message_bytes=len(DATASET) + len(DICTIONARY) + len(FORM_PDF) - 1
            ),
            MEMBERS,
            "MESSAGE_ATTACHMENTS_TOO_LARGE",
            "",
        ),
    ],
)
def test_plug_over_cap_manifest_is_not_fetched(limits, members, code: str, counts: str) -> None:
    plug = FakePlug(members)
    detail = _refused(plug, FakeRuntime(attachment_limits=limits))
    assert detail.startswith(code)
    assert counts in detail  # the refusal states found and allowed
    assert not plug.archive_requested


def test_plug_archive_larger_than_the_size_bound_is_not_fetched() -> None:
    manifest = _manifest()
    manifest["archive"]["size"] = _size_bound(MEMBERS) + 1
    plug = FakePlug(manifest=manifest)
    assert _refused(plug).startswith("PLUG_REJECTED")
    assert not plug.archive_requested


def test_plug_size_bound_counts_the_record_entry() -> None:
    # A bigger record raises the bound by its size, its two headers and twice its path.
    small, big = _record(), _record(model="m" * 1000)
    assert _size_bound(MEMBERS, big) - _size_bound(MEMBERS, small) == len(big) - len(small)
    manifest = _manifest(record=big)
    manifest["archive"]["size"] = _size_bound(MEMBERS, big) + 1
    plug = FakePlug(manifest=manifest)
    assert _refused(plug) == "PLUG_REJECTED: the prepared archive is larger than its files allow"
    assert not plug.archive_requested


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.pop("members"),
        lambda m: m.update(members=[]),
        lambda m: m.pop("archive"),
        lambda m: m["archive"].update(size=-1),
        lambda m: m["archive"].update(size=True),
        lambda m: m["archive"].update(sha256="0" * 63),
        lambda m: m["members"][0].update(size="12"),
        lambda m: m["members"][0].update(sha256="A" * 64),
        lambda m: m["members"][0].update(mime=5),
        lambda m: m.update(files=m.pop("members")),
    ],
)
def test_plug_malformed_manifest_is_not_fetched(change) -> None:
    manifest = _manifest()
    change(manifest)
    plug = FakePlug(manifest=manifest)
    assert _refused(plug).startswith("PLUG_REJECTED")
    assert not plug.archive_requested


@pytest.mark.parametrize("contract", ["1", "3", "4", "5", 6, "6.0", None])
def test_plug_manifest_on_another_contract_is_a_mismatch(contract) -> None:
    manifest = _manifest()
    if contract is None:
        manifest.pop("contract")
    else:
        manifest["contract"] = contract
    plug = FakePlug(manifest=manifest)
    assert _refused(plug).startswith("CONTRACT_MISMATCH")
    assert not plug.archive_requested


@pytest.mark.parametrize("on_archive", [False, True])
def test_plug_409_is_a_fixed_contract_mismatch(on_archive: bool) -> None:
    body = f"gate says: {DATASET_PATH} contract 3 only".encode()
    plug = (
        FakePlug(archive_status=409, body=body)
        if on_archive
        else FakePlug(status=409, body=body)
    )
    assert _refused(plug) == (
        "CONTRACT_MISMATCH: the upload plug uses a different contract version"
    )
    assert plug.archive_requested is on_archive


def test_plug_403_and_spent_delivery_are_rejected() -> None:
    assert _refused(FakePlug(status=403)).startswith("PLUG_REJECTED")
    assert _refused(FakePlug(archive_status=404)).startswith("PLUG_REJECTED")


# Archive refusals: the archive was fetched; nothing is staged.


def _archive_refusal(archive: bytes, members=MEMBERS) -> str:
    plug = FakePlug(members, archive=archive)
    detail = _refused(plug)
    assert plug.archive_requested
    return detail


def _stored_one(name: str = DATASET_PATH, content: bytes = DATASET) -> bytes:
    # the record (since contract 4) follows the member, so the member stays the first entry
    record = _record([(DATASET_PATH, "text/csv", content)])
    return _zip([(name, content), (RECORD_PATH, record)], method=zipfile.ZIP_STORED)


ONE = MEMBERS[:1]


@pytest.mark.parametrize(
    "entries",
    [
        pytest.param([*MEMBERS, ("metadata/notes.txt", "", b"x")], id="extra"),
        pytest.param(MEMBERS[:1], id="missing"),
        pytest.param([*MEMBERS, MEMBERS[0]], id="duplicate"),
        pytest.param([*MEMBERS, ("dataset/", "", b"")], id="directory"),
        pytest.param([*MEMBERS, ("/" + DATASET_PATH, "", b"x")], id="absolute"),
        pytest.param([*MEMBERS, ("dataset/../x.csv", "", b"x")], id="dotdot"),
        pytest.param([*MEMBERS, ("dataset\\x.csv", "", b"x")], id="backslash"),
    ],
)
def test_plug_archive_entries_must_equal_the_manifest(entries) -> None:
    archive = _zip([(path, content) for path, _mime, content in entries])
    assert len(archive) <= _size_bound(MEMBERS)  # refused by the unzip, not the bound
    detail = _archive_refusal(archive)
    assert detail == "PLUG_REJECTED: the prepared archive does not match its manifest"


def test_plug_entry_name_with_a_nul_byte_is_refused() -> None:
    # zipfile cuts filename at a NUL, which would make it equal the manifest path.
    name = DATASET_PATH
    archive = _zip([(name + "Z", DATASET)])
    archive = _patch_first_entry(archive, 30 + len(name), 46 + len(name), b"\x00")
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        assert bundle.infolist()[0].filename == name
    detail = _archive_refusal(archive, ONE)
    assert detail == "PLUG_REJECTED: the prepared archive does not match its manifest"


def test_plug_encrypted_entry_is_refused() -> None:
    archive = _patch_first_entry(_stored_one(), 6, 8, (1).to_bytes(2, "little"))
    detail = _archive_refusal(archive, ONE)
    assert detail == "PLUG_REJECTED: the prepared archive holds an encrypted file"


def test_plug_other_compression_is_refused() -> None:
    archive = _zip([(DATASET_PATH, DATASET, zipfile.ZIP_BZIP2)])
    assert len(archive) <= _size_bound(ONE)
    detail = _archive_refusal(archive, ONE)
    assert detail == (
        "PLUG_REJECTED: the prepared archive uses an unsupported compression method"
    )


def test_plug_entry_size_differing_from_the_manifest_is_refused() -> None:
    archive = _zip([(DATASET_PATH, DATASET + b"S999,2020,0\n")])
    detail = _archive_refusal(archive, ONE)
    assert detail == "PLUG_REJECTED: the prepared archive does not match its manifest"


def test_plug_entry_hash_differing_from_the_manifest_is_refused() -> None:
    tampered = DATASET.replace(b"S007", b"S070", 1)
    assert len(tampered) == len(DATASET)
    archive = _zip([(DATASET_PATH, tampered), (RECORD_PATH, _record(ONE))])
    detail = _archive_refusal(archive, ONE)
    assert detail == "PLUG_REJECTED: a prepared file did not match its checksum"


def test_plug_archive_hash_mismatch_is_refused() -> None:
    manifest = _manifest()
    manifest["archive"]["sha256"] = hashlib.sha256(b"another archive").hexdigest()
    plug = FakePlug(manifest=manifest)
    assert _refused(plug) == "PLUG_REJECTED: the prepared archive did not match its checksum"
    assert plug.archive_requested


def test_plug_archive_longer_than_declared_is_refused() -> None:
    archive = _member_zip()
    manifest = _manifest(archive=archive)
    manifest["archive"]["size"] = len(archive) - 1
    plug = FakePlug(manifest=manifest, archive=archive)
    assert _refused(plug) == "PLUG_REJECTED: the upload plug sent more data than declared"


OTHER_DATASET_PATH = DATASET_PATH.replace("(v2)", "(v3)")


@pytest.mark.parametrize(
    "archive",
    [
        pytest.param(b"not a zip archive at all", id="not-a-zip"),
        # A wrong CRC: zipfile names the entry in its error.
        pytest.param(_patch_first_entry(_stored_one(), 14, 16, b"\x00\x00\x00\x00"), id="crc"),
        # Local header name differs from the central directory: zipfile echoes both names.
        pytest.param(
            _patch_first_entry(_stored_one(), 30, None, OTHER_DATASET_PATH.encode()),
            id="header-name",
        ),
        pytest.param(_stored_one()[: len(_stored_one()) // 2], id="truncated"),
    ],
)
def test_plug_zipfile_error_text_is_not_echoed(archive: bytes) -> None:
    detail = _archive_refusal(archive, ONE)
    assert detail == "PLUG_REJECTED: the prepared archive could not be read safely"


def test_plug_zipfile_error_is_not_chained() -> None:
    from utils.upload_plug import UploadPlugError, fetch_delivery

    archive = _patch_first_entry(_stored_one(), 14, 16, b"\x00\x00\x00\x00")
    settings = UploadPlugSettings(
        url=PLUG_URL,
        secret=SECRET,
        transport=httpx.MockTransport(FakePlug(ONE, archive=archive)),
    )
    with pytest.raises(UploadPlugError) as caught:
        fetch_delivery(
            settings, HANDLE, THREAD_ID, max_files=10, max_file_bytes=10**6, max_total_bytes=10**7
        )
    assert caught.value.code == "PLUG_REJECTED"
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    assert "Riverbend" not in str(caught.value)


def test_plug_unreachable_is_502_and_stages_nothing() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    runtime = FakeRuntime()
    settings = UploadPlugSettings(
        url=PLUG_URL, secret=SECRET, transport=httpx.MockTransport(down)
    )
    client = TestClient(
        create_app(runtime, provider_api_key="unused", upload_plug=settings)
    )
    response = _pull(client)
    assert response.status_code == 502
    assert response.json()["detail"].startswith("PLUG_UNREACHABLE")
    assert runtime.staged == []


def test_plug_redirect_is_not_followed() -> None:
    def redirect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://example.com/x"})

    settings = UploadPlugSettings(
        url=PLUG_URL, secret=SECRET, transport=httpx.MockTransport(redirect)
    )
    client = TestClient(
        create_app(FakeRuntime(), provider_api_key="unused", upload_plug=settings)
    )
    assert _pull(client).status_code == 422


def test_plug_partial_staging_is_rolled_back() -> None:
    class PartialRuntime(FakeRuntime):
        discarded: list[str] = []

        def stage_attachments(
            self, identity, thread_id, uploads, *, deidentified=False, deidentification=None
        ):
            result = super().stage_attachments(
                identity,
                thread_id,
                uploads[:1],
                deidentified=deidentified,
                deidentification=deidentification,
            )
            result.errors.append(
                {"filename": uploads[1][0], "code": "UNSUPPORTED_FORMAT", "message": "x"}
            )
            return result

        def discard_staged_attachment(self, identity, thread_id, attachment_id):
            self.discarded.append(attachment_id)

    runtime = PartialRuntime()
    response = _pull(_plug_client(runtime, FakePlug()))
    assert response.status_code == 422
    assert "UNSUPPORTED_FORMAT" in response.json()["detail"]
    assert runtime.discarded == ["attachment-" + "0" * 32]


@pytest.mark.parametrize(
    "url, secret",
    [
        (PLUG_URL, ""),
        (PLUG_URL, "short"),
        ("http://example.com", SECRET),
        ("ftp://127.0.0.1:8090", SECRET),
        ("http://127.0.0.1:8090/?x=1", SECRET),
        ("http://127.0.0.1:8090/gate", SECRET),
        ("http://127.0.0.1:99999", SECRET),
    ],
)
def test_half_configured_plug_refuses_to_start(url: str, secret: str) -> None:
    with pytest.raises(ValueError):
        create_app(
            FakeRuntime(),
            provider_api_key="unused",
            upload_plug=UploadPlugSettings(url=url, secret=secret),
        )


def _refuses_before_reading_the_body(app) -> list[dict]:
    """Send a plain upload straight to the ASGI app; any read of the body fails the test."""
    import asyncio

    scope = {
        "type": "http", "method": "POST", "path": f"/api/threads/{THREAD_ID}/attachments",
        "raw_path": f"/api/threads/{THREAD_ID}/attachments".encode(), "query_string": b"",
        "headers": [(b"content-type", b"multipart/form-data; boundary=x"), (b"content-length", b"1000")],
        "scheme": "http", "server": ("testserver", 80), "client": ("127.0.0.1", 1),
        "http_version": "1.1", "root_path": "",
    }
    sent: list[dict] = []

    async def receive():
        raise AssertionError("the request body was read")

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return sent


def test_plug_on_refuses_plain_upload_before_reading_the_body() -> None:
    """Raw bytes must never reach the app process: the 409 comes before any body is read."""
    runtime = FakeRuntime()
    sent = _refuses_before_reading_the_body(_plug_client(runtime, FakePlug()).app)
    assert sent[0]["status"] == 409
    assert runtime.staged == []


def test_gateway_errors_are_unreachable_not_rejected() -> None:
    from utils.upload_plug import UploadPlugError, _raise_for_status

    for status in (502, 503, 504):
        with pytest.raises(UploadPlugError) as caught:
            _raise_for_status(httpx.Response(status))
        assert caught.value.code == "PLUG_UNREACHABLE"


@pytest.mark.parametrize(
    "url, origin",
    [
        ("http://127.0.0.1:8090", "http://127.0.0.1:8090"),
        ("http://LOCALHOST:8090", "http://localhost:8090"),
        ("https://Gate.Example.org:443", "https://gate.example.org"),
        ("http://127.0.0.1:80/", "http://127.0.0.1"),
        ("http://[::1]:8090", "http://[::1]:8090"),
    ],
)
def test_plug_origin_is_what_the_browser_reports(url: str, origin: str) -> None:
    assert UploadPlugSettings(url=url, secret=SECRET).origin == origin


def test_plug_secret_is_not_in_the_settings_repr() -> None:
    assert SECRET not in repr(UploadPlugSettings(url=PLUG_URL, secret=SECRET))


def test_plug_off_leaves_http_logging_alone() -> None:
    import logging

    logger = logging.getLogger("httpx")
    logger.setLevel(logging.NOTSET)
    create_app(FakeRuntime(), provider_api_key="unused", upload_plug=UploadPlugSettings())
    assert logger.level == logging.NOTSET
    create_app(
        FakeRuntime(),
        provider_api_key="unused",
        upload_plug=UploadPlugSettings(url=PLUG_URL, secret=SECRET),
    )
    assert logger.level == logging.WARNING


def test_plug_pull_logs_no_handle_secret_or_thread(caplog) -> None:
    import logging

    caplog.set_level(logging.DEBUG)
    response = _pull(_plug_client(FakeRuntime(), FakePlug()))
    assert response.status_code == 200
    text = caplog.text + json.dumps(response.json())
    assert SECRET not in text
    assert HANDLE not in caplog.text
    # Nothing from the archive is logged: no member paths, contents, record or hashes.
    assert "dataset/" not in caplog.text
    assert "Riverbend" not in caplog.text
    assert "participant_id" not in caplog.text
    assert "S001" not in caplog.text
    assert hashlib.sha256(DATASET).hexdigest() not in caplog.text


def test_plug_refusal_logs_no_archive_detail(caplog) -> None:
    import logging

    caplog.set_level(logging.DEBUG)
    archive = _patch_first_entry(_stored_one(), 14, 16, b"\x00\x00\x00\x00")
    _archive_refusal(archive, ONE)
    assert "Riverbend" not in caplog.text
    assert "CRC" not in caplog.text


# Review follow-ups: fixed manifest keys, fixed media types, the shared size bound, no
# compressed transfer.


def test_plug_size_bound_matches_the_checker_formula() -> None:
    # The same example is pinned in the gate's tests: one 100-byte member at
    # dataset/dataset_1.csv (21 characters) gives 100 + 22 + 76 + 42 = 240. Since contract 4 the bound adds the
    # record as one more entry: a 50-byte record at record/columns.json (19 characters) adds
    # 50 + 76 + 38.
    assert _size_bound([("dataset/dataset_1.csv", "text/csv", b"x" * 100)], record=b"y" * 50) == 240 + 50 + 76 + 38


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda m: m.update(names=["visits.csv"]), id="manifest-extra"),
        pytest.param(lambda m: m["archive"].update(name="study.zip"), id="archive-extra"),
        pytest.param(lambda m: m["members"][0].update(original="visits.csv"), id="member-extra"),
        pytest.param(lambda m: m["members"][0].pop("mime"), id="member-missing-mime"),
    ],
)
def test_plug_manifest_with_unexpected_fields_is_refused_before_fetch(change) -> None:
    manifest = _manifest()
    change(manifest)
    plug = FakePlug(manifest=manifest)
    assert _refused(plug).startswith("PLUG_REJECTED")
    assert not plug.archive_requested


@pytest.mark.parametrize("mime", ["text/plain", "application/octet-stream", "text/csv\n", ""])
def test_plug_media_type_must_be_the_one_written_for_the_extension(mime) -> None:
    manifest = _manifest()
    manifest["members"][0]["mime"] = mime
    plug = FakePlug(manifest=manifest)
    assert _refused(plug) == "PLUG_REJECTED: the upload plug returned an invalid media type"
    assert not plug.archive_requested


@pytest.mark.parametrize("mime", ["application/octet-stream", "application/x-pdf", "text/plain"])
def test_plug_pdf_member_needs_the_pdf_media_type(mime) -> None:
    manifest = _manifest()
    manifest["members"][2]["mime"] = mime
    plug = FakePlug(manifest=manifest)
    assert _refused(plug) == "PLUG_REJECTED: the upload plug returned an invalid media type"
    assert not plug.archive_requested


def test_plug_asks_for_no_compressed_transfer_and_refuses_one() -> None:
    plug = FakePlug()
    runtime = FakeRuntime()
    assert _pull(_plug_client(runtime, plug)).status_code == 200
    assert all(r.headers.get("accept-encoding") == "identity" for r in plug.requests)

    class GzipPlug(FakePlug):
        def __call__(self, request):
            response = super().__call__(request)
            if request.url.path.endswith("/archive"):
                import gzip

                return httpx.Response(
                    200, content=gzip.compress(self.archive), headers={"Content-Encoding": "gzip"}
                )
            return response

    assert _refused(GzipPlug()) == "PLUG_REJECTED: the upload plug sent an encoded response"


# Since contract 4: the per-column record is validated, kept beside the files and never staged.


def test_plug_record_is_validated_and_never_staged() -> None:
    runtime = FakeRuntime()
    response = _pull(_plug_client(runtime, FakePlug()))
    assert response.status_code == 200
    staged = [name for name, _mime, _content in runtime.staged[0][1]]
    assert staged == STAGED_NAMES
    assert all("columns.json" not in a["filename"] for a in response.json()["attachments"])
    assert "deidentification" not in json.dumps(response.json())  # the browser never gets it


def test_fetch_delivery_returns_files_and_the_validated_record() -> None:
    from utils.upload_plug import PlugDelivery, fetch_delivery

    settings = UploadPlugSettings(url=PLUG_URL, secret=SECRET, transport=httpx.MockTransport(FakePlug()))
    delivery = fetch_delivery(
        settings, HANDLE, THREAD_ID, max_files=10, max_file_bytes=10**6, max_total_bytes=10**7
    )
    assert isinstance(delivery, PlugDelivery)
    assert [name for name, _mime, _content in delivery.files] == STAGED_NAMES
    assert delivery.record == _record_body()
    assert list(delivery.summaries) == [DATASET_NAME]
    assert "Riverbend" not in repr(delivery)  # nothing from the delivery in its repr


@pytest.mark.parametrize("contract", ["2", "3"])
def test_plug_older_contract_manifest_is_a_contract_mismatch(contract: str) -> None:
    manifest = _manifest()
    manifest["contract"] = contract
    manifest["report"] = manifest.pop("record")
    plug = FakePlug(manifest=manifest)
    assert _refused(plug).startswith("CONTRACT_MISMATCH")
    assert not plug.archive_requested


def test_plug_current_manifest_with_a_report_entry_is_refused() -> None:
    manifest = _manifest()
    manifest["report"] = manifest.pop("record")
    plug = FakePlug(manifest=manifest)
    assert _refused(plug) == "PLUG_REJECTED: the upload plug returned an invalid manifest"
    assert not plug.archive_requested


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda m: m.pop("record"), id="missing"),
        pytest.param(lambda m: m["record"].update(path="report/report.json"), id="old-path"),
        pytest.param(lambda m: m["record"].update(path="metadata/columns.json"), id="path"),
        pytest.param(lambda m: m["record"].update(mime="text/plain"), id="mime"),
        pytest.param(lambda m: m["record"].update(size=0), id="empty"),
        pytest.param(lambda m: m["record"].update(size=-1), id="negative"),
        pytest.param(lambda m: m["record"].update(size=True), id="bool-size"),
        pytest.param(lambda m: m["record"].update(size=2 * 1024 * 1024 + 1), id="too-large"),
        pytest.param(lambda m: m["record"].update(sha256="A" * 64), id="digest"),
        pytest.param(lambda m: m["record"].update(name="x"), id="extra-field"),
        pytest.param(lambda m: m.update(record=[]), id="not-an-object"),
    ],
)
def test_plug_bad_record_entry_is_refused_before_fetch(change) -> None:
    manifest = _manifest()
    change(manifest)
    plug = FakePlug(manifest=manifest)
    assert _refused(plug).startswith("PLUG_REJECTED")
    assert not plug.archive_requested


def test_plug_record_up_to_2_mib_is_not_refused_before_fetch() -> None:
    # The cap is 2 MiB (contract 3 allowed 64 KiB): such an entry passes the manifest checks.
    manifest = _manifest()
    manifest["record"]["size"] = 2 * 1024 * 1024
    manifest["archive"]["size"] = 2 * 1024 * 1024  # under the bound, so the archive is fetched
    plug = FakePlug(manifest=manifest)
    _refused(plug)
    assert plug.archive_requested


INVALID_RECORD = "PLUG_REJECTED: the plug's record is invalid"


def _record_refusal(record: bytes, archive: bytes | None = None, members=MEMBERS) -> str:
    manifest = _manifest(members, record=record, archive=archive)
    archive = _member_zip(members, record=record) if archive is None else archive
    plug = FakePlug(members, manifest=manifest, archive=archive)
    detail = _refused(plug)
    assert plug.archive_requested
    return detail


def _changed(change) -> bytes:
    body = _record_body()
    change(body)
    return _encode(body)


LONG = "x" * 1025

RECORD_CHANGES = {
    # top level
    **{f"missing-{key}": (lambda key: lambda b: b.pop(key))(key) for key in _record_body()},
    "extra-key": lambda b: b.update(tallies=[]),
    "contract-3": lambda b: b.update(contract="3"),
    "contract-4": lambda b: b.update(contract="4"),
    "contract-5": lambda b: b.update(contract="5"),
    "contract-int": lambda b: b.update(contract=6),
    "method-unknown": lambda b: b.update(method="limited_data_set"),
    "method-case": lambda b: b.update(method="Safe_Harbor"),
    "method-list": lambda b: b.update(method=["safe_harbor"]),
    "method-object": lambda b: b.update(method={}),
    "contract-list": lambda b: b.update(contract=["6"]),
    "model-long": lambda b: b.update(model=LONG),
    "model-not-text": lambda b: b.update(model=None),
    "prompt-version-int": lambda b: b.update(prompt_version=1),
    "request-hash-missing": lambda b: b.pop("request_sha256"),
    "request-hash-not-hex": lambda b: b.update(request_sha256="Z" * 64),
    "request-hash-int": lambda b: b.update(request_sha256=7),
    "gate-long": lambda b: b.update(gate=LONG),
    "statement-long": lambda b: b.update(statement=LONG),
    "not-sent-text": lambda b: b.update(not_sent="README.txt"),
    "not-sent-item": lambda b: b.update(not_sent=[1]),
    "not-sent-long": lambda b: b.update(not_sent=[LONG]),
    "unchanged-item": lambda b: b.update(unchanged_files=[None]),
    "unchanged-long": lambda b: b.update(unchanged_files=[LONG]),
    "columns-object": lambda b: b.update(columns={}),
    "risk-object": lambda b: b.update(risk={}),
    # columns
    **{
        f"column-missing-{key}": (lambda key: lambda b: b["columns"][0].pop(key))(key)
        for key in _column("f", "h")
    },
    "column-extra": lambda b: b["columns"][0].update(value="S001"),
    "column-not-object": lambda b: b["columns"].append("id"),
    "column-file-int": lambda b: b["columns"][0].update(file=1),
    "column-file-long": lambda b: b["columns"][0].update(file=LONG),
    "column-sheet-negative": lambda b: b["columns"][0].update(sheet=-1),
    "column-sheet-text": lambda b: b["columns"][0].update(sheet="0"),
    "column-sheet-bool": lambda b: b["columns"][0].update(sheet=False),
    "column-header-long": lambda b: b["columns"][0].update(header=LONG),
    "column-header-null": lambda b: b["columns"][0].update(header=None),
    "column-action-unsure": lambda b: b["columns"][0].update(action="unsure"),
    "column-action-upper": lambda b: b["columns"][0].update(action="NAME"),
    "column-action-int": lambda b: b["columns"][0].update(action=1),
    "column-written-long": lambda b: b["columns"][0].update(written=LONG),
    "column-source-unknown": lambda b: b["columns"][0].update(source="gate"),
    "column-source-list": lambda b: b["columns"][0].update(source=[]),
    "column-source-object": lambda b: b["columns"][0].update(source={}),
    "column-action-list": lambda b: b["columns"][0].update(action=["name"]),
    "column-action-object": lambda b: b["columns"][0].update(action={}),
    "column-file-list": lambda b: b["columns"][0].update(file=["data/x.csv"]),
    "column-reason-words": lambda b: b["columns"][0].update(reason="the model said so"),
    "column-reason-int": lambda b: b["columns"][0].update(reason=3),
    "column-reason-empty": lambda b: b["columns"][0].update(reason=""),
    "column-cells-negative": lambda b: b["columns"][0].update(cells_changed=-1),
    "column-cells-float": lambda b: b["columns"][0].update(cells_changed=1.5),
    "column-cells-bool": lambda b: b["columns"][0].update(cells_changed=True),
    "column-note-long": lambda b: b["columns"][0].update(note=LONG),
    # risk
    **{
        f"risk-missing-{key}": (lambda key: lambda b: b["risk"][0].pop(key))(key)
        for key in _risk("f")
    },
    "risk-extra": lambda b: b["risk"][0].update(values=["S001"]),
    "risk-not-object": lambda b: b["risk"].append([]),
    "risk-sheet-negative": lambda b: b["risk"][0].update(sheet=-1),
    "risk-columns-too-many": lambda b: b["risk"][0].update(columns=["c"] * 65),
    "risk-columns-long": lambda b: b["risk"][0].update(columns=[LONG]),
    "risk-columns-item-int": lambda b: b["risk"][0].update(columns=[1]),
    "risk-columns-text": lambda b: b["risk"][0].update(columns="visit"),
    "risk-rows-negative": lambda b: b["risk"][0].update(rows=-1),
    "risk-classes-text": lambda b: b["risk"][0].update(classes="3"),
    "risk-unique-bool": lambda b: b["risk"][0].update(unique_rows=True),
    "risk-small-float": lambda b: b["risk"][0].update(small_rows=1.0),
    "risk-with-dates-int": lambda b: b["risk"][0].update(with_dates=1),
    "risk-with-dates-text": lambda b: b["risk"][0].update(with_dates="true"),
    "risk-file-object": lambda b: b["risk"][0].update(file={}),
    # the record must describe the delivered datasets, and only them
    "column-for-another-file": lambda b: b["columns"][0].update(file="data/other.csv"),
    "column-for-a-form": lambda b: b["columns"][0].update(file="forms/baseline_crf_blank.pdf"),
    "risk-for-another-file": lambda b: b["risk"][0].update(file="data/other.csv"),
    "dataset-without-columns": lambda b: b.update(columns=[]),
}


@pytest.mark.parametrize("change", list(RECORD_CHANGES.values()), ids=list(RECORD_CHANGES))
def test_plug_invalid_record_is_refused(change) -> None:
    assert _record_refusal(_changed(change)) == INVALID_RECORD


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(b"not json", id="not-json"),
        pytest.param(b"[1, 2]", id="not-object"),
        pytest.param(_record().replace(b'"gate":"0.44.0"', b'"gate":"0.44.0\xc3\xa9"'), id="not-ascii"),
        pytest.param(_record().replace(b'"gate":"0.44.0"', b'"gate":"0.44.0","gate":"x"'), id="duplicate-key"),
        pytest.param(_record().replace(b'"rows":200', b'"rows":NaN'), id="nan"),
        pytest.param(_record().replace(b'"rows":200', b'"rows":2e2'), id="float"),
        pytest.param(b"[" * 100_000 + b"]" * 100_000, id="deep"),
    ],
)
def test_plug_unreadable_record_is_refused(record: bytes) -> None:
    assert _record_refusal(record) == INVALID_RECORD


def test_plug_record_with_escaped_text_is_accepted() -> None:
    # ASCII-escaped JSON: a header with a non-ASCII letter arrives as \\u escapes.
    record = _changed(lambda b: b["columns"][1].update(header="ann\u00e9e"))
    assert b"\\u00e9" in record
    runtime = FakeRuntime()
    plug = FakePlug(manifest=_manifest(record=record), archive=_member_zip(record=record))
    assert _pull(_plug_client(runtime, plug)).status_code == 200


def test_plug_record_strings_up_to_1024_characters_are_accepted() -> None:
    record = _changed(lambda b: [b.update(statement="s" * 1024), b["columns"][0].update(header="h" * 1024)])
    runtime = FakeRuntime()
    plug = FakePlug(manifest=_manifest(record=record), archive=_member_zip(record=record))
    assert _pull(_plug_client(runtime, plug)).status_code == 200


def test_plug_record_hash_differing_from_the_manifest_is_refused() -> None:
    record = _record()
    tampered = record.replace(b'"rows":200', b'"rows":201')
    assert len(tampered) == len(record)
    detail = _record_refusal(record, archive=_member_zip(record=tampered))
    assert detail == "PLUG_REJECTED: the plug's record did not match its checksum"


@pytest.mark.parametrize(
    "entries",
    [
        pytest.param([(p, c) for p, _m, c in MEMBERS], id="record-missing"),
        pytest.param([(RECORD_PATH, _record())] + [(p, c) for p, _m, c in MEMBERS], id="record-first"),
        pytest.param(
            [(p, c) for p, _m, c in MEMBERS[:1]] + [(RECORD_PATH, _record())] + [(p, c) for p, _m, c in MEMBERS[1:]],
            id="record-in-the-middle",
        ),
        pytest.param([(p, c) for p, _m, c in MEMBERS] + [(RECORD_PATH, _record())] * 2, id="record-twice"),
        pytest.param(
            [(p, c) for p, _m, c in MEMBERS] + [("report/report.json", _record())], id="old-report-path"
        ),
    ],
)
def test_plug_archive_without_the_record_last_is_refused(entries) -> None:
    detail = _archive_refusal(_zip(entries))
    assert detail == "PLUG_REJECTED: the prepared archive does not match its manifest"


@pytest.mark.parametrize(
    "uploaded, delivered",
    [
        # the record names a file by its path in the uploaded ZIP; the delivery by its role
        # folder and the name with the extension it is written with
        ("data/followup/Follow up visits.csv", "dataset/Follow up visits.csv"),
        ("Dataset/VISITS.CSV", "dataset/visits.csv"),
        ("data/Visits (v2).xls", "dataset/Visits (v2).xlsx"),
        ("data/Visits.XLSX", "dataset/Visits.xlsx"),
        ("dataset/visits.tsv", "dataset/visits.tsv"),
    ],
)
def test_plug_record_columns_join_their_delivered_file(uploaded: str, delivered: str) -> None:
    mime = {
        "csv": "text/csv",
        "tsv": "text/tab-separated-values",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }[delivered.rsplit(".", 1)[1]]
    members = [(delivered, mime, DATASET)]
    body = _record_body(members)
    for row in body["columns"] + body["risk"]:
        row["file"] = uploaded
    record = _encode(body)
    runtime = FakeRuntime()
    plug = FakePlug(members, manifest=_manifest(members, record=record), archive=_member_zip(members, record=record))
    response = _pull(_plug_client(runtime, plug))
    assert response.status_code == 200, response.text
    summary = runtime.deidentification[0][delivered.split("/", 1)[1]]
    assert summary["kept_columns"] == 2
    assert [c["header"] for c in summary["changed_columns"]] == ["id"]
    assert len(summary["risk"]) == 1


def test_plug_record_with_two_datasets_keeps_each_its_own_columns() -> None:
    members = [
        ("dataset/visits.csv", "text/csv", DATASET),
        ("dataset/labs.csv", "text/csv", DATASET),
        MEMBERS[1],
    ]
    body = _record_body(members, method="expert_determination")
    body["columns"].append(
        _column("dataset/labs.csv", "draw_date", "date", "dates shifted by a secret number of days per participant; intervals kept")
    )
    record = _encode(body)
    runtime = FakeRuntime()
    plug = FakePlug(members, manifest=_manifest(members, record=record), archive=_member_zip(members, record=record))
    assert _pull(_plug_client(runtime, plug)).status_code == 200
    summaries = runtime.deidentification[0]
    assert sorted(summaries) == ["labs.csv", "visits.csv"]
    assert [c["header"] for c in summaries["visits.csv"]["changed_columns"]] == ["id"]
    assert [c["header"] for c in summaries["labs.csv"]["changed_columns"]] == ["id", "draw_date"]
    assert {s["method"] for s in summaries.values()} == {"expert_determination"}


# --- Gate required (REPORT_AGENT_UPLOAD_PLUG_REQUIRED) ---------------------------


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "Yes"])
def test_required_setting_truthy_values(value: str) -> None:
    from utils.upload_plug import parse_required

    assert parse_required(value) is True


@pytest.mark.parametrize("value", [None, "", "  ", "0", "false", "FALSE", "no"])
def test_required_setting_off_values(value) -> None:
    from utils.upload_plug import parse_required

    assert parse_required(value) is False


@pytest.mark.parametrize("value", ["2", "on", "off", "maybe", "ture", "y"])
def test_required_setting_unknown_value_refuses_to_start(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REPORT_AGENT_UPLOAD_PLUG_URL", raising=False)
    monkeypatch.setenv("REPORT_AGENT_UPLOAD_PLUG_REQUIRED", value)
    with pytest.raises(ValueError):
        UploadPlugSettings.from_env()
    with pytest.raises(ValueError):
        create_app(FakeRuntime(), provider_api_key="unused")


def test_required_setting_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REPORT_AGENT_UPLOAD_PLUG_URL", raising=False)
    monkeypatch.delenv("REPORT_AGENT_UPLOAD_PLUG_SECRET", raising=False)
    monkeypatch.delenv("REPORT_AGENT_UPLOAD_PLUG_REQUIRED", raising=False)
    assert UploadPlugSettings.from_env().required is False
    monkeypatch.setenv("REPORT_AGENT_UPLOAD_PLUG_REQUIRED", "1")
    settings = UploadPlugSettings.from_env()
    assert settings.required is True
    assert settings.enabled is False
    assert settings.refuses_direct_uploads is True


def _required_client(runtime: FakeRuntime) -> TestClient:
    return TestClient(
        create_app(runtime, provider_api_key="unused", upload_plug=UploadPlugSettings(required=True))
    )


def test_required_and_unconfigured_refuses_every_direct_upload() -> None:
    runtime = FakeRuntime()
    client = _required_client(runtime)
    response = client.post(
        f"/api/threads/{THREAD_ID}/attachments",
        files=[("files", ("study.csv", b"a,b\n1,2\n", "text/csv"))],
    )
    assert response.status_code == 409
    assert response.json()["detail"] == (
        "UPLOAD_PLUG_REQUIRED: uploads are disabled until the upload checker is configured"
    )
    assert runtime.staged == []


def test_required_and_unconfigured_refuses_before_reading_the_body() -> None:
    runtime = FakeRuntime()
    sent = _refuses_before_reading_the_body(_required_client(runtime).app)
    assert sent[0]["status"] == 409
    assert b"UPLOAD_PLUG_REQUIRED" in b"".join(m.get("body", b"") for m in sent)
    assert runtime.staged == []


def test_required_and_unconfigured_route_refuses_too() -> None:
    # The route keeps its own check beside the middleware's.
    from api.server import AttachmentRequestBodyLimitMiddleware

    runtime = FakeRuntime()
    app = create_app(runtime, provider_api_key="unused", upload_plug=UploadPlugSettings(required=True))
    app.user_middleware = [m for m in app.user_middleware if m.cls is not AttachmentRequestBodyLimitMiddleware]
    response = TestClient(app).post(
        f"/api/threads/{THREAD_ID}/attachments",
        files=[("files", ("study.csv", b"a,b\n1,2\n", "text/csv"))],
    )
    assert response.status_code == 409
    assert response.json()["detail"].startswith("UPLOAD_PLUG_REQUIRED")
    assert runtime.staged == []


def test_required_and_unconfigured_info_says_so() -> None:
    client = _required_client(FakeRuntime())
    assert client.get("/api/upload-plug").json() == {"required": True, "configured": False}
    assert _pull(client).status_code == 404


def test_required_with_a_plug_behaves_as_a_plug() -> None:
    runtime = FakeRuntime()
    plug = FakePlug()
    settings = UploadPlugSettings(url=PLUG_URL, secret=SECRET, transport=httpx.MockTransport(plug), required=True)
    client = TestClient(create_app(runtime, provider_api_key="unused", upload_plug=settings))
    info = client.get("/api/upload-plug").json()
    assert info["origin"] == PLUG_URL and info["contract"] == "6"
    response = client.post(
        f"/api/threads/{THREAD_ID}/attachments",
        files=[("files", ("raw.csv", b"name\nJane\n", "text/csv"))],
    )
    assert response.status_code == 409
    assert response.json()["detail"] == (
        "UPLOAD_PLUG_REQUIRED: uploads go through the upload plug; attach a ZIP with the paperclip"
    )
    assert _pull(client).status_code == 200


def test_not_required_and_unconfigured_is_unchanged() -> None:
    runtime = FakeRuntime()
    client = TestClient(
        create_app(runtime, provider_api_key="unused", upload_plug=UploadPlugSettings(required=False))
    )
    assert client.get("/api/upload-plug").json() is None
    response = client.post(
        f"/api/threads/{THREAD_ID}/attachments",
        files=[("files", ("study.csv", b"a,b\n1,2\n", "text/csv"))],
    )
    assert response.status_code == 200
    assert runtime.staged == [(THREAD_ID, [("study.csv", "text/csv", b"a,b\n1,2\n")])]


def test_only_checked_data_tables_count_against_the_data_cap(monkeypatch) -> None:
    """Issue 89: 10 data tables, 10 forms and a dictionary (21 files) fit; 26 data tables do not;
    the checker's other files have their own cap of 50."""
    from utils.attachment_artifacts import GATE_CONTEXT_FILES, AttachmentError, validate_message_attachment_limits

    limits = AttachmentLimits()

    def checked(data: int, other: int) -> list[dict]:
        return ([{"deidentified": True, "deidentification": {}, "byte_size": 1} for _ in range(data)]
                + [{"deidentified": True, "byte_size": 1} for _ in range(other)])

    validate_message_attachment_limits(checked(10, 11), limits)
    validate_message_attachment_limits(checked(25, GATE_CONTEXT_FILES), limits)
    for data, other in ((26, 0), (1, GATE_CONTEXT_FILES + 1)):
        with pytest.raises(AttachmentError) as caught:
            validate_message_attachment_limits(checked(data, other), limits)
        assert caught.value.code == "TOO_MANY_FILES"
    plain = [{"byte_size": 1} for _ in range(limits.max_files_per_message + 1)]
    with pytest.raises(AttachmentError):
        validate_message_attachment_limits(plain, limits)
    # the setting is kept within 1..100: the checker reads 0 as "not sent" and clamps above 100
    for raw, kept in (("0", 1), ("-5", 1), ("250", 100), ("25", 25)):
        monkeypatch.setenv("REPORT_AGENT_ATTACHMENT_MAX_GATE_DATA_FILES", raw)
        assert AttachmentLimits.from_env().max_gate_data_files == kept


# --- Key lease (contract 6) ----------------------------------------------------
#
# When the upload window opens, the app lends the plug the key of the provider the
# conversation's model runs on (PUT), and releases it when the window closes (DELETE).
# The key never reaches the browser, a log line, a response or an exception.

import logging
import traceback

from utils.upload_plug import (
    LeaseKey,
    UploadPlugError,
    lease_upload_key,
    release_upload_key,
)

FAKE_KEY = "FAKE-KEY-0001-lease-canary-7c1e"
LEASE_PATH = f"/v1/threads/{LEASE_THREAD}/lease"
APP_ORIGIN = {"Origin": "http://127.0.0.1:8080"}
UNSUPPORTED = (
    "LEASE_PROVIDER_UNSUPPORTED: The PHI checker can use only an Anthropic or Amazon Bedrock key. "
    "Add one in User > Add API key."
)
NO_KEY = "LEASE_NO_KEY: Add an Anthropic or Amazon Bedrock key in User > Add API key first."


class FakeLeasePlug:
    """The plug's lease routes: answers ``status`` (or raises ``error``) and records every request."""

    def __init__(self, status: int = 204, *, body: bytes = b"", error: Exception | None = None):
        self.status = status
        self.body = body
        self.error = error
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        if request.headers.get("authorization") != f"Bearer {SECRET}":
            return httpx.Response(401)
        return httpx.Response(self.status, content=self.body)


def _lease_client(
    plug: FakeLeasePlug,
    lease: LeaseKey | Exception | None = None,
    *,
    client: tuple[str, int] = ("127.0.0.1", 50000),
    base_url: str = "http://127.0.0.1:8080",
) -> tuple[TestClient, list[str]]:
    """A loopback client for an app whose resolver answers ``lease`` (a key, or an error to
    raise). Returns the client and the thread ids the resolver was asked for."""
    asked: list[str] = []

    def resolve(_identity, thread_id: str) -> LeaseKey:
        asked.append(thread_id)
        if isinstance(lease, Exception):
            raise lease
        return lease or LeaseKey(provider="anthropic", key=FAKE_KEY)

    settings = UploadPlugSettings(url=PLUG_URL, secret=SECRET, transport=httpx.MockTransport(plug))
    app = create_app(
        FakeRuntime(), provider_api_key="unused", upload_plug=settings, upload_plug_lease_key=resolve
    )
    return TestClient(app, base_url=base_url, client=client), asked


def _lease(client: TestClient, thread: str = LEASE_THREAD, headers: dict | None = None):
    return client.post("/api/upload-plug/lease", json={"thread_id": thread}, headers=headers or APP_ORIGIN)


def _release(client: TestClient, thread: str = LEASE_THREAD, headers: dict | None = None):
    return client.delete(f"/api/upload-plug/lease/{thread}", headers=headers or APP_ORIGIN)


@pytest.mark.parametrize(
    ("lease", "body"),
    [
        (LeaseKey(provider="anthropic", key=FAKE_KEY), {"provider": "anthropic", "key": FAKE_KEY}),
        (
            LeaseKey(provider="bedrock", key=FAKE_KEY, region="us-east-1"),
            {"provider": "bedrock", "key": FAKE_KEY, "region": "us-east-1"},
        ),
    ],
    ids=["anthropic", "bedrock"],
)
def test_lease_sends_the_exact_put_and_never_shows_the_key(caplog, lease, body) -> None:
    caplog.set_level(logging.DEBUG)
    plug = FakeLeasePlug()
    client, asked = _lease_client(plug, lease)

    response = _lease(client)

    assert response.status_code == 204
    assert response.content == b""
    assert asked == [LEASE_THREAD]
    [sent] = plug.requests
    assert sent.method == "PUT"
    assert str(sent.url) == PLUG_URL + LEASE_PATH  # no query string
    assert sent.headers["authorization"] == f"Bearer {SECRET}"
    assert sent.headers["x-gate-contract"] == "6"
    assert sent.headers["content-type"] == "application/json"
    assert json.loads(sent.content) == body  # the region only for Amazon Bedrock
    assert FAKE_KEY not in caplog.text
    assert FAKE_KEY not in response.text


def test_lease_key_is_not_in_its_repr() -> None:
    lease = LeaseKey(provider="bedrock", key=FAKE_KEY, region="us-east-1")
    assert FAKE_KEY not in repr(lease)
    assert FAKE_KEY not in str(lease)


@pytest.mark.parametrize(
    "fields",
    [
        {"provider": "openai", "key": FAKE_KEY},
        {"provider": "anthropic", "key": ""},
        {"provider": "bedrock", "key": FAKE_KEY},
        {"provider": "anthropic", "key": FAKE_KEY, "region": "us-east-1"},
    ],
    ids=["other-provider", "empty-key", "bedrock-without-region", "anthropic-with-region"],
)
def test_lease_key_refuses_a_bad_shape_without_naming_the_key(fields) -> None:
    with pytest.raises(ValueError) as caught:
        LeaseKey(**fields)
    assert FAKE_KEY not in str(caught.value)


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (UploadPlugError("LEASE_PROVIDER_UNSUPPORTED", UNSUPPORTED.split(": ", 1)[1]), UNSUPPORTED),
        (UploadPlugError("LEASE_NO_KEY", NO_KEY.split(": ", 1)[1]), NO_KEY),
    ],
    ids=["provider-unsupported", "no-key"],
)
def test_lease_with_no_usable_key_says_why_and_never_calls_the_plug(error, detail) -> None:
    plug = FakeLeasePlug()
    client, _asked = _lease_client(plug, error)
    response = _lease(client)
    assert response.status_code == 422
    assert response.json() == {"detail": detail}
    assert plug.requests == []


def test_lease_without_a_resolver_is_no_key() -> None:
    plug = FakeLeasePlug()
    settings = UploadPlugSettings(url=PLUG_URL, secret=SECRET, transport=httpx.MockTransport(plug))
    app = create_app(FakeRuntime(), provider_api_key="unused", upload_plug=settings)
    client = TestClient(app, base_url="http://127.0.0.1:8080", client=("127.0.0.1", 50000))
    response = _lease(client)
    assert (response.status_code, response.json()) == (422, {"detail": NO_KEY})
    assert plug.requests == []


KEYLIKE_BODY = f"region eu-west-9 not allowed for key {FAKE_KEY}".encode()


@pytest.mark.parametrize(
    ("plug", "status", "detail"),
    [
        (FakeLeasePlug(401), 422, "PLUG_REJECTED: the upload plug refused this app's credentials"),
        (FakeLeasePlug(403), 422, "PLUG_REJECTED: the upload plug refused this app's credentials"),
        (FakeLeasePlug(409, body=KEYLIKE_BODY), 422, "CONTRACT_MISMATCH: the upload plug uses a different contract version"),
        (FakeLeasePlug(422, body=KEYLIKE_BODY), 422, "PLUG_REJECTED: the upload plug refused the key lease"),
        (FakeLeasePlug(400), 422, "PLUG_REJECTED: the upload plug refused the key lease"),
        (FakeLeasePlug(404), 422, "PLUG_REJECTED: the upload plug refused the key lease"),
        (FakeLeasePlug(200), 422, "PLUG_REJECTED: the upload plug refused the key lease"),
        (FakeLeasePlug(307), 422, "PLUG_REJECTED: the upload plug refused the key lease"),
        (FakeLeasePlug(500, body=KEYLIKE_BODY), 502, "PLUG_UNREACHABLE: the upload plug could not be reached"),
        (FakeLeasePlug(502), 502, "PLUG_UNREACHABLE: the upload plug could not be reached"),
        (FakeLeasePlug(503), 502, "PLUG_UNREACHABLE: the upload plug could not be reached"),
        (FakeLeasePlug(504), 502, "PLUG_UNREACHABLE: the upload plug could not be reached"),
        (FakeLeasePlug(error=httpx.ConnectError(f"refused {FAKE_KEY}")), 502, "PLUG_UNREACHABLE: the upload plug could not be reached"),
        (FakeLeasePlug(error=httpx.ReadTimeout(f"slow {FAKE_KEY}")), 502, "PLUG_UNREACHABLE: the upload plug could not be reached"),
        # a transport that fails another way, with the key in its text
        (FakeLeasePlug(error=RuntimeError(f"boom {FAKE_KEY}")), 502, "PLUG_UNREACHABLE: the upload plug could not be reached"),
    ],
    ids=[
        "401", "403", "409", "422-region", "400", "404", "200-not-204", "redirect-not-followed",
        "500", "502", "503", "504", "connect-error", "timeout", "other-error",
    ],
)
def test_lease_plug_answers_map_to_fixed_codes(caplog, plug, status, detail) -> None:
    caplog.set_level(logging.DEBUG)
    client, _asked = _lease_client(plug)
    response = _lease(client)
    assert (response.status_code, response.json()) == (status, {"detail": detail})
    assert len(plug.requests) == 1  # one try, no redirect followed
    assert FAKE_KEY not in response.text
    assert FAKE_KEY not in caplog.text
    assert "eu-west-9" not in response.text  # nothing the plug wrote is passed on


def test_lease_failure_carries_no_request_and_no_key() -> None:
    # The httpx error holds the request, whose body holds the key: it must not be chained.
    plug = FakeLeasePlug(error=httpx.ConnectError(f"refused {FAKE_KEY}"))
    settings = UploadPlugSettings(url=PLUG_URL, secret=SECRET, transport=httpx.MockTransport(plug))
    with pytest.raises(UploadPlugError) as caught:
        lease_upload_key(settings, LEASE_THREAD, LeaseKey(provider="anthropic", key=FAKE_KEY))
    assert caught.value.code == "PLUG_UNREACHABLE"
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    assert FAKE_KEY not in "".join(traceback.format_exception(caught.value))


def test_lease_calls_refuse_an_id_the_app_did_not_make_before_any_request() -> None:
    plug = FakeLeasePlug()
    settings = UploadPlugSettings(url=PLUG_URL, secret=SECRET, transport=httpx.MockTransport(plug))
    for thread in ("../deliveries", THREAD_ID, LEASE_THREAD.upper(), LEASE_THREAD + "0"):
        with pytest.raises(UploadPlugError):
            lease_upload_key(settings, thread, LeaseKey(provider="anthropic", key=FAKE_KEY))
        with pytest.raises(UploadPlugError):
            release_upload_key(settings, thread)
    assert plug.requests == []


def test_lease_calls_use_a_short_timeout_and_no_proxy_settings(monkeypatch) -> None:
    seen: list[dict] = []
    real_client = httpx.Client

    def recording_client(**kwargs):
        seen.append(kwargs)
        return real_client(**kwargs)

    monkeypatch.setattr("utils.upload_plug.httpx.Client", recording_client)
    plug = FakeLeasePlug()
    settings = UploadPlugSettings(url=PLUG_URL, secret=SECRET, transport=httpx.MockTransport(plug))
    lease_upload_key(settings, LEASE_THREAD, LeaseKey(provider="anthropic", key=FAKE_KEY))
    release_upload_key(settings, LEASE_THREAD)
    assert [(k["timeout"], k["trust_env"], k["follow_redirects"]) for k in seen] == [(10.0, False, False)] * 2


@pytest.mark.parametrize(
    ("thread", "body", "headers", "status"),
    [
        ("other" * 6 + "ab", None, None, 404),  # not hex
        ("f" * 32, None, None, 404),  # well formed, not a conversation here
        (THREAD_ID, None, None, 404),  # a conversation, but not an id this app makes
        (None, {"thread_id": LEASE_THREAD, "key": FAKE_KEY}, None, 400),  # extra field
        (None, {"thread_id": 7}, None, 400),
        (None, [LEASE_THREAD], None, 400),
        (None, {"thread_id": LEASE_THREAD + " " * 1100}, None, 413),
        (None, "text", {"Content-Type": "text/plain"}, 415),
    ],
    ids=["not-hex", "unknown", "not-app-made", "extra-field", "not-text", "not-object", "too-large", "not-json"],
)
def test_lease_request_is_checked_before_the_plug_is_called(thread, body, headers, status) -> None:
    plug = FakeLeasePlug()
    client, asked = _lease_client(plug)
    if thread is not None:
        response = _lease(client, thread)
    elif isinstance(body, str):
        response = client.post("/api/upload-plug/lease", content=body, headers={**APP_ORIGIN, **headers})
    else:
        response = client.post("/api/upload-plug/lease", json=body, headers=APP_ORIGIN)
    assert response.status_code == status
    assert FAKE_KEY not in response.text
    assert asked == [] and plug.requests == []


GUARD_CASES = {
    "foreign-origin": ({"Origin": "http://evil.example"}, ("127.0.0.1", 50000), "http://127.0.0.1:8080"),
    "other-local-port": ({"Origin": "http://127.0.0.1:5173"}, ("127.0.0.1", 50000), "http://127.0.0.1:8080"),
    "rebinding-host": ({"Origin": "http://evil.example:8080"}, ("127.0.0.1", 50000), "http://evil.example:8080"),
    "remote-peer": (APP_ORIGIN, ("192.0.2.7", 50000), "http://127.0.0.1:8080"),
}


@pytest.mark.parametrize("case", sorted(GUARD_CASES))
@pytest.mark.parametrize("route", ["lease", "release"])
def test_lease_routes_refuse_foreign_pages_hosts_and_peers(case, route) -> None:
    headers, peer, base_url = GUARD_CASES[case]
    plug = FakeLeasePlug()
    client, asked = _lease_client(plug, client=peer, base_url=base_url)
    response = (_lease if route == "lease" else _release)(client, headers=headers)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "REQUEST_NOT_LOCAL"
    assert asked == [] and plug.requests == []


def test_lease_routes_admit_a_local_client_with_no_origin() -> None:
    plug = FakeLeasePlug()
    client, _asked = _lease_client(plug)
    assert client.post("/api/upload-plug/lease", json={"thread_id": LEASE_THREAD}).status_code == 204
    assert client.delete(f"/api/upload-plug/lease/{LEASE_THREAD}").status_code == 204


@pytest.mark.parametrize(
    "settings",
    [UploadPlugSettings(), UploadPlugSettings(required=True)],
    ids=["plug-off", "required-unconfigured"],
)
def test_lease_routes_are_404_without_a_plug(settings) -> None:
    app = create_app(FakeRuntime(), provider_api_key="unused", upload_plug=settings)
    client = TestClient(app, base_url="http://127.0.0.1:8080", client=("127.0.0.1", 50000))
    assert _lease(client).status_code == 404
    assert _release(client).status_code == 404


def test_release_sends_a_bare_delete_and_is_idempotent() -> None:
    plug = FakeLeasePlug()
    client, asked = _lease_client(plug)
    assert _release(client).status_code == 204
    assert _release(client).status_code == 204
    assert asked == []  # a release reads no key
    assert [(r.method, str(r.url), r.content) for r in plug.requests] == [("DELETE", PLUG_URL + LEASE_PATH, b"")] * 2
    assert all(r.headers["x-gate-contract"] == "6" for r in plug.requests)
    assert all(r.headers["authorization"] == f"Bearer {SECRET}" for r in plug.requests)


@pytest.mark.parametrize(
    "plug",
    [
        FakeLeasePlug(500, body=KEYLIKE_BODY),
        FakeLeasePlug(409),
        FakeLeasePlug(error=httpx.ConnectError("down")),
        FakeLeasePlug(error=RuntimeError("boom")),
    ],
    ids=["500", "409", "unreachable", "other-error"],
)
def test_release_never_fails_the_page_and_logs_one_line_without_ids(caplog, plug) -> None:
    caplog.set_level(logging.DEBUG, logger="api.server")
    client, _asked = _lease_client(plug)
    response = _release(client)
    assert response.status_code == 204
    lines = [r.getMessage() for r in caplog.records if r.name == "api.server"]
    assert len(lines) == 1 and lines[0].startswith("The upload checker did not confirm a key lease release")
    assert LEASE_THREAD not in lines[0] and SECRET not in lines[0]


def test_release_of_an_unknown_or_malformed_conversation_is_404_and_calls_no_plug() -> None:
    plug = FakeLeasePlug()
    client, _asked = _lease_client(plug)
    assert _release(client, "f" * 32).status_code == 404
    assert _release(client, THREAD_ID).status_code == 404
    assert plug.requests == []


# Which key is lent: the key of the provider the conversation's model runs on, read the way
# that model's own calls read it (api.app.upload_plug_lease_key).


def _profile(provider: str):
    from types import SimpleNamespace

    from utils.model_runtime_profiles import MODEL_RUNTIME_PROFILES

    if provider == "anthropic":
        return MODEL_RUNTIME_PROFILES["claude-sonnet-5"]
    if provider == "openai":
        return MODEL_RUNTIME_PROFILES["gpt-5.4"]
    if provider == "anthropic-keyless":
        # a registered Anthropic-style endpoint that names no key: the app would use a placeholder
        return SimpleNamespace(provider="anthropic", api_key_env="", api_key_required=False)
    # Bedrock, OpenRouter and compatible endpoints are registered at run time; the lease
    # reads only the provider of such a profile.
    env = {"bedrock": "BEDROCK_API_KEY"}.get(provider, "OTHER_KEY")
    return SimpleNamespace(provider=provider, api_key_env=env, api_key_required=True)


def _lent(profile, environ: dict) -> LeaseKey:
    from api.app import upload_plug_lease_key

    return upload_plug_lease_key(profile, environ)


OTHER_KEY = "FAKE-KEY-0002-other"


@pytest.mark.parametrize(
    ("environ", "key"),
    [
        ({"BEDROCK_API_KEY": FAKE_KEY, "BEDROCK_REGION": "eu-west-1"}, FAKE_KEY),
        ({"AWS_BEARER_TOKEN_BEDROCK": FAKE_KEY, "AWS_REGION": "eu-west-1"}, FAKE_KEY),
        # the app's own precedence: BEDROCK_API_KEY first, BEDROCK_REGION first
        (
            {"BEDROCK_API_KEY": FAKE_KEY, "AWS_BEARER_TOKEN_BEDROCK": OTHER_KEY, "BEDROCK_REGION": "eu-west-1", "AWS_REGION": "us-east-1"},
            FAKE_KEY,
        ),
    ],
    ids=["bedrock-api-key", "bearer-token-name", "precedence"],
)
def test_a_bedrock_conversation_lends_the_bedrock_key_and_region(environ, key) -> None:
    lease = _lent(_profile("bedrock"), environ)
    assert lease.body() == {"provider": "bedrock", "key": key, "region": "eu-west-1"}


def test_an_anthropic_conversation_lends_the_anthropic_key() -> None:
    environ = {"ANTHROPIC_API_KEY": FAKE_KEY, "BEDROCK_API_KEY": OTHER_KEY, "BEDROCK_REGION": "us-east-1"}
    assert _lent(_profile("anthropic"), environ).body() == {"provider": "anthropic", "key": FAKE_KEY}


@pytest.mark.parametrize("provider", ["openai", "openrouter", "openai_compatible"])
def test_another_provider_is_unsupported_even_with_an_anthropic_key_saved(provider) -> None:
    environ = {"OTHER_KEY": OTHER_KEY, "ANTHROPIC_API_KEY": FAKE_KEY}
    with pytest.raises(UploadPlugError) as caught:
        _lent(_profile(provider), environ)
    assert (caught.value.code, f"{caught.value.code}: {caught.value.message}") == ("LEASE_PROVIDER_UNSUPPORTED", UNSUPPORTED)


@pytest.mark.parametrize(
    ("provider", "environ"),
    [
        (None, {"ANTHROPIC_API_KEY": FAKE_KEY}),  # the conversation's model has no usable key
        ("anthropic", {}),
        ("anthropic", {"ANTHROPIC_API_KEY": "   "}),
        ("anthropic-keyless", {"ANTHROPIC_API_KEY": FAKE_KEY}),
        ("bedrock", {"BEDROCK_REGION": "us-east-1"}),
        ("bedrock", {"BEDROCK_API_KEY": FAKE_KEY}),  # no region
        ("bedrock", {"BEDROCK_API_KEY": FAKE_KEY, "BEDROCK_REGION": "not a region"}),
    ],
    ids=["model-not-usable", "anthropic-missing", "anthropic-blank", "anthropic-placeholder", "bedrock-missing", "bedrock-no-region", "bedrock-bad-region"],
)
def test_no_usable_key_is_no_key(monkeypatch, provider, environ) -> None:
    # A key in the process environment is never a fallback: only the app's own mapping counts.
    monkeypatch.setenv("ANTHROPIC_API_KEY", OTHER_KEY)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", OTHER_KEY)
    with pytest.raises(UploadPlugError) as caught:
        _lent(_profile(provider) if provider else None, environ)
    assert f"{caught.value.code}: {caught.value.message}" == NO_KEY
    assert caught.value.__context__ is None or FAKE_KEY not in str(caught.value.__context__)

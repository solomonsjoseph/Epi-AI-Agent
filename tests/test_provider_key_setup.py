"""Provider key setup shared by the terminal menu and the web key screen.

Covers the Amazon Bedrock key and region, the OpenAI, Anthropic and
OpenRouter keys, and the compatible endpoint choice.

Every key here is a generated fake carrying CANARY. No test talks to a
provider: the Bedrock client is replaced by stubs, the key checks by fake
verifiers, and an autouse fixture makes the real clients and checks raise.
Assertions compare digests or booleans, never the key, so a failing test
cannot print a key either.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
from pathlib import Path
import random
import stat
import subprocess
import threading
from types import SimpleNamespace
from urllib.parse import quote

from dotenv import dotenv_values
import httpx
import keyring
import keyring.backend
import keyring.backends.chainer
import keyring.backends.fail
import keyring.backends.null
import keyring.errors
import pytest
from starlette.testclient import TestClient

from api.app import build_application
from api.auth import LOCAL_REQUEST_IDENTITY
from api.runtime import ModelReplacementRequiredError, ReportAgentApiRuntime
import utils.bedrock
from utils.bedrock import BedrockSettings, discover_bedrock_profiles
from utils.model_runtime_profiles import MODEL_RUNTIME_PROFILES
from utils.model_availability import setup_required_availability
from tools.execution_policy import validate_generated_code
from epi_agent.runtimes.python.local_process import _child_environment
from utils.keychain_store import (
    APPROVED_BACKEND_MODULES,
    STALE_KEYCHAIN_NOTICE,
    TOMBSTONES_ENV,
    ENVIRONMENT_MESSAGE,
    FILE_CHOSEN_MESSAGE,
    FILE_FALLBACK_MESSAGE,
    KEYCHAIN_MESSAGE,
    KeychainKeyStore,
    open_key_store,
    select_key_store,
)
from utils.provider_setup import (
    DotenvKeyStore,
    KeyStore,
    ProviderSetupError,
    remove_bedrock,
    remove_provider_key,
    verify_and_save_bedrock,
    verify_and_save_provider_key,
)
import utils.provider_startup
from utils.provider_startup import DiscoveredModelMetadata, ProviderCredentialError
from utils.upload_plug import UploadPlugSettings
import run_fastapi


CANARY = "CANARYQX7"
# The real client constructor, kept before the autouse fixture disables it.
REAL_BEDROCK_CLIENT = utils.bedrock._client
# The real key checks, kept before the autouse fixture disables them.
_PROVIDER_CHECKS = (
    "verify_provider_credential",
    "verify_openai_credentials",
    "verify_anthropic_credentials",
    "verify_openrouter_credentials",
    "discover_openai_compatible_models",
)
REAL_PROVIDER_CHECKS = {name: getattr(utils.provider_startup, name) for name in _PROVIDER_CHECKS}
_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def fake_key(length: int, seed: int = 0) -> str:
    prefix = f"bedrock-api-key-{CANARY}"
    rng = random.Random(seed)
    body = "".join(rng.choice(_ALPHABET) for _ in range(length - len(prefix) - 2))
    return prefix + body + "=="


def fake_provider_key(length: int = 164, seed: int = 0, prefix: str = "good") -> str:
    """An OpenAI-style fake key; FakeVerifier accepts it only with the "good" prefix."""
    head = f"{prefix}-sk-{CANARY}-"
    rng = random.Random(seed)
    return head + "".join(rng.choice(_ALPHABET[:62] + "_-") for _ in range(length - len(head)))


class FakeVerifier:
    """Stands in for verify_provider_credential; records key digests only.

    A key starting with "good-" passes. Any other key fails with ``kind``, in a
    ProviderCredentialError whose text carries the key, as a hostile client
    library might.
    """

    def __init__(self, kind: str = "authentication") -> None:
        self.kind = kind
        self.calls: list[tuple[str, str, str | None]] = []

    def __call__(self, provider, key, *, base_url=None):
        self.calls.append((provider, digest(key), base_url))
        if not key.startswith("good-"):
            if self.kind == "unexpected":
                raise RuntimeError(f"request failed for Authorization: Bearer {key}")
            raise ProviderCredentialError(self.kind, f"rejected {key}")


class FakeCompatibleDiscoverer:
    """Stands in for discover_openai_compatible_models; serves fixed model ids."""

    def __init__(self, model_ids=("qwen3",), error: Exception | None = None) -> None:
        self.model_ids = model_ids
        self.error = error
        self.calls: list[str] = []

    def __call__(self, key, *, base_url):
        self.calls.append(base_url)
        if self.error is not None:
            raise self.error
        return tuple(DiscoveredModelMetadata(model_id=model_id) for model_id in self.model_ids)


def digest(value: object) -> str:
    return hashlib.sha256(str(value).encode()).hexdigest()[:12]


class StubBedrockClient:
    """Answers the two catalog calls discovery makes, with one Nova model."""

    def list_foundation_models(self, **_kwargs):
        return {
            "modelSummaries": [
                {
                    "modelId": "amazon.nova-micro-v1:0",
                    "modelName": "Nova Micro",
                    "responseStreamingSupported": True,
                    "inputModalities": ["TEXT"],
                    "outputModalities": ["TEXT"],
                    "inferenceTypesSupported": ["ON_DEMAND"],
                }
            ]
        }

    def list_inference_profiles(self, **_kwargs):
        return {"inferenceProfileSummaries": []}


class RecordingDiscoverer:
    """Runs the real discovery code against the stub; records key digests only."""

    def __init__(self) -> None:
        self.key_digests: list[str] = []

    def __call__(self, environ):
        self.key_digests.append(digest(environ.get("BEDROCK_API_KEY")))
        return discover_bedrock_profiles(environ, client=StubBedrockClient())


def raising_discoverer(make_error):
    def discover(environ):
        raise make_error(environ["BEDROCK_API_KEY"])
    return discover


class HostileClient(StubBedrockClient):
    def __init__(self, key: str) -> None:
        self.key = key

    def list_foundation_models(self, **_kwargs):
        raise RuntimeError(f"request failed for Authorization: Bearer {self.key}")


def _endpoint_error(key: str) -> Exception:
    from botocore.exceptions import EndpointConnectionError

    return EndpointConnectionError(endpoint_url=f"https://bedrock.example/{key}")


FAILURE_DISCOVERERS = {
    "credential_error_text_has_key": raising_discoverer(
        lambda key: ProviderCredentialError("PROVIDER_AUTHENTICATION_FAILED", f"bad key {key}")
    ),
    "value_error_text_has_key": raising_discoverer(lambda key: ValueError(f"cannot use {key}")),
    "credential_error_text_has_key_fragment": raising_discoverer(
        lambda key: ProviderCredentialError("PROVIDER_AUTHENTICATION_FAILED", f"token starts {key[:60]}")
    ),
    "value_error_text_has_url_encoded_key": raising_discoverer(lambda key: ValueError(quote(key, safe=""))),
    "unexpected_error_text_has_key": raising_discoverer(lambda key: RuntimeError(f"boom {key}")),
    "client_error_text_has_key": lambda env: discover_bedrock_profiles(
        env, client=HostileClient(env["BEDROCK_API_KEY"])
    ),
    "network_error": lambda env: discover_bedrock_profiles(
        env, client=type("C", (), {"list_foundation_models": lambda self, **_: (_ for _ in ()).throw(_endpoint_error(env["BEDROCK_API_KEY"]))})()
    ),
    "no_supported_models": lambda env: {},
}


@pytest.fixture(autouse=True)
def no_real_aws(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("a test tried to build a real Bedrock client")

    monkeypatch.setattr("utils.bedrock._client", refuse)
    # The real OpenAI, Anthropic, OpenRouter and endpoint checks call the network.
    for name in _PROVIDER_CHECKS:
        monkeypatch.setattr(utils.provider_startup, name, refuse)
    for name in (
        "BEDROCK_API_KEY",
        "AWS_BEARER_TOKEN_BEDROCK",
        "BEDROCK_REGION",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "REPORT_AGENT_CONTAINER",
        "REPORT_AGENT_KEY_STORE",
        "REPORT_AGENT_KEYCHAIN_SERVICE",
    ):
        monkeypatch.delenv(name, raising=False)
    # Never the real OS keychain: keyring's own lookup finds the fail backend,
    # and keychain tests pass a FakeKeyring explicitly.
    previous_keyring = keyring.get_keyring()
    keyring.set_keyring(keyring.backends.fail.Keyring())
    yield
    keyring.set_keyring(previous_keyring)


def saved_env(root: Path) -> dict[str, str | None]:
    """Every line of the project .env: only for tests of the .env backend itself."""
    path = root / ".env"
    return dict(dotenv_values(path)) if path.exists() else {}


def stored(root: Path, name: str) -> str | None:
    """What the app's key store holds for ``name``, read through the KeyStore interface."""
    return DotenvKeyStore(root).get(name)


# --- shared verify-and-save function ----------------------------------------


# The .env backend (DotenvKeyStore): file format, old lines and mode 600.
# Literal limits, not the imported constant, so a changed constant fails here.
@pytest.mark.parametrize("old_env", ["none", "old_key_lines"])
@pytest.mark.parametrize("length", [1023, 1024, 1025, 2288, 5000, 8192])
def test_accepts_long_keys_and_round_trips_them_through_dotenv(tmp_path, length, old_env):
    key = fake_key(length)
    old_key = fake_key(300, seed=9)
    if old_env == "old_key_lines":
        # A hand-written .env: the old key twice (once exported) and a spaced region.
        (tmp_path / ".env").write_text(
            f"OTHER=1\nexport BEDROCK_API_KEY={old_key}\n  BEDROCK_REGION = eu-west-1\nBEDROCK_API_KEY={old_key}\n"
        )
    environ: dict[str, str] = {}
    discoverer = RecordingDiscoverer()

    result = verify_and_save_bedrock(
        key, "us-east-1", store=DotenvKeyStore(tmp_path), environ=environ, discoverer=discoverer,
    )

    saved = saved_env(tmp_path)
    env_text = (tmp_path / ".env").read_text()
    old_key_left = old_key in env_text
    assert not old_key_left, "saving a new key left the old key in .env"
    assert (env_text.count("BEDROCK_API_KEY"), env_text.count("BEDROCK_REGION")) == (1, 1)
    assert discoverer.key_digests == [digest(key)]
    assert digest(saved.get("BEDROCK_API_KEY")) == digest(key)
    assert saved.get("BEDROCK_REGION") == "us-east-1"
    assert set(saved) == {"BEDROCK_API_KEY", "BEDROCK_REGION"} | ({"OTHER"} if old_env != "none" else set())
    assert digest(environ.get("BEDROCK_API_KEY")) == digest(key)
    assert "bedrock:amazon.nova-micro-v1:0" in result.profiles
    assert (tmp_path / ".env").stat().st_mode & 0o777 == 0o600
    leaked = CANARY in repr(result)
    assert not leaked, "the setup result repr contains the key"


KEY_PROVIDERS = ["bedrock", "openai", "anthropic", "openrouter"]


@pytest.mark.parametrize("provider", KEY_PROVIDERS)
@pytest.mark.parametrize("length", [8193, 20_000])
def test_rejects_keys_over_the_cap_without_verifying_or_saving(tmp_path, length, provider):
    calls: list = []
    with pytest.raises(ProviderSetupError) as caught:
        if provider == "bedrock":
            discoverer = RecordingDiscoverer()
            calls = discoverer.key_digests
            verify_and_save_bedrock(
                fake_key(length), "us-east-1", store=DotenvKeyStore(tmp_path), environ={}, discoverer=discoverer,
            )
        else:
            verifier = FakeVerifier()
            calls = verifier.calls
            verify_and_save_provider_key(
                provider, fake_provider_key(length), store=DotenvKeyStore(tmp_path), environ={}, verifier=verifier,
            )
    assert caught.value.code == "KEY_TOO_LONG"
    assert caught.value.field == "api_key"
    assert calls == []
    assert not (tmp_path / ".env").exists()


@pytest.mark.parametrize(
    "inserted",
    ["\n", "\r", "\r\n", "\x00", "\x0b", "\x0c", "\x1c", "\x1e", "\x7f", "\x85", chr(0x2028),
     chr(0x2029), " ", "\t", "$", "#", '"', "'", "\\", chr(0xE9)],
    ids=lambda value: f"U+{ord(value[0]):04X}x{len(value)}",
)
@pytest.mark.parametrize("provider", KEY_PROVIDERS)
def test_rejects_characters_that_could_break_or_inject_env_lines(tmp_path, inserted, provider):
    key = fake_key(2288) if provider == "bedrock" else fake_provider_key(164)
    tampered = key[:100] + inserted + "OTHER_SETTING=1" + key[100:]
    environ = {"KEEP": "1"}
    recorder = FakeVerifier()
    discoverer = RecordingDiscoverer()

    with pytest.raises(ProviderSetupError) as caught:
        if provider == "bedrock":
            verify_and_save_bedrock(
                tampered, "us-east-1", store=DotenvKeyStore(tmp_path), environ=environ, discoverer=discoverer,
            )
        else:
            verify_and_save_provider_key(
                provider, tampered, store=DotenvKeyStore(tmp_path), environ=environ, verifier=recorder,
            )

    assert caught.value.code == "KEY_INVALID_CHARACTERS"
    leaked = CANARY in str(caught.value)
    assert not leaked, "the error message contains the key"
    assert (discoverer.key_digests, recorder.calls) == ([], [])
    assert environ == {"KEEP": "1"}
    assert not (tmp_path / ".env").exists()


@pytest.mark.parametrize(
    ("region", "code"),
    [
        ("", "REGION_MISSING"),
        (None, "REGION_MISSING"),
        ("US-EAST-1", "REGION_INVALID"),
        ("us-east-1\nBEDROCK_API_KEY=x", "REGION_INVALID"),
        ("us-east-1#", "REGION_INVALID"),
        ("../../etc", "REGION_INVALID"),
        ("us-east-" + "1" * 40, "REGION_INVALID"),
        ("us-east-" + chr(0x0661), "REGION_INVALID"),
    ],
    ids=lambda value: repr(value).encode("ascii", "backslashreplace").decode() if isinstance(value, str) else str(value),
)
def test_rejects_bad_regions_before_verifying(tmp_path, region, code):
    discoverer = RecordingDiscoverer()
    with pytest.raises(ProviderSetupError) as caught:
        verify_and_save_bedrock(
            fake_key(2288), region, store=DotenvKeyStore(tmp_path), environ={}, discoverer=discoverer,
        )
    assert caught.value.code == code
    assert caught.value.field == "region"
    assert discoverer.key_digests == []
    assert not (tmp_path / ".env").exists()


def test_strips_pasted_whitespace_and_quotes(tmp_path):
    key = fake_key(2288)
    verify_and_save_bedrock(
        f'  "{key}"\n', " eu-west-1 ", store=DotenvKeyStore(tmp_path), environ={}, discoverer=RecordingDiscoverer(),
    )
    assert digest(stored(tmp_path, "BEDROCK_API_KEY")) == digest(key)
    assert stored(tmp_path, "BEDROCK_REGION") == "eu-west-1"


# ProviderCredentialError kinds the real checks raise, plus a hostile client error.
KEY_FAILURE_CODES = {
    "authentication": "PROVIDER_AUTHENTICATION_FAILED",
    "authorization": "PROVIDER_ACCESS_DENIED",
    "credits": "PROVIDER_NO_CREDITS",
    "temporary": "PROVIDER_RATE_LIMITED",
    "network": "PROVIDER_CONNECTION_FAILED",
    "provider": "VERIFY_FAILED",
    "unexpected": "VERIFY_FAILED",
}


@pytest.mark.parametrize(
    "failure",
    sorted(FAILURE_DISCOVERERS)
    + [f"{provider}:{kind}" for provider in ("openai", "anthropic", "openrouter") for kind in sorted(KEY_FAILURE_CODES)],
)
def test_failed_verification_saves_nothing_and_never_repeats_the_key(tmp_path, caplog, failure):
    environ = {"KEEP": "1"}
    caplog.set_level(logging.DEBUG)
    provider, _, kind = failure.partition(":")

    with pytest.raises(ProviderSetupError) as caught:
        if kind:
            key = fake_provider_key(164, prefix="bad")
            verify_and_save_provider_key(
                provider, key, store=DotenvKeyStore(tmp_path), environ=environ, verifier=FakeVerifier(kind),
            )
        else:
            key = fake_key(2288)
            verify_and_save_bedrock(
                key, "us-east-1", store=DotenvKeyStore(tmp_path), environ=environ,
                discoverer=FAILURE_DISCOVERERS[failure],
            )

    if kind:
        assert caught.value.code == KEY_FAILURE_CODES[kind]

    error_text = f"{caught.value} {caught.value.as_detail()} {caught.value!r}"
    leaked_in_error = CANARY in error_text or key[-24:] in error_text
    leaked_in_log = CANARY in caplog.text
    assert not leaked_in_error, "the error contains the key"
    assert not leaked_in_log, "a log line contains the key"
    # A chained original error would carry the key into a printed traceback.
    hides_original = caught.value.__context__ is None or caught.value.__suppress_context__
    assert caught.value.__cause__ is None
    assert hides_original
    assert environ == {"KEEP": "1"}
    assert not (tmp_path / ".env").exists()


class _RawBody:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def stream(self, **_kwargs):
        yield self._body


def test_botocore_debug_logging_never_records_the_key_during_verification(tmp_path, caplog, monkeypatch):
    from botocore.awsrequest import AWSResponse

    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    key = fake_key(2288)
    bodies = {
        "/foundation-models": StubBedrockClient().list_foundation_models(),
        "/inference-profiles": StubBedrockClient().list_inference_profiles(),
    }
    sent: list[str] = []

    def answer_without_network(request, **_kwargs):
        path = request.url.split("amazonaws.com", 1)[1].split("?", 1)[0]
        sent.append(path)
        body = json.dumps(bodies[path]).encode()
        return AWSResponse(request.url, 200, {"Content-Type": "application/json"}, _RawBody(body))

    client = REAL_BEDROCK_CLIENT(BedrockSettings(key, "us-east-1"))
    client.meta.events.register("before-send.bedrock", answer_without_network)
    caplog.set_level(logging.DEBUG)
    for name in ("botocore", "urllib3", "httpx", "httpcore"):
        monkeypatch.setattr(logging.getLogger(name), "level", logging.DEBUG)

    result = verify_and_save_bedrock(
        key, "us-east-1", store=DotenvKeyStore(tmp_path), environ={},
        discoverer=lambda env: discover_bedrock_profiles(env, client=client),
    )

    assert sent == ["/foundation-models", "/inference-profiles"]
    assert "bedrock:amazon.nova-micro-v1:0" in result.profiles
    leaked = CANARY in caplog.text
    assert not leaked, "a botocore DEBUG log line contains the key"
    assert logging.getLogger("botocore").level == logging.DEBUG


@pytest.mark.parametrize("app_env_has_bedrock", [True, False])
def test_remove_clears_every_bedrock_setting_and_keeps_others(tmp_path, app_env_has_bedrock):
    """Every .env assignment form goes; in config/app.env only this app's copies go.

    The app.env key equals the .env key being removed (a copy this app made),
    so it is stripped; its region differs from the .env region, so it stays.
    """
    # Every form python-dotenv loads: plain, export, spaces around "=", a quoted key.
    (tmp_path / ".env").write_text(
        "OTHER=1\nBEDROCK_API_KEY=x\nexport AWS_BEARER_TOKEN_BEDROCK=y\n"
        "export BEDROCK_REGION=us-east-1\n  export   BEDROCK_API_KEY = w\n'BEDROCK_REGION'=us-west-2\n"
    )
    # config/app.env is loaded at startup too, so a key left there would return.
    app_env = tmp_path / "config" / "app.env"
    app_env.parent.mkdir()
    shared = "# shared defaults\nSHARED=1\n"
    app_env.write_text(shared + ("export BEDROCK_API_KEY=w\nBEDROCK_REGION=eu-west-1\n" if app_env_has_bedrock else ""))
    app_env.chmod(0o644)
    loaded_before = set(saved_env(tmp_path)) | set(dotenv_values(app_env))
    # The values in use are the last .env assignments, as the loader reads them.
    environ = {"OTHER": "1", "BEDROCK_API_KEY": "w", "AWS_BEARER_TOKEN_BEDROCK": "y", "BEDROCK_REGION": "us-west-2"}

    remove_bedrock(store=DotenvKeyStore(tmp_path), environ=environ)

    assert {"BEDROCK_API_KEY", "AWS_BEARER_TOKEN_BEDROCK", "BEDROCK_REGION"} <= loaded_before
    assert environ == {"OTHER": "1"}
    assert saved_env(tmp_path) == {"OTHER": "1"}
    assert dotenv_values(app_env) == ({"SHARED": "1", "BEDROCK_REGION": "eu-west-1"} if app_env_has_bedrock else {"SHARED": "1"})
    if app_env_has_bedrock:
        # Our copy of the key is gone; every other line stays byte for byte.
        assert app_env.read_text() == shared + "BEDROCK_REGION=eu-west-1\n"
    if not app_env_has_bedrock:
        # Nothing to remove: the shared defaults file is left exactly as it was.
        assert app_env.read_text() == shared
        assert app_env.stat().st_mode & 0o777 == 0o644


# --- terminal menu uses the same function -----------------------------------


def _terminal(answers):
    queue = list(answers)
    return lambda _prompt: queue.pop(0)


def test_terminal_option_9_saves_a_2288_character_key_through_the_shared_function(tmp_path):
    key = fake_key(2288)
    environ: dict[str, str] = {}
    output: list[str] = []
    discoverer = RecordingDiscoverer()

    availability = run_fastapi.configure_and_verify_providers(
        project_root=tmp_path,
        environ=environ,
        input_fn=_terminal(["9", "ap-south-1"]),
        getpass_fn=_terminal([key]),
        output_fn=output.append,
        bedrock_discoverer=discoverer,
    )

    assert digest(stored(tmp_path, "BEDROCK_API_KEY")) == digest(key)
    assert availability.default_model_id == "bedrock:amazon.nova-micro-v1:0"
    assert "Amazon Bedrock key and region verified and saved." in output[0]
    leaked = any(CANARY in line for line in output)
    assert not leaked, "terminal output contains the key"


def test_terminal_option_9_reports_a_bad_region_then_option_11_starts_web_setup(tmp_path):
    key = fake_key(2288)
    output: list[str] = []

    availability = run_fastapi.configure_and_verify_providers(
        project_root=tmp_path,
        environ={},
        input_fn=_terminal(["9", "Not A Region", "11"]),
        getpass_fn=_terminal([key]),
        output_fn=output.append,
        bedrock_discoverer=RecordingDiscoverer(),
    )

    assert availability.setup_required
    assert output[0] == "Amazon Bedrock setup failed: Enter an AWS region name such as us-east-1."
    assert "web page" in output[1]
    assert not (tmp_path / ".env").exists()
    leaked = any(CANARY in line for line in output)
    assert not leaked, "terminal output contains the key"


def test_terminal_option_10_removes_bedrock_through_the_shared_function(tmp_path):
    (tmp_path / ".env").write_text("BEDROCK_API_KEY=x\nBEDROCK_REGION=us-east-1\nOPENAI_API_KEY=o\n")
    environ = {"BEDROCK_API_KEY": "x", "BEDROCK_REGION": "us-east-1", "OPENAI_API_KEY": "o"}

    run_fastapi.configure_and_verify_providers(
        project_root=tmp_path,
        environ=environ,
        input_fn=_terminal(["10"]),
        getpass_fn=_terminal([]),
        output_fn=lambda _line: None,
        verifier=lambda *_args, **_kwargs: None,
        force=True,
    )

    assert "BEDROCK_API_KEY" not in environ
    assert (stored(tmp_path, "BEDROCK_API_KEY"), stored(tmp_path, "OPENAI_API_KEY")) == (None, "o")


def test_no_provider_menu_hides_web_setup_inside_a_container(tmp_path):
    prompts: list[str] = []

    def answer(prompt: str) -> str:
        prompts.append(prompt)
        raise EOFError

    with pytest.raises(run_fastapi.StartupConfigurationError):
        run_fastapi.configure_and_verify_providers(
            project_root=tmp_path,
            environ={"REPORT_AGENT_CONTAINER": "1"},
            input_fn=answer,
            output_fn=lambda _line: None,
        )
    assert "11." not in prompts[0]


@pytest.mark.parametrize("container", [False, True])
def test_expired_saved_key_starts_the_key_screen_natively_and_fails_in_a_container(tmp_path, container):
    key = fake_key(2288)
    environ = {"BEDROCK_API_KEY": key, "BEDROCK_REGION": "us-east-1"}
    if container:
        environ["REPORT_AGENT_CONTAINER"] = "1"
    output: list[str] = []
    expired = raising_discoverer(
        lambda _key: ProviderCredentialError("PROVIDER_AUTHENTICATION_FAILED", "Amazon Bedrock rejected the credentials.")
    )

    if container:
        with pytest.raises(run_fastapi.StartupConfigurationError):
            run_fastapi.configure_and_verify_providers(
                project_root=tmp_path, environ=environ, output_fn=output.append, bedrock_discoverer=expired,
            )
    else:
        availability = run_fastapi.configure_and_verify_providers(
            project_root=tmp_path, environ=environ, output_fn=output.append, bedrock_discoverer=expired,
        )
        assert availability.setup_required
        assert "replace the Amazon Bedrock key" in output[-1]
    leaked = any(CANARY in line for line in output)
    assert not leaked, "terminal output contains the key"


# --- web key screen routes ---------------------------------------------------


def _app_environ(root: Path, **extra: str) -> dict[str, str]:
    (root / "rt").mkdir(exist_ok=True)
    return {
        "REPORT_AGENT_RUNTIME_ROOT": str(root / "rt"),
        "REPORT_AGENT_STUDY_ROOT": str(root / "st"),
        "REPORT_AGENT_STATIC_DIR": str(root / "static"),
        "REPORT_AGENT_CHECKPOINT_DB_PATH": str(root / "rt" / "db.sqlite"),
        **extra,
    }


@pytest.fixture
def web(tmp_path):
    def make(*, discoverer=None, verifier=None, compatible_discoverer=None, key_store=None, upload_plug=None, **extra: str):
        environ = _app_environ(tmp_path, **extra)
        app = build_application(
            environ=environ,
            model_availability=setup_required_availability(environ),
            project_root=tmp_path,
            bedrock_discoverer=discoverer or RecordingDiscoverer(),
            provider_verifier=verifier or FakeVerifier(),
            compatible_discoverer=compatible_discoverer or FakeCompatibleDiscoverer(),
            key_store=key_store,
            upload_plug=upload_plug,
        )
        client = TestClient(app, base_url="http://127.0.0.1:8080", client=("127.0.0.1", 50000))
        return client, environ

    return make


SAME_ORIGIN = {"Origin": "http://127.0.0.1:8080"}


class LeasePlug:
    """The upload checker's lease route (contract 6): records each PUT body, answers 204."""

    def __init__(self) -> None:
        self.bodies: list[dict] = []
        self.settings = UploadPlugSettings(
            url="http://127.0.0.1:8090", secret="s" * 40, transport=httpx.MockTransport(self)
        )

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.read()))
        return httpx.Response(204)


def _new_conversation(client) -> str:
    created = client.post("/api/threads")
    assert created.status_code == 200, created.text
    return created.json()["thread_id"]


def _open_upload_window(client, thread_id: str) -> "httpx.Response":
    """The app lends the plug a key for this conversation's upload window, or says why not."""
    return client.post("/api/upload-plug/lease", json={"thread_id": thread_id}, headers=SAME_ORIGIN)


LEASE_NO_KEY = "LEASE_NO_KEY: Add an Anthropic or Amazon Bedrock key in User > Add API key first."


def _padded_body(key: str, size: int) -> bytes:
    """A valid key request padded with JSON whitespace to exactly ``size`` bytes."""
    body = json.dumps({"api_key": key, "region": "us-east-1"}).encode()
    padded = body + b" " * (size - len(body))
    assert len(padded) == size
    return padded


@pytest.mark.parametrize(
    ("key_length", "body_size"),
    [(2288, None), (8192, None), (8192, 16384)],
    ids=["key_2288", "key_8192", "key_8192_body_16384_bytes"],
)
def test_key_screen_starts_with_no_model_then_save_and_remove_refresh_the_model_list(web, tmp_path, caplog, key_length, body_size):
    plug = LeasePlug()
    client, environ = web(upload_plug=plug.settings)
    key = fake_key(key_length)
    if body_size is None:
        save_request = {"json": {"api_key": key, "region": "us-east-1"}, "headers": SAME_ORIGIN}
    else:
        content = _padded_body(key, body_size)
        assert len(content) == 16384
        save_request = {"content": content, "headers": {**SAME_ORIGIN, "Content-Type": "application/json"}}
    caplog.set_level(logging.DEBUG)

    status = client.get("/api/providers/status")
    options = client.get("/api/runtime/options")
    assert status.status_code == 200
    assert status.json()["setup_required"] is True
    assert options.status_code == 200
    assert options.json()["models"] == []

    saved = client.post("/api/providers/bedrock", **save_request)

    assert saved.status_code == 200
    body = saved.json()
    assert (body["setup_required"], body["web_setup_available"]) == (False, True)
    assert body["bedrock"] == {"configured": True, "region": "us-east-1", "state": "working", "source": "app store", "stored_in": "file", "region_source": "app store"}
    assert {name: row["state"] for name, row in body["providers"].items()} == {
        "openai": "not_set", "anthropic": "not_set", "openrouter": "not_set",
    }
    status_after = client.get("/api/providers/status")
    options_after = client.get("/api/runtime/options")
    leaked = any(CANARY in text for text in (saved.text, status_after.text, options_after.text, caplog.text))
    assert not leaked, "a response or log line on the success path contains the key"
    model_ids = [model["id"] for model in options_after.json()["models"]]
    assert model_ids == ["bedrock:amazon.nova-micro-v1:0"]
    assert client.get("/api/runtime/options").json()["defaults"]["model_name"] == "bedrock:amazon.nova-micro-v1:0"
    assert digest(stored(tmp_path, "BEDROCK_API_KEY")) == digest(key)
    assert digest(environ.get("BEDROCK_API_KEY")) == digest(key)
    # The upload checker borrows the saved key and region for the window (contract 6).
    thread_id = _new_conversation(client)
    lease = _open_upload_window(client, thread_id)
    assert (lease.status_code, lease.content) == (204, b"")
    assert [(body["provider"], digest(body["key"]), body["region"]) for body in plug.bodies] == [
        ("bedrock", digest(key), "us-east-1")
    ]
    assert CANARY not in lease.text and CANARY not in caplog.text
    app_env = tmp_path / "config" / "app.env"
    app_env.parent.mkdir()
    # A copy of the saved region (ours) and a shared setting that differs.
    app_env.write_text("SHARED=1\nexport BEDROCK_REGION=us-east-1\nAWS_BEARER_TOKEN_BEDROCK=shared-token\n")

    removed = client.delete("/api/providers/bedrock", headers=SAME_ORIGIN)

    assert dotenv_values(app_env) == {"SHARED": "1", "AWS_BEARER_TOKEN_BEDROCK": "shared-token"}
    assert app_env.read_text() == "SHARED=1\nAWS_BEARER_TOKEN_BEDROCK=shared-token\n"
    assert removed.status_code == 200
    assert removed.json()["setup_required"] is True
    assert removed.json()["bedrock"]["configured"] is False
    assert client.get("/api/runtime/options").json()["models"] == []
    assert stored(tmp_path, "BEDROCK_API_KEY") is None
    assert "BEDROCK_API_KEY" not in environ
    # A removed key counts at the next window open: nothing is lent.
    assert _open_upload_window(client, thread_id).json() == {"detail": LEASE_NO_KEY}
    assert len(plug.bodies) == 1


def _key_requests(key: str) -> dict[str, dict]:
    return {
        "missing_region": {"json": {"api_key": key}},
        "over_cap_key": {"json": {"api_key": fake_key(8193), "region": "us-east-1"}},
        "embedded_newline": {"json": {"api_key": key[:50] + "\nX=1\n" + key[50:], "region": "us-east-1"}},
        "key_wrong_type": {"json": {"api_key": [key], "region": "us-east-1"}},
        "region_wrong_type": {"json": {"api_key": key, "region": {"value": key}}},
        "region_carries_key": {"json": {"api_key": key, "region": key}},
        "malformed_json": {"content": '{"api_key": "' + key + '", "region": ', "headers": {"Content-Type": "application/json"}},
        "not_an_object": {"json": [key, "us-east-1"]},
        "body_over_limit": {"json": {"api_key": key * 9, "region": "us-east-1"}},
        # A valid 8192-character key, padded so only the body size is wrong.
        "body_16385_bytes": {"content": _padded_body(fake_key(8192), 16385), "headers": {"Content-Type": "application/json"}},
        "plain_text_body": {"content": key, "headers": {"Content-Type": "text/plain"}},
        # Under the size cap, but deep enough to make json.loads recurse too far.
        "deeply_nested_json": {"content": "[" * 15000, "headers": {"Content-Type": "application/json"}},
    }


# Cases whose exact status and fixed error code are pinned, not just "some 4xx".
_EXPECTED_REJECTIONS = {
    "deeply_nested_json": (400, "REQUEST_INVALID"),
    "body_16385_bytes": (413, "REQUEST_TOO_LARGE"),
    "body_over_limit": (413, "REQUEST_TOO_LARGE"),
    "over_cap_key": (400, "KEY_TOO_LONG"),
}


@pytest.mark.parametrize(
    "case",
    sorted(_key_requests("x")) + [f"discovery:{name}" for name in sorted(FAILURE_DISCOVERERS)],
)
def test_rejected_key_requests_never_echo_the_key_or_save_it(web, tmp_path, caplog, case):
    key = fake_key(2288)
    caplog.set_level(logging.DEBUG)
    if case.startswith("discovery:"):
        client, environ = web(discoverer=FAILURE_DISCOVERERS[case.split(":", 1)[1]])
        request = {"json": {"api_key": key, "region": "us-east-1"}}
    else:
        client, environ = web()
        request = _key_requests(key)[case]
    headers = {**SAME_ORIGIN, **request.pop("headers", {})}

    response = client.post("/api/providers/bedrock", headers=headers, **request)

    assert 400 <= response.status_code < 500
    detail = response.json()["detail"]
    assert set(detail) == {"code", "field", "message"}
    if case in _EXPECTED_REJECTIONS:
        assert (response.status_code, detail["code"]) == _EXPECTED_REJECTIONS[case]
    leaked_in_response = CANARY in response.text or key[-24:] in response.text
    leaked_in_log = CANARY in caplog.text
    assert not leaked_in_response, "the error response contains the key"
    assert not leaked_in_log, "a log line contains the key"
    assert not (tmp_path / ".env").exists()
    assert "BEDROCK_API_KEY" not in environ
    assert client.get("/api/providers/status").json()["setup_required"] is True


@pytest.mark.parametrize(
    ("headers", "client_address", "status_code"),
    [
        ({"Origin": "https://attacker.example"}, ("127.0.0.1", 50000), 403),
        ({"Origin": "null"}, ("127.0.0.1", 50000), 403),
        ({"Origin": "http://127.0.0.1:5173"}, ("127.0.0.1", 50000), 403),
        ({"Origin": "http://localhost:8080"}, ("127.0.0.1", 50000), 403),
        ({"Host": "attacker.example:8080"}, ("127.0.0.1", 50000), 403),
        # The canary in the refused header: an echoed header would show it.
        ({"Origin": f"https://{CANARY}.attacker.example"}, ("127.0.0.1", 50000), 403),
        ({"Host": f"{CANARY}.attacker.example:8080"}, ("127.0.0.1", 50000), 403),
        ({}, ("192.168.1.20", 50000), 403),
        ({}, ("testclient", 50000), 403),
        ({"Content-Type": "text/plain"}, ("127.0.0.1", 50000), 415),
        ({"Content-Type": "application/x-www-form-urlencoded"}, ("127.0.0.1", 50000), 415),
    ],
)
@pytest.mark.parametrize(
    "route", ["bedrock", "openai", "anthropic", "openrouter", "compatible", "openai-move", "bedrock-move"],
)
def test_key_routes_refuse_foreign_pages_hosts_and_peers_before_verifying(tmp_path, caplog, headers, client_address, status_code, route):
    caplog.set_level(logging.DEBUG)
    discoverer = RecordingDiscoverer()
    verifier = FakeVerifier()
    compatible = FakeCompatibleDiscoverer()
    environ = _app_environ(tmp_path, REPORT_AGENT_CUSTOM_MODELS_PATH=_write_endpoint_registry(tmp_path))
    app = build_application(
        environ=environ,
        model_availability=setup_required_availability(environ),
        project_root=tmp_path,
        bedrock_discoverer=discoverer,
        provider_verifier=verifier,
        compatible_discoverer=compatible,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8080", client=client_address)
    if route == "compatible":
        path, removal_path, payload = "/api/providers/compatible/enable", "/api/providers/compatible/disable", {"endpoint_id": "vllm"}
    elif route.endswith("-move"):
        # The move route takes no key; the canary rides in an unused field.
        path = removal_path = f"/api/providers/{route.removesuffix('-move')}/move-to-keychain"
        payload = {"note": CANARY}
    else:
        path = removal_path = f"/api/providers/{route}"
        payload = {"api_key": fake_key(2288), "region": "us-east-1"} if route == "bedrock" else {"api_key": fake_provider_key()}

    response = client.post(
        path,
        content=json.dumps(payload),
        headers={"Content-Type": "application/json", **headers},
    )
    if route == "compatible" or route.endswith("-move"):
        removal = client.post(removal_path, content=json.dumps(payload), headers={"Content-Type": "application/json", **headers})
    else:
        removal = client.delete(removal_path, headers=headers)

    assert response.status_code == status_code
    if status_code == 403:
        assert removal.status_code == 403
    # Case-insensitive: the guards lower-case the headers they compare.
    leaked = any(CANARY.lower() in text.lower() for text in (response.text, removal.text, caplog.text))
    assert not leaked, "a refused request's response or a log line contains the canary"
    assert (discoverer.key_digests, verifier.calls, compatible.calls) == ([], [], [])
    assert not (tmp_path / ".env").exists()


def test_key_routes_accept_the_app_page_on_the_localhost_name(web):
    client, _environ = web()
    response = client.post(
        "/api/providers/bedrock",
        json={"api_key": fake_key(1500), "region": "us-west-2"},
        headers={"Host": "localhost:8080", "Origin": "http://localhost:8080"},
    )
    assert response.status_code == 200


def test_key_routes_accept_a_local_client_that_sends_no_origin(web):
    client, _environ = web()
    response = client.post(
        "/api/providers/bedrock", json={"api_key": fake_key(1500), "region": "us-west-2"},
    )
    assert response.status_code == 200


def test_a_dev_server_origin_is_allowed_only_when_listed_in_the_setting(web):
    client, _environ = web(REPORT_AGENT_KEY_SCREEN_EXTRA_ORIGINS="http://127.0.0.1:5173")
    response = client.post(
        "/api/providers/bedrock",
        json={"api_key": fake_key(1500), "region": "us-west-2"},
        headers={"Origin": "http://127.0.0.1:5173"},
    )
    assert response.status_code == 200


def test_status_refuses_a_rebinding_host_and_reports_no_key_details(web):
    client, _environ = web()
    client.post("/api/providers/bedrock", json={"api_key": fake_key(2288), "region": "us-east-1"}, headers=SAME_ORIGIN)

    rebound = client.get("/api/providers/status", headers={"Host": "attacker.example:8080"})
    foreign_page = client.get("/api/providers/status", headers={"Origin": "https://attacker.example"})
    own_page = client.get("/api/providers/status", headers=SAME_ORIGIN)

    assert rebound.status_code == 403
    assert foreign_page.status_code == 403
    assert own_page.json()["bedrock"] == {"configured": True, "region": "us-east-1", "state": "working", "source": "app store", "stored_in": "file", "region_source": "app store"}


@pytest.mark.parametrize("failure", ["read_only_dir", "replace_fails", "not_utf8"])
@pytest.mark.parametrize("operation", ["remove", "replace_key"])
def test_failed_env_write_keeps_the_saved_key_in_use_and_leaves_no_temp_file(web, tmp_path, caplog, monkeypatch, operation, failure):
    client, environ = web()
    key = fake_key(2288)
    assert client.post("/api/providers/bedrock", json={"api_key": key, "region": "us-east-1"}, headers=SAME_ORIGIN).status_code == 200
    env_file = tmp_path / ".env"
    if failure == "not_utf8":
        # A hand-edited .env saved as Latin-1: byte 0xE9 is not valid UTF-8.
        env_file.write_bytes(env_file.read_bytes() + b"NOTE=caf\xe9\n")
    saved_bytes = env_file.read_bytes()
    names_before = sorted(path.name for path in tmp_path.iterdir())
    real_replace = os.replace

    def refuse_env_replace(source, target, *args, **kwargs):
        if Path(target).name == ".env":
            raise OSError(28, "No space left on device")
        return real_replace(source, target, *args, **kwargs)

    caplog.set_level(logging.DEBUG)
    with monkeypatch.context() as patch:
        if failure == "replace_fails":
            patch.setattr(os, "replace", refuse_env_replace)
        if failure == "read_only_dir":
            tmp_path.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            if operation == "remove":
                response = client.delete("/api/providers/bedrock", headers=SAME_ORIGIN)
            else:
                replacement = {"api_key": fake_key(2400, seed=2), "region": "us-east-1"}
                response = client.post("/api/providers/bedrock", json=replacement, headers=SAME_ORIGIN)
        finally:
            tmp_path.chmod(stat.S_IRWXU)

    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "SAVE_FAILED"
    assert ".env" not in response.json()["detail"]["message"]
    leaked = CANARY in response.text or CANARY in caplog.text
    assert not leaked, "the failure response or a log line contains a key"
    assert "Traceback" not in response.text
    assert sorted(path.name for path in tmp_path.iterdir()) == names_before
    assert digest(env_file.read_bytes()) == digest(saved_bytes)
    assert digest(environ.get("BEDROCK_API_KEY")) == digest(key)
    assert [m["id"] for m in client.get("/api/runtime/options").json()["models"]] == ["bedrock:amazon.nova-micro-v1:0"]
    assert client.get("/api/providers/status").json()["bedrock"]["state"] == "working"


@pytest.mark.parametrize(
    "setting", [{"REPORT_AGENT_CONTAINER": "1"}, {"REPORT_AGENT_KEY_STORE": "env"}], ids=["container", "key_store_env"],
)
def test_container_mode_reports_web_setup_unavailable_and_refuses_to_save(web, tmp_path, setting):
    fake = FakeKeyring()
    # Even an app handed a keychain store stays read-only on injected keys.
    client, _environ = web(key_store=keychain_choice(tmp_path, fake), OPENAI_API_KEY="good-injected", **setting)
    bridge_client = TestClient(client.app, base_url="http://127.0.0.1:8080", client=("172.17.0.1", 50000))

    status = bridge_client.get("/api/providers/status").json()
    response = client.post(
        "/api/providers/bedrock", json={"api_key": fake_key(2288), "region": "us-east-1"}, headers=SAME_ORIGIN,
    )

    openai_response = client.post("/api/providers/openai", json={"api_key": fake_provider_key()}, headers=SAME_ORIGIN)
    openai_removal = client.delete("/api/providers/openai", headers=SAME_ORIGIN)
    openai_move = client.post("/api/providers/openai/move-to-keychain", json={}, headers=SAME_ORIGIN)

    assert status["key_store"] == {"kind": "environment", "message": ENVIRONMENT_MESSAGE, "keychain_available": False, "notice": None}
    assert openai_move.status_code == 403
    assert fake.items == {}
    assert status["web_setup_available"] is False
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "WEB_SETUP_UNAVAILABLE"
    assert (openai_response.status_code, openai_removal.status_code) == (403, 403)
    assert "OPENAI_API_KEY" in openai_response.json()["detail"]["message"]
    assert not (tmp_path / ".env").exists()


# --- OpenAI, Anthropic, OpenRouter and compatible endpoints ----------------------


OPENROUTER_MODEL = {
    "id": "openrouter:test-model",
    "provider": "openrouter",
    "label": "Test model (OpenRouter)",
    "model": "vendor/test-model",
}
VLLM_ENDPOINT = {
    "endpoint_id": "vllm",
    "base_url": "http://127.0.0.1:8001/v1",
    "discover_models": True,
    "label": "Local vLLM",
}


def _write_endpoint_registry(root: Path, entries=None) -> str:
    """A config/custom_models.json stand-in; returns its path for the setting."""
    path = root / "custom_models.json"
    path.write_text(json.dumps([OPENROUTER_MODEL, VLLM_ENDPOINT] if entries is None else entries))
    return str(path)


def _model_ids(client) -> list[str]:
    return [model["id"] for model in client.get("/api/runtime/options").json()["models"]]


@pytest.mark.parametrize(
    ("provider", "env_name", "expected_default"),
    [
        ("openai", "OPENAI_API_KEY", "gpt-5.6-terra"),
        ("anthropic", "ANTHROPIC_API_KEY", "claude-opus-5"),
        ("openrouter", "OPENROUTER_API_KEY", "openrouter:test-model"),
    ],
)
def test_provider_key_save_refreshes_the_model_list_and_remove_takes_it_away(web, tmp_path, caplog, provider, env_name, expected_default):
    verifier = FakeVerifier()
    plug = LeasePlug()
    client, environ = web(
        verifier=verifier,
        upload_plug=plug.settings,
        REPORT_AGENT_CUSTOM_MODELS_PATH=_write_endpoint_registry(tmp_path),
    )
    key = fake_provider_key(seed=3)
    caplog.set_level(logging.DEBUG)
    assert _model_ids(client) == []

    saved = client.post(f"/api/providers/{provider}", json={"api_key": f"  '{key}' "}, headers=SAME_ORIGIN)

    assert saved.status_code == 200
    assert saved.json()["setup_required"] is False
    assert saved.json()["providers"][provider] == {
        "configured": True, "state": "working", "source": "app store", "stored_in": "file",
        **({"hint": None} if provider == "openrouter" else {}),
    }
    profiles = client.app.state.report_agent_runtime.model_catalog().registered_models
    assert _model_ids(client) and {profiles[m].provider for m in _model_ids(client)} == {provider}
    assert client.get("/api/runtime/options").json()["defaults"]["model_name"] == expected_default
    assert [(called, key_digest) for called, key_digest, _url in verifier.calls] == [(provider, digest(key))]
    assert digest(stored(tmp_path, env_name)) == digest(key)
    assert digest(environ.get(env_name)) == digest(key)
    assert (tmp_path / ".env").stat().st_mode & 0o777 == 0o600
    # The upload checker borrows the key of the conversation's provider: Anthropic only here.
    thread_id = _new_conversation(client)
    lease = _open_upload_window(client, thread_id)
    if provider == "anthropic":
        assert (lease.status_code, lease.content) == (204, b"")
        assert [(body["provider"], digest(body["key"]), set(body)) for body in plug.bodies] == [
            ("anthropic", digest(key), {"provider", "key"})
        ]
    else:
        assert lease.status_code == 422
        assert lease.json()["detail"].startswith("LEASE_PROVIDER_UNSUPPORTED: ")
        assert plug.bodies == []
    leaked = any(CANARY in text for text in (saved.text, client.get("/api/providers/status").text, lease.text, caplog.text))
    assert not leaked, "a response or log line on the success path contains the key"

    removed = client.delete(f"/api/providers/{provider}", headers=SAME_ORIGIN)

    assert removed.status_code == 200
    assert removed.json()["setup_required"] is True
    assert removed.json()["providers"][provider]["state"] == "not_set"
    assert _model_ids(client) == []
    assert stored(tmp_path, env_name) is None
    assert env_name not in environ
    # A removed key counts at the next window open: nothing is lent.
    assert _open_upload_window(client, thread_id).json() == {"detail": LEASE_NO_KEY}


def test_an_openrouter_key_makes_usable_only_the_models_on_the_endpoint_it_was_checked_for(web, tmp_path):
    own_key = {**OPENROUTER_MODEL, "id": "openrouter:own-key", "api_key_env": "OTHER_OPENROUTER_KEY"}
    own_url = {**OPENROUTER_MODEL, "id": "openrouter:own-url", "base_url": "https://proxy.example/api/v1"}
    registry = _write_endpoint_registry(tmp_path, [OPENROUTER_MODEL, own_key, own_url])
    verifier = FakeVerifier()
    client, _environ = web(verifier=verifier, REPORT_AGENT_CUSTOM_MODELS_PATH=registry)

    saved = client.post("/api/providers/openrouter", json={"api_key": fake_provider_key()}, headers=SAME_ORIGIN)

    assert saved.status_code == 200
    assert [url for _provider, _key, url in verifier.calls] == ["https://openrouter.ai/api/v1"]
    assert _model_ids(client) == ["openrouter:test-model"]


def test_an_openrouter_key_with_no_registered_model_is_saved_and_says_how_to_add_models(web, tmp_path):
    client, _environ = web(REPORT_AGENT_CUSTOM_MODELS_PATH=_write_endpoint_registry(tmp_path, []))

    saved = client.post("/api/providers/openrouter", json={"api_key": fake_provider_key()}, headers=SAME_ORIGIN)

    assert saved.status_code == 200
    row = saved.json()["providers"]["openrouter"]
    assert (row["configured"], row["source"]) == (True, "app store")
    assert "config/custom_models.json" in row["hint"]
    assert _model_ids(client) == []


def test_a_second_provider_key_keeps_the_first_providers_models(web, tmp_path):
    client, _environ = web()
    assert client.post("/api/providers/openai", json={"api_key": fake_provider_key(seed=1)}, headers=SAME_ORIGIN).status_code == 200
    openai_ids = _model_ids(client)

    assert client.post("/api/providers/anthropic", json={"api_key": fake_provider_key(seed=2)}, headers=SAME_ORIGIN).status_code == 200
    both = _model_ids(client)
    assert client.delete("/api/providers/anthropic", headers=SAME_ORIGIN).status_code == 200

    assert set(openai_ids) < set(both)
    assert _model_ids(client) == openai_ids


@pytest.mark.parametrize("kind", sorted(KEY_FAILURE_CODES))
def test_a_rejected_provider_key_saves_nothing_and_leaves_env_unchanged(web, tmp_path, caplog, kind):
    client, environ = web(verifier=FakeVerifier(kind))
    assert client.post("/api/providers/anthropic", json={"api_key": fake_provider_key(seed=1)}, headers=SAME_ORIGIN).status_code == 200
    env_file = tmp_path / ".env"
    env_file.write_text(env_file.read_text() + "OTHER=1\n")
    env_file.chmod(0o600)
    before = (env_file.read_bytes(), _model_ids(client), dict(environ))
    caplog.set_level(logging.DEBUG)

    response = client.post("/api/providers/openai", json={"api_key": fake_provider_key(seed=4, prefix="bad")}, headers=SAME_ORIGIN)

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == KEY_FAILURE_CODES[kind]
    assert response.json()["detail"]["field"] == "api_key"
    leaked = CANARY in response.text or CANARY in caplog.text
    assert not leaked, "the error response or a log line contains the key"
    assert (env_file.read_bytes(), _model_ids(client), dict(environ)) == before


_OPENAI_CASE = ("openai", ("OPENAI_API_KEY",), {"api_key": "good-new"})
_BEDROCK_CASE = ("bedrock", ("BEDROCK_API_KEY", "BEDROCK_REGION"), {"api_key": "new-bedrock-key", "region": "us-east-1"})


@pytest.mark.parametrize(
    ("provider", "names", "body", "where"),
    [
        (*case, where)
        for case in (_OPENAI_CASE, _BEDROCK_CASE)
        for where in ("shell", "app_env", "shell_over_saved")
    ]
    # Bedrock reads its key from two names: every one must be this app's.
    + [(*_BEDROCK_CASE, "token_from_shell")],
)
def test_a_key_from_the_shell_or_app_env_is_read_only(tmp_path, provider, names, body, where):
    verifier, discoverer = FakeVerifier(), RecordingDiscoverer()
    in_use = {name: ("us-east-1" if name == "BEDROCK_REGION" else f"good-env-{CANARY}") for name in names}
    if where == "token_from_shell":
        # The first key name is this app's own; a second name comes from the shell.
        (tmp_path / ".env").write_text("".join(f"{name}={value}\n" for name, value in in_use.items()))
        in_use["AWS_BEARER_TOKEN_BEDROCK"] = f"good-shell-{CANARY}"
    if where == "app_env":
        (tmp_path / "config").mkdir()
        (tmp_path / "config" / "app.env").write_text("".join(f"{name}={value}\n" for name, value in in_use.items()))
    if where == "shell_over_saved":
        # .env names the key too, but the shell value wins at startup.
        (tmp_path / ".env").write_text("".join(f"{name}=good-older\n" for name in names))
    env_before = (tmp_path / ".env").read_bytes() if (tmp_path / ".env").exists() else None
    environ = _app_environ(tmp_path, **in_use)
    app = build_application(
        environ=environ,
        model_availability=setup_required_availability(environ),
        project_root=tmp_path,
        bedrock_discoverer=discoverer,
        provider_verifier=verifier,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8080", client=("127.0.0.1", 50000))

    status = client.get("/api/providers/status").json()
    saved = client.post(f"/api/providers/{provider}", json=body, headers=SAME_ORIGIN)
    removed = client.delete(f"/api/providers/{provider}", headers=SAME_ORIGIN)

    row = status["bedrock"] if provider == "bedrock" else status["providers"][provider]
    assert (row["configured"], row["source"]) == (True, "environment")
    assert (saved.status_code, removed.status_code) == (409, 409)
    assert saved.json()["detail"]["code"] == removed.json()["detail"]["code"] == "KEY_READ_ONLY"
    assert ".env" not in saved.json()["detail"]["message"]
    assert ".env" not in json.dumps(status)
    assert (verifier.calls, discoverer.key_digests) == ([], [])
    assert environ == _app_environ(tmp_path, **in_use)
    env_after = (tmp_path / ".env").read_bytes() if (tmp_path / ".env").exists() else None
    assert env_after == env_before


def test_compatible_endpoint_enable_lists_its_models_and_disable_removes_them(web, tmp_path):
    discoverer = FakeCompatibleDiscoverer(("qwen3", "llama4"))
    client, environ = web(compatible_discoverer=discoverer, REPORT_AGENT_CUSTOM_MODELS_PATH=_write_endpoint_registry(tmp_path))
    before = client.get("/api/providers/status").json()["compatible"]

    enabled = client.post("/api/providers/compatible/enable", json={"endpoint_id": "vllm"}, headers=SAME_ORIGIN)

    assert before == {
        "source": "none",
        "endpoints": [{"id": "vllm", "label": "Local vLLM", "enabled": False, "state": "not_set"}],
        "hint": None,
    }
    assert enabled.status_code == 200
    assert enabled.json()["compatible"]["endpoints"][0] == {"id": "vllm", "label": "Local vLLM", "enabled": True, "state": "working"}
    assert discoverer.calls == ["http://127.0.0.1:8001/v1"]
    assert _model_ids(client) == ["vllm:qwen3", "vllm:llama4"]
    assert stored(tmp_path, "REPORT_AGENT_ENABLED_CUSTOM_ENDPOINTS") == "vllm"
    assert (tmp_path / ".env").stat().st_mode & 0o777 == 0o600

    disabled = client.post("/api/providers/compatible/disable", json={"endpoint_id": "vllm"}, headers=SAME_ORIGIN)

    assert disabled.status_code == 200
    assert disabled.json()["setup_required"] is True
    assert _model_ids(client) == []
    assert stored(tmp_path, "REPORT_AGENT_ENABLED_CUSTOM_ENDPOINTS") is None
    assert "REPORT_AGENT_ENABLED_CUSTOM_ENDPOINTS" not in environ


@pytest.mark.parametrize(
    ("case", "registry", "endpoint_id", "discover_error", "code"),
    [
        ("unknown_id", None, "other", None, "ENDPOINT_UNKNOWN"),
        ("a_url_instead_of_an_id", None, "http://attacker.example/v1", None, "ENDPOINT_UNKNOWN"),
        ("id_wrong_type", None, ["vllm"], None, "ENDPOINT_UNKNOWN"),
        ("nothing_registered", [], "vllm", None, "NO_ENDPOINTS"),
        ("key_env_unset", [{**VLLM_ENDPOINT, "api_key_env": "VLLM_API_KEY"}], "vllm", None, "ENDPOINT_KEY_MISSING"),
        ("endpoint_rejects", None, "vllm", ProviderCredentialError("authentication", f"bad {CANARY}"), "PROVIDER_AUTHENTICATION_FAILED"),
        ("endpoint_unreachable", None, "vllm", ProviderCredentialError("network", f"down {CANARY}"), "PROVIDER_CONNECTION_FAILED"),
        ("endpoint_broken", None, "vllm", RuntimeError(f"boom {CANARY}"), "ENDPOINT_CHECK_FAILED"),
    ],
)
def test_compatible_endpoint_enable_refuses_and_saves_nothing(web, tmp_path, caplog, case, registry, endpoint_id, discover_error, code):
    discoverer = FakeCompatibleDiscoverer(error=discover_error)
    client, environ = web(compatible_discoverer=discoverer, REPORT_AGENT_CUSTOM_MODELS_PATH=_write_endpoint_registry(tmp_path, registry))
    caplog.set_level(logging.DEBUG)

    response = client.post("/api/providers/compatible/enable", json={"endpoint_id": endpoint_id}, headers=SAME_ORIGIN)

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == code
    if code == "NO_ENDPOINTS":
        assert "config/custom_models.json" in response.json()["detail"]["message"]
    if code.startswith("ENDPOINT_") and code != "ENDPOINT_CHECK_FAILED":
        assert discoverer.calls == []
    leaked = CANARY in response.text or CANARY in caplog.text
    assert not leaked, "endpoint error text reached the response or a log line"
    assert not (tmp_path / ".env").exists()
    assert "REPORT_AGENT_ENABLED_CUSTOM_ENDPOINTS" not in environ
    assert _model_ids(client) == []


def test_real_sdk_debug_logging_never_records_a_provider_key_during_verification(tmp_path, caplog):
    import functools

    import anthropic
    import httpx
    import openai

    checks = REAL_PROVIDER_CHECKS
    seen: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={"object": "list", "data": [], "has_more": False})

    http_client = httpx.Client(transport=httpx.MockTransport(answer))
    verifier = functools.partial(
        checks["verify_provider_credential"],
        openai_checker=functools.partial(
            checks["verify_openai_credentials"],
            client_factory=lambda **kwargs: openai.OpenAI(**kwargs, http_client=http_client),
        ),
        anthropic_checker=functools.partial(
            checks["verify_anthropic_credentials"],
            client_factory=lambda **kwargs: anthropic.Anthropic(**kwargs, http_client=http_client),
        ),
        openrouter_checker=functools.partial(checks["verify_openrouter_credentials"], request_fn=http_client.get),
    )
    caplog.set_level(logging.DEBUG)
    for name in ("openai", "anthropic", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.DEBUG)

    for provider in ("openai", "anthropic", "openrouter"):
        verify_and_save_provider_key(
            provider, fake_provider_key(seed=7), store=DotenvKeyStore(tmp_path), environ={}, verifier=verifier,
        )

    assert seen == ["/v1/models", "/v1/models", "/api/v1/key"]
    leaked = CANARY in caplog.text
    assert not leaked, "an SDK DEBUG log line contains the key"
    assert logging.getLogger("openai").level == logging.DEBUG


# --- config/app.env is not this app's file ---------------------------------------


def _shared_and_saved(root: Path, shared_value: str, saved_value: str) -> Path:
    app_env = root / "config" / "app.env"
    app_env.parent.mkdir(exist_ok=True)
    app_env.write_text(f"OTHER=1\nOPENAI_API_KEY={shared_value}\n")
    (root / ".env").write_text(f"OPENAI_API_KEY={saved_value}\n")
    return app_env


@pytest.mark.parametrize(
    ("shared", "app_env_after"),
    [("good-shared-A", {"OTHER": "1", "OPENAI_API_KEY": "good-shared-A"}), ("good-saved-B", {"OTHER": "1"})],
    ids=["foreign_shared_value_kept", "our_copy_stripped"],
)
def test_remove_leaves_a_foreign_shared_value_in_app_env_and_strips_only_our_copy(tmp_path, shared, app_env_after):
    app_env = _shared_and_saved(tmp_path, shared, "good-saved-B")
    environ = _app_environ(tmp_path, OPENAI_API_KEY="good-saved-B")
    app = build_application(
        environ=environ,
        model_availability=setup_required_availability(environ),
        project_root=tmp_path,
        provider_verifier=FakeVerifier(),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8080", client=("127.0.0.1", 50000))

    removed = client.delete("/api/providers/openai", headers=SAME_ORIGIN)

    assert removed.status_code == 200
    assert stored(tmp_path, "OPENAI_API_KEY") is None
    assert dotenv_values(app_env) == app_env_after
    assert "OPENAI_API_KEY" not in environ


def test_a_failed_env_rewrite_leaves_app_env_unchanged(tmp_path, monkeypatch):
    app_env = _shared_and_saved(tmp_path, "good-same", "good-same")
    shared_before = app_env.read_bytes()
    real_replace = os.replace

    def refuse_env_replace(source, target, *args, **kwargs):
        if Path(target).name == ".env":
            raise OSError(28, "No space left on device")
        return real_replace(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "replace", refuse_env_replace)
    environ = {"OPENAI_API_KEY": "good-same"}
    with pytest.raises(ProviderSetupError) as caught:
        remove_provider_key("openai", store=DotenvKeyStore(tmp_path), environ=environ)

    assert caught.value.code == "SAVE_FAILED"
    assert app_env.read_bytes() == shared_before
    assert environ == {"OPENAI_API_KEY": "good-same"}


def test_a_region_from_the_environment_is_used_as_is_and_never_stored(web, tmp_path):
    client, environ = web(BEDROCK_REGION="eu-west-1")
    status = client.get("/api/providers/status").json()["bedrock"]

    other_region = client.post("/api/providers/bedrock", json={"api_key": fake_key(2288), "region": "us-east-1"}, headers=SAME_ORIGIN)
    same_region = client.post("/api/providers/bedrock", json={"api_key": fake_key(2288, seed=1), "region": "eu-west-1"}, headers=SAME_ORIGIN)
    after_save = client.get("/api/providers/status").json()["bedrock"]
    stored_region, stored_key = stored(tmp_path, "BEDROCK_REGION"), stored(tmp_path, "BEDROCK_API_KEY")
    removed = client.delete("/api/providers/bedrock", headers=SAME_ORIGIN)

    assert (status["source"], status["region_source"], status["region"]) == ("none", "environment", "eu-west-1")
    assert other_region.status_code == 409
    assert (other_region.json()["detail"]["code"], other_region.json()["detail"]["field"]) == ("KEY_READ_ONLY", "region")
    assert same_region.status_code == 200
    assert (after_save["source"], after_save["region_source"]) == ("app store", "environment")
    assert stored_region is None
    assert digest(stored_key) == digest(fake_key(2288, seed=1))
    assert removed.status_code == 200
    # The key was this app's and goes; the region came from the environment and stays.
    assert "BEDROCK_API_KEY" not in environ
    assert environ["BEDROCK_REGION"] == "eu-west-1"


def test_startup_shows_the_key_change_lines_without_any_test_logging_fixture(tmp_path):
    stream = io.StringIO()
    logger = logging.getLogger(run_fastapi.SETUP_LOGGER_NAME)
    saved_handlers, saved_level = list(logger.handlers), logger.level
    for handler in saved_handlers:
        logger.removeHandler(handler)
    key = fake_provider_key(seed=5)
    try:
        run_fastapi.show_provider_setup_log_lines(stream)
        verify_and_save_provider_key("anthropic", key, store=MemoryKeyStore(), environ={}, verifier=FakeVerifier())
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        for handler in saved_handlers:
            logger.addHandler(handler)
        logger.setLevel(saved_level)

    assert stream.getvalue() == "INFO: Anthropic key saved.\n"
    leaked = CANARY in stream.getvalue() or key[-24:] in stream.getvalue()
    assert not leaked, "the printed change line contains the key"


# --- the key store interface ---------------------------------------------------


TEST_KEYCHAIN_SERVICE = "epi-ai-agent-test"
KEYCHAIN_SETTINGS = {"REPORT_AGENT_KEYCHAIN_SERVICE": TEST_KEYCHAIN_SERVICE}


class FakeKeyring(keyring.backend.KeyringBackend):
    """An in-memory keyring backend, so no test touches the real OS keychain.

    A value written to a name in ``garble`` reads back different (a backend
    that truncates or mangles); ``items`` keeps what was written.
    ``refuse_writes`` makes every write fail with the value in the error
    text, as a hostile backend might.
    """

    priority = 1

    def __init__(self, *, garble=(), refuse_writes=False, refuse_deletes=False) -> None:
        super().__init__()
        self.items: dict[tuple[str, str], str] = {}
        self.mangled: set[tuple[str, str]] = set()
        self.garble = set(garble)
        self.refuse_writes = refuse_writes
        self.refuse_deletes = refuse_deletes
        self.refuse_reads = False
        # Names whose writes alone fail.
        self.refuse_names: set[str] = set()
        self.calls: list[str] = []

    def get_password(self, service, username):
        self.calls.append("get")
        if self.refuse_reads:
            raise keyring.errors.KeyringError("locked")
        value = self.items.get((service, username))
        if value is not None and (service, username) in self.mangled:
            return value + "x"
        return value

    def set_password(self, service, username, password):
        self.calls.append("set")
        if self.refuse_writes or username in self.refuse_names:
            raise keyring.errors.PasswordSetError(f"refused {password}")
        self.items[(service, username)] = password
        if username in self.garble:
            self.mangled.add((service, username))
        else:
            self.mangled.discard((service, username))

    def delete_password(self, service, username):
        self.calls.append("delete")
        if self.refuse_deletes:
            raise keyring.errors.PasswordDeleteError("locked")
        if (service, username) not in self.items:
            raise keyring.errors.PasswordDeleteError("not found")
        del self.items[(service, username)]
        self.mangled.discard((service, username))

    def names(self) -> set[str]:
        return {username for service, username in self.items if service == TEST_KEYCHAIN_SERVICE}

    def held(self, name: str) -> str | None:
        return self.items.get((TEST_KEYCHAIN_SERVICE, name))


class UnapprovedKeyring(FakeKeyring):
    """A third-party backend that works but is not an approved OS backend."""

    __module__ = "keyrings.alt.file"


# The OS backends, plus the fake's module (UnapprovedKeyring names another).
TEST_APPROVED = (*APPROVED_BACKEND_MODULES, FakeKeyring.__module__)


def keychain_choice(root: Path, backend: FakeKeyring):
    """The startup choice on a fake backend; asserts the probe picked the keychain."""
    choice = select_key_store(root, KEYCHAIN_SETTINGS, backend=backend, approved=TEST_APPROVED)
    assert choice.kind == "keychain"
    return choice


class MemoryKeyStore(KeyStore):
    """A second backend in one class: proves the shared functions need only the interface."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def get(self, name):
        return self.values.get(name)

    def set(self, values):
        self.values.update(values)

    def remove(self, names):
        for name in names:
            self.values.pop(name, None)


@pytest.mark.parametrize("backend", ["dotenv", "memory", "keychain"])
def test_every_store_backend_saves_replaces_removes_and_logs_one_line_without_the_key(tmp_path, caplog, backend):
    fake_keyring = FakeKeyring()
    store = {
        "dotenv": lambda: DotenvKeyStore(tmp_path),
        "memory": MemoryKeyStore,
        "keychain": lambda: KeychainKeyStore(
            fake_keyring, service=TEST_KEYCHAIN_SERVICE, file_store=DotenvKeyStore(tmp_path),
        ),
    }[backend]()
    environ: dict[str, str] = {}
    first, second = fake_provider_key(seed=1), fake_provider_key(seed=2)
    bedrock_key = fake_key(2288)
    caplog.set_level(logging.DEBUG)

    verify_and_save_provider_key("openai", first, store=store, environ=environ, verifier=FakeVerifier())
    source_after_save = store.source(environ, ("OPENAI_API_KEY",))
    verify_and_save_provider_key("openai", second, store=store, environ=environ, verifier=FakeVerifier())
    replaced_value = store.get("OPENAI_API_KEY")
    shell = {**environ, "OPENAI_API_KEY": "good-from-the-shell"}
    remove_provider_key("openai", store=store, environ=environ)
    verify_and_save_bedrock(bedrock_key, "us-east-1", store=store, environ=environ, discoverer=RecordingDiscoverer())
    keychain_names_with_bedrock = fake_keyring.names()
    file_with_bedrock = saved_env(tmp_path)
    remove_bedrock(store=store, environ=environ)

    if backend == "keychain":
        # Keys in the keychain only; the region, a setting, in the file only.
        assert keychain_names_with_bedrock == {"BEDROCK_API_KEY"}
        assert file_with_bedrock == {"BEDROCK_REGION": "us-east-1"}
        assert fake_keyring.items == {}
        assert saved_env(tmp_path) == {}

    assert source_after_save == "app store"
    assert digest(replaced_value) == digest(second)
    assert store.source(shell, ("OPENAI_API_KEY",)) == "environment"
    assert (store.get("OPENAI_API_KEY"), store.get("BEDROCK_API_KEY")) == (None, None)
    assert store.source(environ, ("OPENAI_API_KEY",)) == "none"
    changes = [record.getMessage() for record in caplog.records if record.name == "utils.provider_setup"]
    assert changes == [
        "OpenAI key saved.",
        "OpenAI key replaced.",
        "OpenAI key removed.",
        "Amazon Bedrock key saved.",
        "Amazon Bedrock key removed.",
    ]
    leaked = CANARY in caplog.text or any(key[-24:] in caplog.text for key in (first, second, bedrock_key))
    assert not leaked, "a log line contains a key"


# --- the keychain store: choice at startup, no file copy, restart, move ----------


def _empty_chain(monkeypatch):
    monkeypatch.setattr(keyring.backends.chainer.ChainerBackend, "backends", [])
    return keyring.backends.chainer.ChainerBackend()


@pytest.mark.parametrize(
    ("case", "settings", "expected_kind", "expected_message"),
    [
        ("usable", {}, "keychain", KEYCHAIN_MESSAGE),
        ("keyring_lookup_finds_a_usable_backend", {}, "keychain", KEYCHAIN_MESSAGE),
        ("keyring_lookup_finds_the_fail_backend", {}, "file", FILE_FALLBACK_MESSAGE),
        ("fail_backend", {}, "file", FILE_FALLBACK_MESSAGE),
        ("null_backend", {}, "file", FILE_FALLBACK_MESSAGE),
        ("chain_with_no_backend", {}, "file", FILE_FALLBACK_MESSAGE),
        ("read_back_differs", {}, "file", FILE_FALLBACK_MESSAGE),
        ("write_refused", {}, "file", FILE_FALLBACK_MESSAGE),
        ("usable", {"REPORT_AGENT_KEY_STORE": "file"}, "file", FILE_CHOSEN_MESSAGE),
        ("usable", {"REPORT_AGENT_KEY_STORE": "env"}, "environment", ENVIRONMENT_MESSAGE),
        ("usable", {"REPORT_AGENT_CONTAINER": "1"}, "environment", ENVIRONMENT_MESSAGE),
    ],
)
def test_startup_picks_the_keychain_only_when_a_probe_item_reads_back(tmp_path, caplog, monkeypatch, case, settings, expected_kind, expected_message):
    fake = FakeKeyring(
        garble={"startup-check"} if case == "read_back_differs" else (),
        refuse_writes=case == "write_refused",
    )
    backend = {
        "fail_backend": keyring.backends.fail.Keyring(),
        "null_backend": keyring.backends.null.Keyring(),
        "chain_with_no_backend": _empty_chain(monkeypatch) if case == "chain_with_no_backend" else None,
        "keyring_lookup_finds_a_usable_backend": None,
        "keyring_lookup_finds_the_fail_backend": None,
    }.get(case, fake)
    if case == "keyring_lookup_finds_a_usable_backend":
        keyring.set_keyring(fake)
    caplog.set_level(logging.DEBUG)

    choice = select_key_store(tmp_path, {**KEYCHAIN_SETTINGS, **settings}, backend=backend, approved=TEST_APPROVED)

    assert (choice.kind, choice.message) == (expected_kind, expected_message)
    # The key screen's top line says where a NEW key goes; each row says where its key is.
    if expected_kind != "environment":
        assert choice.message.startswith("New keys are saved in "), choice.message
    assert choice.keychain_available is (expected_kind == "keychain")
    assert isinstance(choice.store, KeychainKeyStore) is (expected_kind == "keychain")
    # The probe item is deleted, and a mode that skips the keychain never writes it.
    assert fake.items == {}
    assert ".env" not in choice.message
    assert "refused" not in caplog.text


def test_an_unknown_key_store_setting_fails_at_startup(tmp_path):
    with pytest.raises(ValueError, match="REPORT_AGENT_KEY_STORE must be one of: auto, file, env"):
        select_key_store(tmp_path, {"REPORT_AGENT_KEY_STORE": "keychian"}, backend=FakeKeyring())


def test_a_web_save_goes_to_the_keychain_drops_the_file_copy_and_survives_a_restart(web, tmp_path, caplog, monkeypatch):
    fake = FakeKeyring()
    older, newer = f"good-older-{CANARY}", fake_provider_key(seed=7)
    # An older version of the app saved this key in the file.
    (tmp_path / ".env").write_text(f"SHARED=1\nOPENAI_API_KEY={older}\n")
    client, environ = web(key_store=keychain_choice(tmp_path, fake), OPENAI_API_KEY=older)
    caplog.set_level(logging.DEBUG)

    before = client.get("/api/providers/status").json()
    saved = client.post("/api/providers/openai", json={"api_key": newer}, headers=SAME_ORIGIN)

    assert before["key_store"] == {"kind": "keychain", "message": KEYCHAIN_MESSAGE, "keychain_available": True, "notice": None}
    assert (before["providers"]["openai"]["source"], before["providers"]["openai"]["stored_in"]) == ("app store", "file")
    assert saved.status_code == 200
    assert (saved.json()["providers"]["openai"]["source"], saved.json()["providers"]["openai"]["stored_in"]) == ("app store", "keychain")
    assert digest(fake.held("OPENAI_API_KEY")) == digest(newer)
    assert saved_env(tmp_path) == {"SHARED": "1"}, "the key is still in the file as well as the keychain"
    assert digest(environ["OPENAI_API_KEY"]) == digest(newer)
    leaked = any(CANARY in text for text in (before.__repr__(), saved.text, caplog.text))
    assert not leaked, "a response or log line contains a key"

    # A restart: the shell sets a Bedrock token, the keychain holds another.
    # The file holds a leftover duplicate of one keychain key and a different
    # value of another, typed by hand (no tombstone names it).
    fake.items[(TEST_KEYCHAIN_SERVICE, "AWS_BEARER_TOKEN_BEDROCK")] = "keychain-token"
    fake.items[(TEST_KEYCHAIN_SERVICE, "ANTHROPIC_API_KEY")] = f"good-same-{CANARY}"
    fake.items[(TEST_KEYCHAIN_SERVICE, "OPENROUTER_API_KEY")] = f"good-keychain-{CANARY}"
    with (tmp_path / ".env").open("a") as env_file:
        env_file.write(f"ANTHROPIC_API_KEY=good-same-{CANARY}\nOPENROUTER_API_KEY=good-typed-{CANARY}\n")
    shell = {**KEYCHAIN_SETTINGS, "AWS_BEARER_TOKEN_BEDROCK": "shell-token", "OPENAI_API_KEY": "good-inherited"}
    monkeypatch.setattr(os, "environ", dict(shell))
    shell_names = run_fastapi.load_startup_environment(project_root=tmp_path, environ=os.environ)
    restarted = open_key_store(tmp_path, os.environ, shell_names, backend=fake, approved=TEST_APPROVED)

    assert restarted.kind == "keychain"
    assert digest(os.environ.get("OPENAI_API_KEY")) == digest(newer)
    assert os.environ["AWS_BEARER_TOKEN_BEDROCK"] == "shell-token"
    assert os.environ["SHARED"] == "1"
    # With no tombstone the keychain wins: the different file line stays
    # untouched and one warning names it; the equal duplicate leaves the file.
    assert os.environ["OPENROUTER_API_KEY"] == f"good-keychain-{CANARY}"
    assert fake.held("OPENROUTER_API_KEY") == f"good-keychain-{CANARY}"
    assert os.environ["ANTHROPIC_API_KEY"] == f"good-same-{CANARY}"
    assert saved_env(tmp_path) == {"SHARED": "1", "OPENROUTER_API_KEY": f"good-typed-{CANARY}"}
    differing = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "OPENROUTER_API_KEY" in r.getMessage()]
    assert len(differing) == 1
    assert CANARY not in caplog.text, "a startup log line contains a key"


@pytest.mark.parametrize("failure", ["read_back_differs", "write_refused", "file_rewrite_fails"])
def test_a_failed_keychain_save_keeps_the_old_key_everywhere(web, tmp_path, caplog, failure):
    fake = FakeKeyring()
    older, newer = fake_provider_key(seed=21), fake_provider_key(seed=22)
    choice = keychain_choice(tmp_path, fake)
    fake.items[(TEST_KEYCHAIN_SERVICE, "OPENAI_API_KEY")] = older
    (tmp_path / ".env").write_text("SHARED=1\n")
    client, environ = web(key_store=choice, OPENAI_API_KEY=older)
    # The failure starts after the startup probe passed.
    fake.garble = {"OPENAI_API_KEY"} if failure == "read_back_differs" else set()
    fake.refuse_writes = failure == "write_refused"
    file_before, keychain_before = (tmp_path / ".env").read_bytes(), dict(fake.items)
    caplog.set_level(logging.DEBUG)

    if failure == "file_rewrite_fails":
        tmp_path.chmod(0o500)
    try:
        saved = client.post("/api/providers/openai", json={"api_key": newer}, headers=SAME_ORIGIN)
    finally:
        tmp_path.chmod(0o700)

    assert (saved.status_code, saved.json()["detail"]["code"]) == (500, "SAVE_FAILED")
    assert ".env" not in saved.json()["detail"]["message"]
    assert (tmp_path / ".env").read_bytes() == file_before
    assert fake.items == keychain_before, "a failed save left the new key in the keychain"
    assert digest(environ["OPENAI_API_KEY"]) == digest(older)
    leaked = CANARY in saved.text or CANARY in caplog.text
    assert not leaked, "a response or log line contains a key"


def _set_chain(monkeypatch, members):
    monkeypatch.setattr(keyring.backends.chainer.ChainerBackend, "backends", list(members))
    return keyring.backends.chainer.ChainerBackend()


@pytest.mark.parametrize("case", ["unapproved_backend", "chain_unapproved_then_approved", "chain_unapproved_only"])
def test_only_an_approved_os_backend_is_used_and_a_chain_is_unwrapped(tmp_path, monkeypatch, case):
    unsafe, approved = UnapprovedKeyring(), FakeKeyring()
    backend = {
        "unapproved_backend": lambda: unsafe,
        "chain_unapproved_then_approved": lambda: _set_chain(monkeypatch, [unsafe, approved]),
        "chain_unapproved_only": lambda: _set_chain(monkeypatch, [unsafe]),
    }[case]()

    choice = select_key_store(tmp_path, KEYCHAIN_SETTINGS, backend=backend, approved=TEST_APPROVED)
    if choice.keychain_available:
        verify_and_save_provider_key("openai", fake_provider_key(seed=31), store=choice.store, environ={}, verifier=FakeVerifier())

    assert choice.kind == ("keychain" if case == "chain_unapproved_then_approved" else "file")
    # The unapproved backend never sees the probe or a key.
    assert unsafe.items == {}
    if case == "chain_unapproved_then_approved":
        assert approved.names() == {"OPENAI_API_KEY"}


def test_the_default_allowlist_is_the_os_backends_and_refuses_anything_else(tmp_path):
    fake = FakeKeyring()

    choice = select_key_store(tmp_path, KEYCHAIN_SETTINGS, backend=fake)

    assert APPROVED_BACKEND_MODULES == (
        "keyring.backends.macOS",
        "keyring.backends.Windows",
        "keyring.backends.SecretService",
        "keyring.backends.libsecret",
        "keyring.backends.kwallet",
    )
    # Without the test approval the fake is a third-party backend: refused, never probed.
    assert choice.kind == "file"
    assert fake.items == {}


@pytest.mark.parametrize("operation", ["save", "remove"])
@pytest.mark.parametrize("keychain", ["delete_fails", "delete_works"])
def test_a_file_mode_change_deletes_the_keychain_copy_or_tombstones_it(web, tmp_path, caplog, operation, keychain):
    older, newer = f"good-older-{CANARY}", fake_provider_key(seed=41)
    fake = FakeKeyring()
    # An earlier run kept this key in the keychain; this run's probe fails.
    fake.items[(TEST_KEYCHAIN_SERVICE, "OPENAI_API_KEY")] = older
    fake.refuse_deletes = keychain == "delete_fails"
    fake.garble = {"startup-check"}
    choice = select_key_store(tmp_path, KEYCHAIN_SETTINGS, backend=fake, approved=TEST_APPROVED)
    assert choice.kind == "file"
    (tmp_path / ".env").write_text(f"OPENAI_API_KEY={older}\n")
    client, environ = web(key_store=choice, OPENAI_API_KEY=older)
    caplog.set_level(logging.DEBUG)

    if operation == "save":
        changed = client.post("/api/providers/openai", json={"api_key": newer}, headers=SAME_ORIGIN)
    else:
        changed = client.delete("/api/providers/openai", headers=SAME_ORIGIN)

    assert changed.status_code == 200
    tombstoned = keychain == "delete_fails"
    assert dotenv_values(tmp_path / ".env").get(TOMBSTONES_ENV) == ("OPENAI_API_KEY" if tombstoned else None)
    assert fake.held("OPENAI_API_KEY") == (older if tombstoned else None)
    assert changed.json()["key_store"]["notice"] == (STALE_KEYCHAIN_NOTICE if tombstoned else None)
    assert CANARY not in caplog.text and CANARY not in changed.text

    # The next start finds a working keychain: the tombstoned item is deleted,
    # never loaded, and the file value (or no value) stays in use.
    fake.refuse_deletes = False
    fake.garble = set()
    restarted_env = {**KEYCHAIN_SETTINGS} | ({"OPENAI_API_KEY": newer} if operation == "save" else {})
    restarted = open_key_store(tmp_path, restarted_env, frozenset(), backend=fake, approved=TEST_APPROVED)

    assert restarted.kind == "keychain"
    assert restarted_env.get("OPENAI_API_KEY") == (newer if operation == "save" else None)
    assert fake.held("OPENAI_API_KEY") is None
    assert TOMBSTONES_ENV not in dotenv_values(tmp_path / ".env")


def test_a_tombstoned_keychain_item_that_cannot_be_deleted_is_never_used(tmp_path):
    fake = FakeKeyring()
    fake.items[(TEST_KEYCHAIN_SERVICE, "ANTHROPIC_API_KEY")] = f"good-stale-{CANARY}"
    (tmp_path / ".env").write_text(f"{TOMBSTONES_ENV}=ANTHROPIC_API_KEY\n")
    environ: dict[str, str] = dict(KEYCHAIN_SETTINGS)
    choice = keychain_choice(tmp_path, fake)
    fake.refuse_deletes = True

    open_key_store(tmp_path, environ, frozenset(), backend=fake, approved=TEST_APPROVED)

    assert "ANTHROPIC_API_KEY" not in environ
    assert choice.store.get("ANTHROPIC_API_KEY") is None
    assert choice.store.source({"ANTHROPIC_API_KEY": f"good-stale-{CANARY}"}, ("ANTHROPIC_API_KEY",)) == "environment"
    assert dotenv_values(tmp_path / ".env") == {TOMBSTONES_ENV: "ANTHROPIC_API_KEY"}


@pytest.mark.parametrize(
    "code",
    [
        "import keyring\nprint(keyring.get_password('epi-ai-agent', 'OPENAI_API_KEY'))",
        "from keyring import get_password",
        "import keyring.backends.macOS",
        "import keyrings.alt",
        "import secretstorage",
        "import jeepney",
        "import win32ctypes",
        "from dotenv import dotenv_values",
        "from utils.keychain_store import KeychainAccess",
        "import utils.env_loader",
        "from api import app",
        "import run_fastapi",
    ],
)
def test_generated_code_cannot_import_the_keychain_the_env_reader_or_the_app(code):
    validation = validate_generated_code(code)

    assert {violation.rule_id for violation in validation.violations} == {"PY_HOST_ENVIRONMENT_ACCESS"}


def _repository_top_level_modules() -> set[str]:
    """Every top-level package or module of this repository, from git."""
    root = Path(run_fastapi.__file__).resolve().parent
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"],
        cwd=root, capture_output=True, text=True, check=True,
    ).stdout.split()
    tests = [path for path in (root / "tests").glob("*.py")]
    return {
        path.split("/", 1)[0] if "/" in path else path.removesuffix(".py")
        for path in [*listed, *(f"tests/{path.name}" for path in tests)]
    }


def test_every_first_party_module_is_blocked_for_generated_code():
    from tools.execution_policy import DISALLOWED_IMPORT_RULES, FIRST_PARTY_MODULES

    assert set(FIRST_PARTY_MODULES) == _repository_top_level_modules()
    assert all(DISALLOWED_IMPORT_RULES[name] == "PY_HOST_ENVIRONMENT_ACCESS" for name in FIRST_PARTY_MODULES)


@pytest.mark.parametrize(
    ("code", "rule"),
    [
        ("import epi_agent", "PY_HOST_ENVIRONMENT_ACCESS"),
        ("from graph import builder", "PY_HOST_ENVIRONMENT_ACCESS"),
        ("import tools.execution_policy", "PY_HOST_ENVIRONMENT_ACCESS"),
        ("from db_rag import config", "PY_HOST_ENVIRONMENT_ACCESS"),
        ("import study_installer", "PY_HOST_ENVIRONMENT_ACCESS"),
        ("import llm_vllm", "PY_HOST_ENVIRONMENT_ACCESS"),
        ("import builtins\nbuiltins.__import__('keyring')", "PY_DYNAMIC_EXECUTION"),
        ("import pkgutil\npkgutil.resolve_name('keyring:get_password')", "PY_DYNAMIC_EXECUTION"),
        ("import runpy\nrunpy.run_module('utils.keychain_store')", "PY_DYNAMIC_EXECUTION"),
        ("import importlib\nimportlib.import_module('keyring')", "PY_DYNAMIC_EXECUTION"),
        ("__import__('keyring')", "PY_DYNAMIC_EXECUTION"),
    ],
)
def test_generated_code_cannot_reach_app_modules_or_import_them_indirectly(code, rule):
    validation = validate_generated_code(code)

    assert {violation.rule_id for violation in validation.violations} == {rule}


def test_every_module_beside_the_worker_script_is_blocked_for_generated_code():
    from tools.execution_policy import DISALLOWED_IMPORT_RULES, WORKER_MODULES
    import epi_agent.runtimes.python.local_process as local_process

    beside_worker = {
        path.stem for path in Path(local_process.__file__).parent.glob("*.py") if path.stem != "__init__"
    }
    assert set(WORKER_MODULES) == beside_worker | {"__main__"}
    for name in WORKER_MODULES:
        validation = validate_generated_code(f"import {name}")
        assert {violation.rule_id for violation in validation.violations} == {"PY_HOST_ENVIRONMENT_ACCESS"}
        assert DISALLOWED_IMPORT_RULES[name] == "PY_HOST_ENVIRONMENT_ACCESS"


def test_the_worker_starts_without_its_own_folder_on_the_import_path(tmp_path):
    from epi_agent.runtimes.python.local_process import _worker_command

    (tmp_path / "sibling.py").write_text("VALUE = 1\n")
    script = tmp_path / "probe.py"
    script.write_text("import sibling\n")
    interpreter_and_flags = _worker_command()[:-1]

    result = subprocess.run([*interpreter_and_flags, str(script)], capture_output=True, text=True, cwd=tmp_path)

    assert result.returncode != 0
    assert "ModuleNotFoundError" in result.stderr


@pytest.mark.parametrize(
    "code",
    [
        "import io\nio.open('data.csv')",
        "import codecs\ncodecs.open('data.csv')",
        "import gzip\ngzip.open('data.gz')",
    ],
)
def test_generated_code_cannot_open_files_through_a_module_open(code):
    validation = validate_generated_code(code)

    assert "PY_FILESYSTEM_ACCESS" in {violation.rule_id for violation in validation.violations}


def test_the_generated_code_child_gets_the_null_keyring_backend(tmp_path):
    environment = _child_environment(tmp_path)

    assert environment["PYTHON_KEYRING_BACKEND"] == "keyring.backends.null.Keyring"


def test_a_removal_whose_keychain_delete_fails_tombstones_the_copy_and_still_removes_the_key(web, tmp_path, caplog):
    fake = FakeKeyring()
    key = fake_provider_key(seed=51)
    choice = keychain_choice(tmp_path, fake)
    fake.items[(TEST_KEYCHAIN_SERVICE, "OPENAI_API_KEY")] = key
    (tmp_path / ".env").write_text(f"SHARED=1\nOPENAI_API_KEY={key}\n")
    client, environ = web(key_store=choice, OPENAI_API_KEY=key)
    fake.refuse_deletes = True
    caplog.set_level(logging.DEBUG)

    removed = client.delete("/api/providers/openai", headers=SAME_ORIGIN)

    assert removed.status_code == 200
    body = removed.json()
    assert (body["providers"]["openai"]["configured"], body["providers"]["openai"]["source"]) == (False, "none")
    assert body["key_store"]["notice"] == STALE_KEYCHAIN_NOTICE
    # The file copy is gone and the keychain copy is tombstoned, so never used.
    assert saved_env(tmp_path) == {"SHARED": "1", TOMBSTONES_ENV: "OPENAI_API_KEY"}
    assert choice.store.get("OPENAI_API_KEY") is None
    assert "OPENAI_API_KEY" not in environ
    assert CANARY not in removed.text and CANARY not in caplog.text


def test_with_no_approved_keychain_a_file_save_writes_no_tombstone_and_no_notice(web, tmp_path):
    choice = select_key_store(tmp_path, KEYCHAIN_SETTINGS, backend=keyring.backends.fail.Keyring(), approved=TEST_APPROVED)
    client, _environ = web(key_store=choice)

    saved = client.post("/api/providers/openai", json={"api_key": fake_provider_key(seed=61)}, headers=SAME_ORIGIN)
    removed = client.delete("/api/providers/openai", headers=SAME_ORIGIN)

    assert choice.kind == "file"
    assert (saved.status_code, removed.status_code) == (200, 200)
    assert (saved.json()["key_store"]["notice"], removed.json()["key_store"]["notice"]) == (None, None)
    assert TOMBSTONES_ENV not in saved_env(tmp_path)


def test_a_keychain_that_cannot_be_read_gives_a_move_error_not_a_crash(web, tmp_path, caplog):
    loaded = _seed_file_key(tmp_path, "openai")
    fake = FakeKeyring()
    client, _environ = web(key_store=keychain_choice(tmp_path, fake), **loaded)
    fake.refuse_reads = True
    caplog.set_level(logging.DEBUG)

    moved = client.post("/api/providers/openai/move-to-keychain", json={}, headers=SAME_ORIGIN)

    assert (moved.status_code, moved.json()["detail"]["code"]) == (500, "MOVE_FAILED")
    assert ".env" not in moved.json()["detail"]["message"]
    assert saved_env(tmp_path)["OPENAI_API_KEY"] == loaded["OPENAI_API_KEY"]
    assert CANARY not in moved.text and CANARY not in caplog.text


def test_the_file_setting_never_touches_the_keychain(tmp_path, monkeypatch):
    spy = FakeKeyring()
    lookups: list[str] = []

    def recording_get_keyring():
        lookups.append("get_keyring")
        return spy

    monkeypatch.setattr(keyring, "get_keyring", recording_get_keyring)
    settings = {**KEYCHAIN_SETTINGS, "REPORT_AGENT_KEY_STORE": "file"}
    spy.items[(TEST_KEYCHAIN_SERVICE, "OPENAI_API_KEY")] = f"good-old-{CANARY}"
    environ = dict(settings)

    choice = open_key_store(tmp_path, environ, frozenset(), approved=TEST_APPROVED)
    explicit = select_key_store(tmp_path, settings, backend=spy, approved=TEST_APPROVED)
    for store in (choice.store, explicit.store):
        verify_and_save_provider_key("openai", fake_provider_key(seed=71), store=store, environ=environ, verifier=FakeVerifier())
        remove_provider_key("openai", store=store, environ=environ)

    assert (choice.kind, choice.message) == ("file", FILE_CHOSEN_MESSAGE)
    assert (lookups, spy.calls) == ([], [])
    assert "OPENAI_API_KEY" not in environ
    assert TOMBSTONES_ENV not in saved_env(tmp_path)


def test_a_keychain_set_removes_the_file_lines_only_after_every_write_reads_back(tmp_path):
    fake = FakeKeyring()
    store = KeychainKeyStore(fake, service=TEST_KEYCHAIN_SERVICE, file_store=DotenvKeyStore(tmp_path))
    (tmp_path / ".env").write_text("FIRST_API_KEY=good-old-first\nSECOND_API_KEY=good-old-second\n")
    file_before = (tmp_path / ".env").read_bytes()
    fake.refuse_names = {"SECOND_API_KEY"}

    with pytest.raises(OSError):
        store.set({"FIRST_API_KEY": "good-new-first", "SECOND_API_KEY": "good-new-second"})

    assert (tmp_path / ".env").read_bytes() == file_before
    assert fake.items == {}


@pytest.mark.parametrize("force", [False, True])
def test_the_env_setting_never_saves_a_key_from_the_terminal(tmp_path, force):
    prompts: list[str] = []

    def answer(prompt: str) -> str:
        prompts.append(prompt)
        raise EOFError

    environ = {"REPORT_AGENT_KEY_STORE": "env", **({"OPENAI_API_KEY": "good-injected"} if force else {})}
    with pytest.raises(run_fastapi.StartupConfigurationError, match="keys come from the environment"):
        run_fastapi.configure_and_verify_providers(
            project_root=tmp_path, environ=environ, input_fn=answer, getpass_fn=answer,
            output_fn=lambda _line: None, force=force,
        )

    assert prompts == []
    assert not (tmp_path / ".env").exists()


def test_the_env_setting_never_asks_again_for_a_rejected_injected_key(tmp_path):
    prompts: list[str] = []
    output: list[str] = []

    def answer(prompt: str) -> str:
        prompts.append(prompt)
        raise EOFError

    # No canary here: the terminal prints the check's error text, and this
    # fake verifier puts the key in it, unlike the real checks.
    environ = {"REPORT_AGENT_KEY_STORE": "env", "OPENAI_API_KEY": "bad-injected-key"}
    with pytest.raises(run_fastapi.StartupConfigurationError):
        run_fastapi.configure_and_verify_providers(
            project_root=tmp_path, environ=environ, input_fn=answer, getpass_fn=answer,
            output_fn=output.append, verifier=FakeVerifier(),
        )

    assert prompts == []
    assert any("keys come from the environment" in line for line in output)
    assert not (tmp_path / ".env").exists()


@pytest.mark.parametrize("mode", ["native", "key_store_env"])
def test_startup_keeps_inherited_keys_only_when_keys_come_from_the_environment(tmp_path, monkeypatch, mode):
    shell = {"OPENAI_API_KEY": "good-injected", **({"REPORT_AGENT_KEY_STORE": "env"} if mode == "key_store_env" else {})}
    monkeypatch.setattr(os, "environ", dict(shell))

    shell_names = run_fastapi.load_startup_environment(project_root=tmp_path, environ=os.environ)
    choice = open_key_store(tmp_path, os.environ, shell_names, backend=FakeKeyring(), approved=TEST_APPROVED)

    if mode == "native":
        assert "OPENAI_API_KEY" not in os.environ
    else:
        assert os.environ["OPENAI_API_KEY"] == "good-injected"
        assert choice.kind == "environment"


def _seed_file_key(root: Path, provider: str) -> dict[str, str]:
    """A key an older version of the app saved in the file; returns what startup loaded."""
    values = (
        {"BEDROCK_API_KEY": fake_key(2288), "BEDROCK_REGION": "us-east-1"}
        if provider == "bedrock"
        else {"OPENAI_API_KEY": fake_provider_key(seed=11)}
    )
    (root / ".env").write_text("SHARED=1\n" + "".join(f"{name}={value}\n" for name, value in values.items()))
    return values


@pytest.mark.parametrize("provider", ["openai", "bedrock"])
@pytest.mark.parametrize(
    "outcome",
    ["moved", "read_back_differs", "file_rewrite_fails", "no_keychain", "already_in_keychain"],
)
def test_move_to_keychain_deletes_the_file_line_only_after_the_keychain_reads_back(web, tmp_path, caplog, provider, outcome):
    loaded = _seed_file_key(tmp_path, provider)
    key_name = "BEDROCK_API_KEY" if provider == "bedrock" else "OPENAI_API_KEY"
    label = "Amazon Bedrock" if provider == "bedrock" else "OpenAI"
    fake = FakeKeyring(garble={key_name} if outcome == "read_back_differs" else ())
    if outcome == "already_in_keychain":
        fake.items[(TEST_KEYCHAIN_SERVICE, key_name)] = loaded[key_name]
    choice = (
        select_key_store(tmp_path, {}, backend=keyring.backends.fail.Keyring(), approved=TEST_APPROVED)
        if outcome == "no_keychain"
        else keychain_choice(tmp_path, fake)
    )
    client, environ = web(key_store=choice, **loaded)
    file_before = (tmp_path / ".env").read_bytes()
    keychain_before = dict(fake.items)
    status_before = client.get("/api/providers/status").json()
    caplog.set_level(logging.DEBUG)

    if outcome == "file_rewrite_fails":
        tmp_path.chmod(0o500)
    try:
        moved = client.post(f"/api/providers/{provider}/move-to-keychain", json={}, headers=SAME_ORIGIN)
    finally:
        tmp_path.chmod(0o700)

    row_before = status_before["bedrock"] if provider == "bedrock" else status_before["providers"][provider]
    assert status_before["key_store"]["keychain_available"] is (outcome != "no_keychain")
    assert row_before["stored_in"] == ("keychain" if outcome == "already_in_keychain" else "file")
    assert environ == _app_environ(tmp_path, **loaded), "a move must not change the value in use"
    changes = [record.getMessage() for record in caplog.records if record.name == "utils.provider_setup" and record.levelno == logging.INFO]
    leaked = any(CANARY in text for text in (moved.text, caplog.text, client.get("/api/providers/status").text))
    assert not leaked, "a response or log line contains the key"
    if outcome == "moved":
        assert moved.status_code == 200
        row = moved.json()["bedrock"] if provider == "bedrock" else moved.json()["providers"][provider]
        assert (row["source"], row["stored_in"]) == ("app store", "keychain")
        assert digest(fake.held(key_name)) == digest(loaded[key_name])
        # The key line goes; the region, a setting, and other lines stay.
        assert saved_env(tmp_path) == {"SHARED": "1", **({"BEDROCK_REGION": "us-east-1"} if provider == "bedrock" else {})}
        assert changes == [f"{label} key moved to keychain."]
        return
    expected = {
        "read_back_differs": (500, "MOVE_FAILED"),
        "file_rewrite_fails": (500, "MOVE_FAILED"),
        "no_keychain": (409, "KEYCHAIN_UNAVAILABLE"),
        "already_in_keychain": (409, "KEY_NOT_IN_FILE"),
    }[outcome]
    assert (moved.status_code, moved.json()["detail"]["code"]) == expected
    assert ".env" not in moved.json()["detail"]["message"]
    assert (tmp_path / ".env").read_bytes() == file_before, "a failed move deleted the file line"
    assert fake.items == keychain_before, "a failed move left a keychain item behind"
    assert changes == []


# --- terminal menu uses the same provider functions ----------------------------


def test_terminal_option_1_rejects_a_bad_key_then_saves_a_good_one_through_the_shared_function(tmp_path):
    verifier = FakeVerifier()
    environ: dict[str, str] = {}
    output: list[str] = []
    good, bad = fake_provider_key(seed=1), fake_provider_key(seed=2, prefix="bad")

    availability = run_fastapi.configure_and_verify_providers(
        project_root=tmp_path,
        environ=environ,
        input_fn=_terminal(["1"]),
        getpass_fn=_terminal([bad, good + "\nINJECTED=1", good]),
        output_fn=output.append,
        verifier=verifier,
    )

    assert availability.default_model_id == "gpt-5.6-terra"
    assert digest(stored(tmp_path, "OPENAI_API_KEY")) == digest(good)
    assert stored(tmp_path, "INJECTED") is None
    assert output[0].startswith("OpenAI API key validation failed: OpenAI rejected the key.")
    assert "KEY_INVALID_CHARACTERS" not in output[1] and "never has" in output[1]
    assert output[2] == "OpenAI API key verified and saved."
    leaked = any(CANARY in line for line in output)
    assert not leaked, "terminal output contains the key"


def test_terminal_options_4_and_5_enable_an_endpoint_and_remove_a_key_through_the_shared_functions(tmp_path):
    registry = _write_endpoint_registry(tmp_path)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=good-saved\n")
    shared = tmp_path / "config" / "app.env"
    shared.parent.mkdir()
    shared.write_text("OPENAI_API_KEY=good-shared-other\n")
    environ = {"OPENAI_API_KEY": "good-saved", "REPORT_AGENT_CUSTOM_MODELS_PATH": registry}

    availability = run_fastapi.configure_and_verify_providers(
        project_root=tmp_path,
        environ=environ,
        input_fn=_terminal(["4"]),
        getpass_fn=_terminal([]),
        output_fn=lambda _line: None,
        verifier=FakeVerifier(),
        discoverer=FakeCompatibleDiscoverer(),
        force=True,
    )
    assert "vllm:qwen3" in availability.available_model_ids
    assert stored(tmp_path, "REPORT_AGENT_ENABLED_CUSTOM_ENDPOINTS") == "vllm"

    run_fastapi.configure_and_verify_providers(
        project_root=tmp_path,
        environ=environ,
        input_fn=_terminal(["5"]),
        getpass_fn=_terminal([]),
        output_fn=lambda _line: None,
        verifier=FakeVerifier(),
        discoverer=FakeCompatibleDiscoverer(),
        force=True,
    )
    assert "OPENAI_API_KEY" not in environ
    assert stored(tmp_path, "OPENAI_API_KEY") is None
    assert shared.read_text() == "OPENAI_API_KEY=good-shared-other\n"


# --- open conversations pick up the replaced key -----------------------------


class _Runner:
    def __init__(self, app=None) -> None:
        self.app = app
        self.running = False
        self.started = False

    def status(self, _thread_id):
        return {"state": "running" if self.running else "idle"}

    def start_background_from_factory(self, **_kwargs):
        self.started = True
        self.running = True
        return True


def _swap(runtime: ReportAgentApiRuntime, models: list[str], registered=None) -> None:
    runtime.replace_model_catalog(
        models=models,
        registered_models=registered if registered is not None else runtime.registered_models,
        default_model_name=models[0] if models else "",
        default_timeout_seconds=600.0,
    )


def test_catalog_swap_rechecks_models_and_rebuilds_a_graph_only_once_no_run_uses_it(tmp_path, monkeypatch):
    monkeypatch.setattr("api.runtime.ApiGraphRunner", _Runner)
    builds: list[object] = []
    runtime = ReportAgentApiRuntime(
        graph_factory=lambda _settings, _context: builds.append(object()) or builds[-1],
        default_runtime_settings={"model_name": "gpt-5.6-terra"},
        models=["gpt-5.6-terra"],
        runtime_root=tmp_path,
    )
    thread_id = runtime.create_thread(LOCAL_REQUEST_IDENTITY, None)
    thread = runtime._threads[("local-user", thread_id)]
    runtime._ensure_graph(LOCAL_REQUEST_IDENTITY, thread, "local-environment")
    thread.runner.running = True

    _swap(runtime, ["gpt-5.6-terra"])
    runtime._ensure_graph(LOCAL_REQUEST_IDENTITY, thread, "local-environment")
    kept_while_running = thread.app is builds[0]
    thread.runner.running = False
    runtime._ensure_graph(LOCAL_REQUEST_IDENTITY, thread, "local-environment")
    _swap(runtime, ["gpt-5.6-luna"])
    available_after_removal = runtime._require_owned_thread(LOCAL_REQUEST_IDENTITY, thread_id).model_available

    assert kept_while_running
    assert len(builds) == 2
    assert thread.app is builds[1]
    assert available_after_removal is False


class _PausingApp:
    """A graph whose first get_state call (inside submit_message) waits for the test."""

    def __init__(self, reached: threading.Event, proceed: threading.Event) -> None:
        self.reached = reached
        self.proceed = proceed

    def get_state(self, *_args, **_kwargs):
        if not self.reached.is_set():
            self.reached.set()
            assert self.proceed.wait(10)
        return SimpleNamespace(values={"ready": True}, interrupts=[], next=[])


def test_a_catalog_swap_during_send_never_clears_the_graph_the_run_starts_on(tmp_path, monkeypatch):
    monkeypatch.setattr("api.runtime.ApiGraphRunner", _Runner)
    reached, proceed = threading.Event(), threading.Event()
    runtime = ReportAgentApiRuntime(
        graph_factory=lambda _settings, _context: _PausingApp(reached, proceed),
        default_runtime_settings={"model_name": "gpt-5.6-terra"},
        models=["gpt-5.6-terra"],
        runtime_root=tmp_path,
    )
    thread_id = runtime.create_thread(LOCAL_REQUEST_IDENTITY, None)
    errors: list[BaseException] = []

    def send() -> None:
        try:
            runtime.submit_message(LOCAL_REQUEST_IDENTITY, thread_id, "hello", provider_api_key="local-environment")
        except BaseException as error:  # reported by the assertion below
            errors.append(error)

    sender = threading.Thread(target=send)
    sender.start()
    assert reached.wait(10)
    _swap(runtime, ["gpt-5.6-terra"])
    proceed.set()
    sender.join(10)

    thread = runtime._threads[("local-user", thread_id)]
    assert errors == []
    assert thread.runner is not None and thread.runner.started
    assert thread.app is thread.runner.app


class _PausingProfiles(dict):
    """Profiles whose first lookup waits, so a swap lands inside runtime_options."""

    def __init__(self, data, reached: threading.Event, proceed: threading.Event) -> None:
        super().__init__(data)
        self.reached = reached
        self.proceed = proceed

    def get(self, key, default=None):
        self._pause()
        return super().get(key, default)

    def __getitem__(self, key):
        self._pause()
        return super().__getitem__(key)

    def _pause(self) -> None:
        if not self.reached.is_set():
            self.reached.set()
            assert self.proceed.wait(10)


def test_runtime_options_never_mix_models_and_profiles_from_two_catalogs(tmp_path):
    reached, proceed = threading.Event(), threading.Event()
    old_ids = ["gpt-5.6-terra", "gpt-5.6-luna"]
    runtime = ReportAgentApiRuntime(
        graph_factory=lambda _settings: object(),
        default_runtime_settings={"model_name": "gpt-5.6-terra"},
        models=old_ids,
        registered_models=_PausingProfiles({m: MODEL_RUNTIME_PROFILES[m] for m in old_ids}, reached, proceed),
        runtime_root=tmp_path,
    )
    results: list[object] = []

    def read_options() -> None:
        try:
            results.append(runtime.runtime_options())
        except BaseException as error:  # reported by the assertion below
            results.append(error)

    reader = threading.Thread(target=read_options)
    reader.start()
    assert reached.wait(10)
    _swap(runtime, ["claude-opus-5"], {"claude-opus-5": MODEL_RUNTIME_PROFILES["claude-opus-5"]})
    proceed.set()
    reader.join(10)

    assert len(results) == 1
    options = results[0]
    assert not isinstance(options, BaseException), type(options).__name__
    assert [model.id for model in options.models] == old_ids
    assert options.defaults.model_name == "gpt-5.6-terra"
    assert [model.id for model in runtime.runtime_options().models] == ["claude-opus-5"]


class _RegionClient(StubBedrockClient):
    """Offers one Nova model per region, so a region change replaces the model."""

    MODELS = {"us-east-1": "amazon.nova-micro-v1:0", "us-west-2": "amazon.nova-lite-v1:0"}

    def __init__(self, region: str) -> None:
        self.model_id = self.MODELS[region]

    def list_foundation_models(self, **_kwargs):
        summary = super().list_foundation_models()["modelSummaries"][0]
        return {"modelSummaries": [{**summary, "modelId": self.model_id, "modelName": self.model_id}]}


def _region_discoverer(environ):
    return discover_bedrock_profiles(environ, client=_RegionClient(environ["BEDROCK_REGION"]))


def _stub_graph_building(monkeypatch) -> list[str]:
    """Build no real model or graph; record the profile each graph was built for."""
    built: list[str] = []
    monkeypatch.setattr("api.app.build_chat_llm", lambda **_kwargs: object())
    monkeypatch.setattr(
        "api.app.build_graph",
        lambda *_args, **kwargs: built.append(kwargs["model_profile"].model_id) or object(),
    )
    monkeypatch.setattr("api.runtime.ApiGraphRunner", _Runner)
    return built


def test_a_key_change_never_shows_a_reader_two_different_catalogs(web, monkeypatch):
    """Pause each key change just before and just after the runtime swaps its catalog."""
    built = _stub_graph_building(monkeypatch)
    client, _environ = web(discoverer=_region_discoverer)
    runtime = client.app.state.report_agent_runtime
    status = next(r.endpoint for r in client.app.routes if getattr(r, "path", "") == "/api/providers/status")
    real_swap = runtime.replace_model_catalog
    hooks: dict[str, object] = {}
    seen: dict[str, object] = {}

    def paused_swap(**kwargs):
        hooks.pop("before", lambda: None)()
        real_swap(**kwargs)
        hooks.pop("after", lambda: None)()

    def build(moment: str, thread_id: str) -> None:
        try:
            runtime._ensure_graph(LOCAL_REQUEST_IDENTITY, runtime._threads[("local-user", thread_id)], "local-environment")
            seen[moment] = "built"
        except Exception as error:  # reported by the assertion below
            seen[moment] = type(error).__name__

    def build_on_new_model() -> None:
        build("second_after", runtime.create_thread(LOCAL_REQUEST_IDENTITY, {"model_name": "bedrock:amazon.nova-lite-v1:0"}))

    monkeypatch.setattr(runtime, "replace_model_catalog", paused_swap)
    # No model yet: titles are skipped, not looked up under an empty model name.
    title_before_any_key = runtime.title_generator_factory(None, "")
    # First key: the status must not announce a model the runtime does not offer yet.
    hooks["before"] = lambda: seen.update(first_before=status()["setup_required"])
    assert client.post("/api/providers/bedrock", json={"api_key": fake_key(2288, seed=1), "region": "us-east-1"}, headers=SAME_ORIGIN).status_code == 200
    assert title_before_any_key is None
    assert runtime.model_catalog().title_model_name in runtime.model_catalog().models
    assert runtime.title_generator_factory(None, "") is not None
    first_thread = client.post("/api/threads").json()["thread_id"]
    # Second key, other region: its catalog drops nova-micro and offers nova-lite.
    hooks["before"] = lambda: build("second_before", first_thread)
    hooks["after"] = build_on_new_model
    assert client.post("/api/providers/bedrock", json={"api_key": fake_key(2400, seed=2), "region": "us-west-2"}, headers=SAME_ORIGIN).status_code == 200

    assert seen == {"first_before": True, "second_before": "built", "second_after": "built"}
    assert built == ["bedrock:amazon.nova-micro-v1:0", "bedrock:amazon.nova-lite-v1:0"]


def test_a_send_whose_model_a_key_change_removes_before_the_graph_is_built_asks_for_a_new_model(web, monkeypatch):
    built = _stub_graph_building(monkeypatch)
    client, _environ = web(discoverer=_region_discoverer)
    assert client.post("/api/providers/bedrock", json={"api_key": fake_key(2288, seed=1), "region": "us-east-1"}, headers=SAME_ORIGIN).status_code == 200
    created = client.post("/api/threads")
    assert created.status_code == 200, created.text
    thread_id = created.json()["thread_id"]
    runtime = client.app.state.report_agent_runtime
    real_ensure_graph = runtime._ensure_graph

    def key_change_then_build(*args, **kwargs):
        # The send has already checked its model; the new key drops that model.
        assert client.post("/api/providers/bedrock", json={"api_key": fake_key(2400, seed=2), "region": "us-west-2"}, headers=SAME_ORIGIN).status_code == 200
        return real_ensure_graph(*args, **kwargs)

    monkeypatch.setattr(runtime, "_ensure_graph", key_change_then_build)
    with pytest.raises(ModelReplacementRequiredError):
        runtime.submit_message(LOCAL_REQUEST_IDENTITY, thread_id, "hello", provider_api_key="local-environment")
    # A review answer on the same conversation gets the same 409 as a send.
    monkeypatch.setattr(runtime, "_ensure_graph", real_ensure_graph)
    resumed = client.post(f"/api/threads/{thread_id}/interrupts/review-1/resume", json={"action": "approve"})

    assert (resumed.status_code, "unavailable" in resumed.json()["detail"]) == (409, True)
    assert built == []


def test_open_conversation_rebuilds_its_model_with_the_replaced_key(web, monkeypatch):
    built_with: list[str] = []
    monkeypatch.setattr(
        "api.app.build_chat_llm",
        lambda **kwargs: built_with.append(digest(kwargs["api_key"])) or object(),
    )
    monkeypatch.setattr("api.app.build_graph", lambda *_args, **_kwargs: object())
    client, _environ = web()
    first, second = fake_key(2288, seed=1), fake_key(2400, seed=2)

    assert client.post("/api/providers/bedrock", json={"api_key": first, "region": "us-east-1"}, headers=SAME_ORIGIN).status_code == 200
    created = client.post("/api/threads")
    assert created.status_code == 200, created.text
    thread_id = created.json()["thread_id"]
    runtime = client.app.state.report_agent_runtime
    thread = runtime._threads[("local-user", thread_id)]
    runtime._ensure_graph(LOCAL_REQUEST_IDENTITY, thread, "local-environment")
    assert client.post("/api/providers/bedrock", json={"api_key": second, "region": "us-east-1"}, headers=SAME_ORIGIN).status_code == 200
    runtime._ensure_graph(LOCAL_REQUEST_IDENTITY, thread, "local-environment")

    assert built_with == [digest(first), digest(second)]

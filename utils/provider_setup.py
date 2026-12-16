"""Verify, save and remove the Amazon Bedrock key for the terminal and web setup.

Both the terminal menu (option 9 and 10) and the web key screen call these
functions, so validation, verification and persistence cannot drift apart.

The key is a secret: no message, exception or log line built here contains it.
Every error message is a fixed string chosen by error code; text that comes
back from discovery is never reused. While the key is being verified, DEBUG
logging from the HTTP client libraries is held at INFO, because botocore logs
the request headers (the key travels as a bearer token) at DEBUG.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
from typing import Any

from utils.env_loader import persist_local_env_values, remove_saved_env_values
from utils.model_runtime_profiles import ModelRuntimeProfile


_LOGGER = logging.getLogger(__name__)

BEDROCK_KEY_ENV = "BEDROCK_API_KEY"
BEDROCK_REGION_ENV = "BEDROCK_REGION"
BEDROCK_ENV_KEYS = frozenset({BEDROCK_KEY_ENV, "AWS_BEARER_TOKEN_BEDROCK", BEDROCK_REGION_ENV})

# A short-term Bedrock key wraps a presigned URL that can carry an STS session
# token, so it is far longer than a long-term key (one seen in use is 2288
# characters). 8192 leaves room for larger session tokens and still bounds the
# .env line and the request body.
BEDROCK_KEY_MAX_LENGTH = 8192
BEDROCK_REGION_MAX_LENGTH = 32

# Bedrock keys are an ASCII prefix plus base64 (standard or URL-safe). Allowing
# only these characters rules out every line break Python's splitlines() knows,
# all control characters, whitespace, quotes, "#" and "$" (dotenv expands
# ${VAR}), so a saved key cannot add or change another .env setting.
_KEY_PATTERN = re.compile(r"[A-Za-z0-9+/=_.~:-]+")
# ASCII digits only: Python's \d also matches digits from other scripts.
_REGION_PATTERN = re.compile(r"[a-z]{2}(?:-[a-z]+)+-[0-9]+")

NO_MODELS_MESSAGE = "No supported native Converse/tool models were discovered in this region."

# Verification errors are shown by public code only. Free text from a failed
# request is never forwarded: it may hold the key or a fragment or encoding of it.
_VERIFY_MESSAGES = {
    "PROVIDER_AUTHENTICATION_FAILED": (
        "Amazon Bedrock rejected the key. Check that the key is current and "
        "matches the chosen region."
    ),
    "PROVIDER_ACCESS_DENIED": (
        "Amazon Bedrock denied listing models with this key. Check the key's "
        "permissions and model access in the AWS console."
    ),
    "PROVIDER_CONNECTION_FAILED": (
        "Amazon Bedrock could not be reached. Check the region and the network, then retry."
    ),
    "MODEL_REQUEST_TIMEOUT": "Amazon Bedrock did not answer in time. Retry in a moment.",
    "PROVIDER_RATE_LIMITED": "Amazon Bedrock is throttling requests. Wait briefly, then retry.",
}
_VERIFY_FALLBACK = "Amazon Bedrock verification failed. Check the key, the region and the network, then retry."


class ProviderSetupError(ValueError):
    """A setup failure whose message is safe to show to the user."""

    def __init__(self, code: str, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.field = field
        self.message = message

    def as_detail(self) -> dict[str, str | None]:
        return {"code": self.code, "field": self.field, "message": self.message}


@dataclass(frozen=True)
class BedrockSetupResult:
    """A verified and saved key. The key itself is deliberately not kept."""

    region: str
    profiles: Mapping[str, ModelRuntimeProfile] = field(repr=False)
    prepared: Any = field(default=None, repr=False)


def normalize_secret_input(value: str) -> str:
    """Trim surrounding whitespace and one pair of matching outer quotes."""
    normalized = str(value or "").strip()
    if (
        len(normalized) >= 2
        and normalized[0] == normalized[-1]
        and normalized[0] in {"'", '"'}
    ):
        return normalized[1:-1].strip()
    return normalized


def validate_bedrock_key(value: object) -> str:
    if not isinstance(value, str):
        raise ProviderSetupError("KEY_MISSING", "Paste your Amazon Bedrock API key.", "api_key")
    key = normalize_secret_input(value)
    if not key:
        raise ProviderSetupError("KEY_MISSING", "Paste your Amazon Bedrock API key.", "api_key")
    if len(key) > BEDROCK_KEY_MAX_LENGTH:
        raise ProviderSetupError(
            "KEY_TOO_LONG",
            f"The key is longer than {BEDROCK_KEY_MAX_LENGTH} characters. "
            "Check that you copied only the key.",
            "api_key",
        )
    if not _KEY_PATTERN.fullmatch(key):
        raise ProviderSetupError(
            "KEY_INVALID_CHARACTERS",
            "The key contains characters an Amazon Bedrock API key never has, "
            "such as spaces, line breaks or control characters. Copy the key again.",
            "api_key",
        )
    return key


def validate_bedrock_region(value: object) -> str:
    region = value.strip() if isinstance(value, str) else ""
    if not region:
        raise ProviderSetupError("REGION_MISSING", "Choose the AWS region of the key, such as us-east-1.", "region")
    if len(region) > BEDROCK_REGION_MAX_LENGTH or not _REGION_PATTERN.fullmatch(region):
        raise ProviderSetupError(
            "REGION_INVALID",
            "Enter an AWS region name such as us-east-1.",
            "region",
        )
    return region


def _verify_failure(code: str) -> ProviderSetupError:
    public_code = code if code in _VERIFY_MESSAGES else "VERIFY_FAILED"
    message = _VERIFY_MESSAGES.get(code, _VERIFY_FALLBACK)
    return ProviderSetupError(public_code, f"{message} Error: {public_code}", "api_key")


# botocore logs each request, Authorization header included, at DEBUG.
_TRANSPORT_LOGGERS = ("botocore", "urllib3", "httpx", "httpcore", "langchain_aws")


@contextmanager
def _transport_debug_logging_held_at_info() -> Iterator[None]:
    """Keep request-level DEBUG records (which carry the key) from being emitted."""
    names = [
        name
        for name in logging.root.manager.loggerDict
        if any(name == prefix or name.startswith(prefix + ".") for prefix in _TRANSPORT_LOGGERS)
    ]
    loggers = [logging.getLogger(name) for name in {*names, *_TRANSPORT_LOGGERS}]
    saved = [(logger, logger.level) for logger in loggers]
    for logger in loggers:
        if logger.getEffectiveLevel() < logging.INFO:
            logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        for logger, level in saved:
            logger.setLevel(level)


def default_bedrock_discoverer(environ: Mapping[str, str]) -> Mapping[str, ModelRuntimeProfile]:
    from utils.bedrock import discover_bedrock_profiles

    return discover_bedrock_profiles(environ)


def verify_and_save_bedrock(
    api_key: object,
    region: object,
    *,
    project_root: str | Path,
    environ: MutableMapping[str, str],
    discoverer: Callable[[Mapping[str, str]], Mapping[str, ModelRuntimeProfile]] | None = None,
    persist: Callable[[str | Path, dict[str, str]], None] = persist_local_env_values,
    prepare: Callable[[Mapping[str, str], Mapping[str, ModelRuntimeProfile]], Any] | None = None,
) -> BedrockSetupResult:
    """Validate, verify by listing models, then save to .env and ``environ``.

    Nothing is saved unless discovery finds at least one supported model and
    ``prepare`` (when given) accepts the result. ``prepare`` receives the
    environment the key would produce and may raise ProviderSetupError.
    """
    from utils.provider_startup import ProviderCredentialError

    key = validate_bedrock_key(api_key)
    clean_region = validate_bedrock_region(region)
    values = {BEDROCK_KEY_ENV: key, BEDROCK_REGION_ENV: clean_region}
    candidate = dict(environ) | values
    try:
        with _transport_debug_logging_held_at_info():
            profiles = dict((discoverer or default_bedrock_discoverer)(candidate))
    except ProviderCredentialError as error:
        raise _verify_failure(str(getattr(error, "kind", ""))) from None
    except Exception as error:
        # Never log or repeat the text: a client error can embed request data.
        _LOGGER.warning("Amazon Bedrock verification failed (%s)", type(error).__name__)
        raise _verify_failure("") from None
    if not profiles:
        raise ProviderSetupError("NO_MODELS", NO_MODELS_MESSAGE, "region")
    prepared = None
    if prepare is not None:
        try:
            prepared = prepare(candidate, profiles)
        except ProviderSetupError:
            raise
        except ValueError:
            raise ProviderSetupError(
                "NO_USABLE_MODEL",
                "Amazon Bedrock offers only explicit global or application model choices "
                "in this region, so no default model can be chosen. Choose another region, "
                "or register a model in config/custom_models.json.",
            ) from None
    try:
        persist(project_root, values)
    except (OSError, ValueError) as error:
        # ValueError covers a .env that is not UTF-8 (UnicodeDecodeError).
        _LOGGER.warning("Saving the Amazon Bedrock key to .env failed (%s)", type(error).__name__)
        raise ProviderSetupError(
            "SAVE_FAILED",
            "The key was verified but could not be saved to the project .env file.",
        ) from None
    environ.update(values)
    return BedrockSetupResult(region=clean_region, profiles=profiles, prepared=prepared)


def remove_bedrock(
    *,
    project_root: str | Path,
    environ: MutableMapping[str, str],
    remove: Callable[[str | Path, set[str]], None] = remove_saved_env_values,
) -> None:
    """Forget the Bedrock key and region in the project files, then in this process.

    Both files the app loads at startup (config/app.env and .env) are cleaned,
    so the key cannot come back after a restart. The files go first: if one
    cannot be rewritten, the key stays in use and the caller sees SAVE_FAILED.
    """
    try:
        remove(project_root, set(BEDROCK_ENV_KEYS))
    except (OSError, ValueError) as error:
        # ValueError covers a .env that is not UTF-8 (UnicodeDecodeError).
        _LOGGER.warning("Removing the Amazon Bedrock key from the project files failed (%s)", type(error).__name__)
        raise ProviderSetupError(
            "SAVE_FAILED",
            "The key could not be removed from the project .env or config/app.env file, "
            "so it is still saved and in use.",
        ) from None
    for name in BEDROCK_ENV_KEYS:
        environ.pop(name, None)


def bedrock_key_status(environ: Mapping[str, str]) -> dict[str, Any]:
    """Say whether a key is saved, and its region; nothing about the key itself."""
    key = next(
        (
            value
            for name in (BEDROCK_KEY_ENV, "AWS_BEARER_TOKEN_BEDROCK")
            if (value := str(environ.get(name, "") or "").strip())
        ),
        "",
    )
    region = next(
        (
            value
            for name in (BEDROCK_REGION_ENV, "AWS_REGION", "AWS_DEFAULT_REGION")
            if (value := str(environ.get(name, "") or "").strip())
        ),
        "",
    )
    return {
        "configured": bool(key),
        "region": region if _REGION_PATTERN.fullmatch(region) else None,
    }


def web_setup_available(environ: Mapping[str, str]) -> bool:
    """The web key screen writes the project .env, so it runs only natively."""
    return str(environ.get("REPORT_AGENT_CONTAINER", "") or "").strip() != "1"


__all__ = [
    "BEDROCK_ENV_KEYS",
    "BEDROCK_KEY_MAX_LENGTH",
    "BedrockSetupResult",
    "NO_MODELS_MESSAGE",
    "ProviderSetupError",
    "bedrock_key_status",
    "normalize_secret_input",
    "remove_bedrock",
    "validate_bedrock_key",
    "validate_bedrock_region",
    "verify_and_save_bedrock",
    "web_setup_available",
]

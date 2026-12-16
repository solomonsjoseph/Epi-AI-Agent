"""Verify, save and remove provider keys for the terminal menu and the web key screen.

Both the terminal provider menu (run_fastapi.py) and the web key screen call
these functions, so validation, verification and persistence cannot drift
apart. They cover the OpenAI, Anthropic and OpenRouter keys, the Amazon
Bedrock key and region, and the choice of a registered compatible endpoint.

A key is a secret: no message, exception or log line built here contains it.
Every error message is a fixed string chosen by error code; text that comes
back from a provider check is never reused. While a key is being verified,
DEBUG logging from the HTTP client libraries is held at INFO, because some of
them log request headers (the key travels as a bearer token) at DEBUG.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
from typing import Any, Literal

from dotenv import dotenv_values

from utils.env_loader import (
    local_env_path_for_project,
    persist_local_env_values,
    remove_saved_env_values,
)
from utils.model_runtime_profiles import (
    ENABLED_CUSTOM_ENDPOINTS_ENV,
    OPENROUTER_BASE_URL,
    PROVIDER_ANTHROPIC,
    PROVIDER_OPENAI,
    PROVIDER_OPENAI_COMPATIBLE,
    PROVIDER_OPENROUTER,
    PROVIDER_API_KEY_ENVS,
    CustomEndpointEntry,
    ModelRuntimeProfile,
    enabled_custom_endpoint_ids,
    load_compatible_model_profiles,
    load_custom_endpoint_entries,
)
from utils.provider_startup import ProviderCredentialError


_LOGGER = logging.getLogger(__name__)

BEDROCK_KEY_ENV = "BEDROCK_API_KEY"
BEDROCK_REGION_ENV = "BEDROCK_REGION"
BEDROCK_ENV_KEYS = frozenset({BEDROCK_KEY_ENV, "AWS_BEARER_TOKEN_BEDROCK", BEDROCK_REGION_ENV})
# The names a Bedrock key is read from, in the order utils.bedrock resolves them.
BEDROCK_KEY_NAMES = (BEDROCK_KEY_ENV, "AWS_BEARER_TOKEN_BEDROCK")

# The providers whose only setting is one API key, with their display labels.
KEY_PROVIDER_LABELS: Mapping[str, str] = {
    PROVIDER_OPENAI: "OpenAI",
    PROVIDER_ANTHROPIC: "Anthropic",
    PROVIDER_OPENROUTER: "OpenRouter",
}
KEY_PROVIDERS = tuple(KEY_PROVIDER_LABELS)

# A short-term Bedrock key wraps a presigned URL that can carry an STS session
# token, so it is far longer than a long-term key (one seen in use is 2288
# characters). 8192 leaves room for larger session tokens and still bounds the
# .env line and the request body. The other providers' keys are far shorter;
# the same bound keeps one rule for every key.
BEDROCK_KEY_MAX_LENGTH = 8192
PROVIDER_KEY_MAX_LENGTH = BEDROCK_KEY_MAX_LENGTH
BEDROCK_REGION_MAX_LENGTH = 32

# Provider keys are an ASCII prefix plus base64 (standard or URL-safe) or hex.
# Allowing only these characters rules out every line break Python's
# splitlines() knows, all control characters, whitespace, quotes, "#" and "$"
# (dotenv expands ${VAR}), so a saved key cannot add or change another .env
# setting.
_KEY_PATTERN = re.compile(r"[A-Za-z0-9+/=_.~:-]+")
# ASCII digits only: Python's \d also matches digits from other scripts.
_REGION_PATTERN = re.compile(r"[a-z]{2}(?:-[a-z]+)+-[0-9]+")

NO_MODELS_MESSAGE = "No supported native Converse/tool models were discovered in this region."
# The terminal menu shows the same two hints, word for word.
COMPATIBLE_ENDPOINTS_HINT = (
    "No compatible models are registered. Copy "
    "config/custom_models.example.json to "
    "config/custom_models.json, edit the endpoint, and retry."
)
OPENROUTER_MODELS_HINT = (
    "No OpenRouter models are registered. Copy "
    "config/custom_models.example.json to "
    "config/custom_models.json and list the OpenRouter "
    "models to enable."
)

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

# ProviderCredentialError.kind (utils.provider_startup) to a public code.
_CREDENTIAL_KIND_CODES = {
    "authentication": "PROVIDER_AUTHENTICATION_FAILED",
    "authorization": "PROVIDER_ACCESS_DENIED",
    "credits": "PROVIDER_NO_CREDITS",
    "temporary": "PROVIDER_RATE_LIMITED",
    "network": "PROVIDER_CONNECTION_FAILED",
    "missing": "KEY_MISSING",
}
_KEY_CHECK_MESSAGES = {
    "PROVIDER_AUTHENTICATION_FAILED": "{label} rejected the key. Check that you copied the whole key and that it is still active.",
    "PROVIDER_ACCESS_DENIED": "{label} accepted the key but did not allow listing models with it. Check the key's permissions.",
    "PROVIDER_NO_CREDITS": "The {label} account has no remaining credits. Add credits, then retry.",
    "PROVIDER_RATE_LIMITED": "{label} is limiting requests right now. Wait briefly, then retry.",
    "PROVIDER_CONNECTION_FAILED": "{label} could not be reached. Check the network, then retry.",
    "KEY_MISSING": "Paste your {label} API key.",
}
_KEY_CHECK_FALLBACK = "{label} could not check the key. Check the key and the network, then retry."

KeySource = Literal["saved", "environment", "not_set"]

PersistFn = Callable[[str | Path, dict[str, str]], None]
RemoveFn = Callable[[str | Path, set[str]], None]
# verify_provider_credential's shape: (provider, key, *, base_url=...).
CredentialVerifier = Callable[..., None]
# discover_openai_compatible_models' shape: (key, *, base_url=...).
CompatibleDiscoverer = Callable[..., Sequence[object]]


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


@dataclass(frozen=True)
class KeySetupResult:
    """A verified and saved provider key. The key itself is deliberately not kept."""

    provider: str
    prepared: Any = field(default=None, repr=False)


def provider_label(provider: str) -> str:
    if provider == "bedrock":
        return "Amazon Bedrock"
    if provider == PROVIDER_OPENAI_COMPATIBLE:
        return "Compatible endpoint"
    return KEY_PROVIDER_LABELS.get(provider, provider)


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


def validate_api_key(value: object, label: str) -> str:
    """Return the normalized key, or raise before it is sent anywhere."""
    if not isinstance(value, str):
        raise ProviderSetupError("KEY_MISSING", f"Paste your {label} API key.", "api_key")
    key = normalize_secret_input(value)
    if not key:
        raise ProviderSetupError("KEY_MISSING", f"Paste your {label} API key.", "api_key")
    if len(key) > PROVIDER_KEY_MAX_LENGTH:
        raise ProviderSetupError(
            "KEY_TOO_LONG",
            f"The key is longer than {PROVIDER_KEY_MAX_LENGTH} characters. "
            "Check that you copied only the key.",
            "api_key",
        )
    if not _KEY_PATTERN.fullmatch(key):
        raise ProviderSetupError(
            "KEY_INVALID_CHARACTERS",
            f"The key contains characters an {label} API key never has, "
            "such as spaces, line breaks or control characters. Copy the key again.",
            "api_key",
        )
    return key


def validate_bedrock_key(value: object) -> str:
    return validate_api_key(value, "Amazon Bedrock")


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


def _key_check_failure(label: str, kind: str, field: str | None = "api_key") -> ProviderSetupError:
    public_code = _CREDENTIAL_KIND_CODES.get(kind, "VERIFY_FAILED")
    template = _KEY_CHECK_MESSAGES.get(public_code, _KEY_CHECK_FALLBACK)
    return ProviderSetupError(public_code, f"{template.format(label=label)} Error: {public_code}", field)


# botocore logs each request, Authorization header included, at DEBUG; the
# OpenAI and Anthropic SDKs log request options at DEBUG.
_TRANSPORT_LOGGERS = ("botocore", "urllib3", "httpx", "httpcore", "langchain_aws", "openai", "anthropic")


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


def _prepare_or_fail(
    prepare: Callable[[Mapping[str, str]], Any] | None,
    candidate: Mapping[str, str],
    no_default_message: str,
) -> Any:
    """Run the caller's check of the environment a change would produce."""
    if prepare is None:
        return None
    try:
        return prepare(candidate)
    except ProviderSetupError:
        raise
    except ValueError:
        raise ProviderSetupError("NO_USABLE_MODEL", no_default_message) from None


def _persist_or_fail(persist: PersistFn, project_root: str | Path, values: dict[str, str], label: str) -> None:
    try:
        persist(project_root, values)
    except (OSError, ValueError) as error:
        # ValueError covers a .env that is not UTF-8 (UnicodeDecodeError).
        _LOGGER.warning("Saving the %s setting to .env failed (%s)", label, type(error).__name__)
        raise ProviderSetupError(
            "SAVE_FAILED",
            f"The {label} key was verified but could not be saved to the project .env file."
            if label != "Compatible endpoint"
            else "The endpoint choice could not be saved to the project .env file.",
        ) from None


def _remove_or_fail(remove: RemoveFn, project_root: str | Path, names: set[str], what: str) -> None:
    try:
        remove(project_root, names)
    except (OSError, ValueError) as error:
        # ValueError covers a .env that is not UTF-8 (UnicodeDecodeError).
        _LOGGER.warning("Removing the %s from the project files failed (%s)", what, type(error).__name__)
        raise ProviderSetupError(
            "SAVE_FAILED",
            f"The {what} could not be removed from the project .env or config/app.env file, "
            "so it is still saved and in use.",
        ) from None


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
    persist: PersistFn = persist_local_env_values,
    prepare: Callable[[Mapping[str, str], Mapping[str, ModelRuntimeProfile]], Any] | None = None,
) -> BedrockSetupResult:
    """Validate, verify by listing models, then save to .env and ``environ``.

    Nothing is saved unless discovery finds at least one supported model and
    ``prepare`` (when given) accepts the result. ``prepare`` receives the
    environment the key would produce and may raise ProviderSetupError.
    """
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
    prepared = _prepare_or_fail(
        None if prepare is None else (lambda env: prepare(env, profiles)),
        candidate,
        "Amazon Bedrock offers only explicit global or application model choices "
        "in this region, so no default model can be chosen. Choose another region, "
        "or register a model in config/custom_models.json.",
    )
    _persist_or_fail(persist, project_root, values, "Amazon Bedrock")
    environ.update(values)
    return BedrockSetupResult(region=clean_region, profiles=profiles, prepared=prepared)


def remove_bedrock(
    *,
    project_root: str | Path,
    environ: MutableMapping[str, str],
    remove: RemoveFn = remove_saved_env_values,
) -> None:
    """Forget the Bedrock key and region in the project files, then in this process.

    Both files the app loads at startup (config/app.env and .env) are cleaned,
    so the key cannot come back after a restart. The files go first: if one
    cannot be rewritten, the key stays in use and the caller sees SAVE_FAILED.
    """
    _remove_or_fail(remove, project_root, set(BEDROCK_ENV_KEYS), "key")
    for name in BEDROCK_ENV_KEYS:
        environ.pop(name, None)


def _key_provider_label(provider: object) -> str:
    label = KEY_PROVIDER_LABELS.get(provider) if isinstance(provider, str) else None
    if label is None:
        raise ProviderSetupError("PROVIDER_UNKNOWN", "Choose OpenAI, Anthropic or OpenRouter.")
    return label


def verify_and_save_provider_key(
    provider: str,
    api_key: object,
    *,
    project_root: str | Path,
    environ: MutableMapping[str, str],
    verifier: CredentialVerifier | None = None,
    persist: PersistFn = persist_local_env_values,
    prepare: Callable[[Mapping[str, str]], Any] | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
) -> KeySetupResult:
    """Validate an OpenAI, Anthropic or OpenRouter key, check it, then save it.

    The check is the terminal's: ``verifier(provider, key, base_url=...)``
    (verify_provider_credential by default). Nothing is saved unless the check
    passes and ``prepare`` (when given) accepts the environment the key would
    produce; ``prepare`` may raise ProviderSetupError.

    ``base_url`` and ``api_key_env`` default to the provider's own; startup
    passes a registered OpenRouter model's endpoint and key name instead.
    """
    label = _key_provider_label(provider)
    key = validate_api_key(api_key, label)
    check = verifier
    if check is None:
        from utils.provider_startup import verify_provider_credential

        check = verify_provider_credential
    if base_url is None and provider == PROVIDER_OPENROUTER:
        base_url = OPENROUTER_BASE_URL
    try:
        with _transport_debug_logging_held_at_info():
            check(provider, key, base_url=base_url)
    except ProviderCredentialError as error:
        raise _key_check_failure(label, str(getattr(error, "kind", ""))) from None
    except Exception as error:
        # Never log or repeat the text: a client error can embed request data.
        _LOGGER.warning("%s key check failed (%s)", label, type(error).__name__)
        raise _key_check_failure(label, "") from None
    values = {api_key_env or PROVIDER_API_KEY_ENVS[provider]: key}
    candidate = dict(environ) | values
    prepared = _prepare_or_fail(
        prepare,
        candidate,
        f"{label} offers no model that can be chosen by default here.",
    )
    _persist_or_fail(persist, project_root, values, label)
    environ.update(values)
    return KeySetupResult(provider=provider, prepared=prepared)


def remove_provider_key(
    provider: str,
    *,
    project_root: str | Path,
    environ: MutableMapping[str, str],
    remove: RemoveFn = remove_saved_env_values,
) -> None:
    """Forget an OpenAI, Anthropic or OpenRouter key in the project files, then here.

    Like remove_bedrock: config/app.env and .env are both cleaned, files first.
    """
    _key_provider_label(provider)
    name = PROVIDER_API_KEY_ENVS[provider]
    _remove_or_fail(remove, project_root, {name}, "key")
    environ.pop(name, None)


def saved_key_source(
    project_root: str | Path,
    environ: Mapping[str, str],
    names: Sequence[str],
) -> KeySource:
    """Say where the value in use for the first set name in ``names`` comes from.

    "saved" means the project .env holds that exact value, so this app wrote
    it (or could have) and may replace or remove it. "environment" means it
    comes from somewhere the app does not manage: the shell, which wins over
    .env at startup, or the shared config/app.env. A .env that cannot be read
    counts as "saved": the save or remove then reports the real error.
    """
    name, value = next(
        (
            (candidate, normalized)
            for candidate in names
            if (normalized := normalize_secret_input(str(environ.get(candidate, "") or "")))
        ),
        ("", ""),
    )
    if not value:
        return "not_set"
    path = local_env_path_for_project(project_root)
    try:
        saved = dotenv_values(path) if path.is_file() else {}
    except (OSError, ValueError):
        return "saved"
    return "saved" if normalize_secret_input(str(saved.get(name) or "")) == value else "environment"


def compatible_endpoint_options(environ: Mapping[str, str]) -> dict[str, str]:
    """The compatible endpoints the terminal offers, as id to label, in its order.

    Only these ids can be enabled: no URL is ever taken from the user here.
    The endpoints are the ones registered in config/custom_models.json.
    """
    from utils.model_availability import registered_model_profiles

    try:
        profiles = registered_model_profiles(environ)
        discovery_endpoints = load_custom_endpoint_entries(environ=environ)
    except ValueError:
        raise ProviderSetupError(
            "CONFIG_INVALID",
            "config/custom_models.json could not be read. Fix the file, then restart the app.",
        ) from None
    options = {
        profile.custom_endpoint_id: profile.base_label
        for profile in profiles.values()
        if profile.provider == PROVIDER_OPENAI_COMPATIBLE and profile.custom_endpoint_id
    }
    options.update(
        {endpoint_id: entry.label or endpoint_id for endpoint_id, entry in discovery_endpoints.items()}
    )
    return options


def select_compatible_endpoint(environ: Mapping[str, str], endpoint_id: object) -> str:
    """Return ``endpoint_id`` if it is one of the registered endpoints, else raise."""
    options = compatible_endpoint_options(environ)
    if not options:
        raise ProviderSetupError("NO_ENDPOINTS", COMPATIBLE_ENDPOINTS_HINT)
    if not isinstance(endpoint_id, str) or endpoint_id not in options:
        raise ProviderSetupError(
            "ENDPOINT_UNKNOWN",
            "Select one of the listed compatible endpoints.",
            "endpoint_id",
        )
    return endpoint_id


def discover_compatible_endpoint_profiles(
    entry: CustomEndpointEntry,
    environ: Mapping[str, str],
    discoverer: CompatibleDiscoverer,
) -> dict[str, ModelRuntimeProfile]:
    """List the models a discovery endpoint serves, as runtime profiles.

    Raises ProviderCredentialError or ValueError like the discoverer and the
    profile registry; the caller decides how to report them.
    """
    key = normalize_secret_input(environ.get(entry.api_key_env, "") if entry.api_key_env else "")
    remote_models = tuple(discoverer(key, base_url=entry.base_url))
    served_model_ids = tuple(
        str(getattr(value, "model_id", value) or "").strip() for value in remote_models
    )
    compatible_model_profiles = load_compatible_model_profiles(
        environ=environ,
        model_ids=served_model_ids,
    )
    return entry.profiles_for(remote_models, model_profiles=compatible_model_profiles)


def verify_compatible_endpoint(
    endpoint_id: str,
    environ: Mapping[str, str],
    *,
    verifier: CredentialVerifier,
    discoverer: CompatibleDiscoverer,
) -> dict[str, ModelRuntimeProfile]:
    """Check one registered endpoint as startup would, and return its usable models.

    A discovery endpoint lists its served models; a registered model's endpoint
    is checked with the same credential check startup uses. Errors are fixed
    messages; endpoint text is never forwarded.
    """
    from utils.model_availability import registered_model_profiles

    label = "The compatible endpoint"
    try:
        discovery = load_custom_endpoint_entries(environ=environ).get(endpoint_id)
        registered = {
            model_id: profile
            for model_id, profile in registered_model_profiles(environ).items()
            if profile.provider == PROVIDER_OPENAI_COMPATIBLE and profile.custom_endpoint_id == endpoint_id
        }
    except ValueError:
        raise ProviderSetupError(
            "CONFIG_INVALID",
            "config/custom_models.json could not be read. Fix the file, then restart the app.",
        ) from None
    key_env = discovery.api_key_env if discovery is not None else next(
        (profile.api_key_env for profile in registered.values() if profile.api_key_required),
        "",
    )
    key = normalize_secret_input(environ.get(key_env, "") if key_env else "")
    if key_env and not key:
        raise ProviderSetupError(
            "ENDPOINT_KEY_MISSING",
            f"This endpoint needs {key_env}. Set it in the project .env file, then retry.",
        )
    try:
        with _transport_debug_logging_held_at_info():
            if discovery is not None:
                profiles = discover_compatible_endpoint_profiles(discovery, environ, discoverer)
            else:
                for base_url in dict.fromkeys(profile.base_url for profile in registered.values()):
                    verifier(PROVIDER_OPENAI_COMPATIBLE, key, base_url=base_url)
                profiles = registered
    except ProviderCredentialError as error:
        raise _key_check_failure(label, str(getattr(error, "kind", "")), None) from None
    except Exception as error:
        _LOGGER.warning("Compatible endpoint check failed (%s)", type(error).__name__)
        raise ProviderSetupError(
            "ENDPOINT_CHECK_FAILED",
            "The compatible endpoint did not return a usable model list. "
            "Check the endpoint and the server it points to, then retry. Error: ENDPOINT_CHECK_FAILED",
        ) from None
    if not profiles:
        raise ProviderSetupError(
            "ENDPOINT_CHECK_FAILED",
            "The compatible endpoint offers no model. Error: ENDPOINT_CHECK_FAILED",
        )
    return dict(profiles)


def enable_compatible_endpoint(
    endpoint_id: object,
    *,
    project_root: str | Path,
    environ: MutableMapping[str, str],
    persist: PersistFn = persist_local_env_values,
    prepare: Callable[[Mapping[str, str]], Any] | None = None,
) -> Any:
    """Make ``endpoint_id`` the enabled compatible endpoint, as the terminal does.

    The id must be one of compatible_endpoint_options. ``prepare`` (the web
    key screen's check) receives the environment the choice would produce and
    may raise ProviderSetupError; nothing is saved unless it passes. Returns
    what ``prepare`` returned.
    """
    selected = select_compatible_endpoint(environ, endpoint_id)
    values = {ENABLED_CUSTOM_ENDPOINTS_ENV: selected}
    candidate = dict(environ) | values
    prepared = _prepare_or_fail(
        prepare,
        candidate,
        "The compatible endpoint offers no model that can be chosen by default.",
    )
    _persist_or_fail(persist, project_root, values, "Compatible endpoint")
    environ.update(values)
    return prepared


def disable_compatible_endpoint(
    endpoint_id: object,
    *,
    project_root: str | Path,
    environ: MutableMapping[str, str],
    persist: PersistFn = persist_local_env_values,
    remove: RemoveFn = remove_saved_env_values,
    prepare: Callable[[Mapping[str, str]], Any] | None = None,
) -> Any:
    """Stop using ``endpoint_id``; other enabled endpoints stay enabled."""
    enabled = enabled_custom_endpoint_ids(environ)
    if not isinstance(endpoint_id, str) or endpoint_id not in enabled:
        raise ProviderSetupError(
            "ENDPOINT_NOT_ENABLED",
            "That compatible endpoint is not enabled.",
            "endpoint_id",
        )
    remaining = ",".join(item for item in enabled if item != endpoint_id)
    candidate = {
        name: value for name, value in environ.items() if name != ENABLED_CUSTOM_ENDPOINTS_ENV
    } | ({ENABLED_CUSTOM_ENDPOINTS_ENV: remaining} if remaining else {})
    prepared = _prepare_or_fail(
        prepare,
        candidate,
        "Disabling this endpoint would leave no model that can be chosen by default.",
    )
    if remaining:
        _persist_or_fail(persist, project_root, {ENABLED_CUSTOM_ENDPOINTS_ENV: remaining}, "Compatible endpoint")
        environ[ENABLED_CUSTOM_ENDPOINTS_ENV] = remaining
    else:
        _remove_or_fail(remove, project_root, {ENABLED_CUSTOM_ENDPOINTS_ENV}, "endpoint choice")
        environ.pop(ENABLED_CUSTOM_ENDPOINTS_ENV, None)
    return prepared


def bedrock_key_status(environ: Mapping[str, str]) -> dict[str, Any]:
    """Say whether a key is saved, and its region; nothing about the key itself."""
    key = next(
        (
            value
            for name in BEDROCK_KEY_NAMES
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
    "BEDROCK_KEY_NAMES",
    "BedrockSetupResult",
    "COMPATIBLE_ENDPOINTS_HINT",
    "KEY_PROVIDERS",
    "KEY_PROVIDER_LABELS",
    "KeySetupResult",
    "KeySource",
    "NO_MODELS_MESSAGE",
    "OPENROUTER_MODELS_HINT",
    "ProviderSetupError",
    "bedrock_key_status",
    "compatible_endpoint_options",
    "disable_compatible_endpoint",
    "discover_compatible_endpoint_profiles",
    "enable_compatible_endpoint",
    "normalize_secret_input",
    "provider_label",
    "remove_bedrock",
    "remove_provider_key",
    "saved_key_source",
    "select_compatible_endpoint",
    "validate_api_key",
    "validate_bedrock_key",
    "validate_bedrock_region",
    "verify_and_save_bedrock",
    "verify_and_save_provider_key",
    "verify_compatible_endpoint",
    "web_setup_available",
]

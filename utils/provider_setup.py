"""Verify, save and remove provider keys for the terminal menu and the web key screen.

Both the terminal provider menu (run_fastapi.py) and the web key screen call
these functions, so validation, verification and persistence cannot drift
apart. They cover the OpenAI, Anthropic and OpenRouter keys, the Amazon
Bedrock key and region, and the choice of a registered compatible endpoint.

Every read, write, removal and source lookup of a stored key goes through one
KeyStore. The OS keychain (utils.keychain_store) is the preferred backend; the
project .env (owner-only, mode 600) is the fallback and keeps the settings
that are not secrets, such as the Bedrock region.

A key is a secret: no message, exception or log line built here contains it.
Each save, replace and remove logs one line naming the provider and the
action only.
Every error message is a fixed string chosen by error code; text that comes
back from a provider check is never reused. While a key is being verified,
DEBUG logging from the HTTP client libraries is held at INFO, because some of
them log request headers (the key travels as a bearer token) at DEBUG.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterator, Mapping, MutableMapping, Sequence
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

# Where the value in use comes from, in store-neutral words: "app store" (held
# by this app's KeyStore, so the app may replace or remove it), "environment"
# (the shell or the shared config/app.env, read-only here), or "none".
KeySource = Literal["app store", "environment", "none"]
# Where the app store keeps a value: the OS keychain or the protected file.
StoreLocation = Literal["keychain", "file"]

# How keys are kept: "auto" (the keychain when usable, else the file), "file",
# or "env" (keys come from the environment the platform injects, read-only).
KEY_STORE_MODE_ENV = "REPORT_AGENT_KEY_STORE"
KeyStoreMode = Literal["auto", "file", "env"]
_KEY_STORE_MODES: tuple[KeyStoreMode, ...] = ("auto", "file", "env")

PersistFn = Callable[[str | Path, dict[str, str]], None]
RemoveFn = Callable[[str | Path, set[str]], None]
# verify_provider_credential's shape: (provider, key, *, base_url=...).
CredentialVerifier = Callable[..., None]
# discover_openai_compatible_models' shape: (key, *, base_url=...).
CompatibleDiscoverer = Callable[..., Sequence[object]]


class KeyStore(ABC):
    """Where this app keeps the keys and settings it manages.

    ``set`` and ``remove`` raise OSError or ValueError when the backend cannot
    be written; ``get`` raises them when it cannot be read. Callers turn those
    into SAVE_FAILED; no error text from a backend is shown to the user.
    """

    @abstractmethod
    def get(self, name: str) -> str | None:
        """The stored value of ``name``, normalized, or None when not stored."""

    @abstractmethod
    def set(self, values: Mapping[str, str]) -> None:
        """Store every value at once, replacing any old value of each name."""

    @abstractmethod
    def remove(self, names: Collection[str]) -> None:
        """Forget every name, so no stored value of it comes back at startup."""

    def source(self, environ: Mapping[str, str], names: Sequence[str]) -> KeySource:
        """Say where the values in use for ``names`` come from, all names considered.

        "app store" means this store holds the exact value of every set name,
        so this app may replace or remove them. "environment" means at least
        one set name comes from somewhere the app does not manage (the shell,
        which wins at startup, or the shared config/app.env). "none" means no
        name is set. A store that cannot be read counts as "app store": the
        save or remove then reports the real error.
        """
        in_use = {
            name: value
            for name in names
            if (value := normalize_secret_input(str(environ.get(name, "") or "")))
        }
        if not in_use:
            return "none"
        try:
            held = all(self.get(name) == value for name, value in in_use.items())
        except (OSError, ValueError):
            return "app store"
        return "app store" if held else "environment"

    def held_names(self, environ: Mapping[str, str], names: Collection[str]) -> set[str]:
        """The names in ``names`` whose value in use is the one this store holds."""
        return {name for name in names if self.source(environ, (name,)) == "app store"}

    def stored_in(self, environ: Mapping[str, str], names: Sequence[str]) -> StoreLocation | None:
        """Where this store keeps the values in use for ``names``; None when it does not hold them.

        A backend that is neither the keychain nor the file says None.
        """
        return None

    def keychain_copies_may_remain(self) -> bool:
        """True when a keychain copy of a key could not be deleted and is ignored instead."""
        return False


class DotenvKeyStore(KeyStore):
    """The project .env file, rewritten atomically and owner-only (mode 600).

    ``remove`` also strips this app's own copies from the shared
    config/app.env (a value equal to the one removed from .env) and leaves
    every other value there alone. ``persist`` and ``remove_values`` are the
    file writers, replaceable in tests.
    """

    def __init__(
        self,
        project_root: str | Path,
        *,
        persist: PersistFn = persist_local_env_values,
        remove_values: RemoveFn = remove_saved_env_values,
    ) -> None:
        self._project_root = project_root
        self._persist = persist
        self._remove_values = remove_values

    def get(self, name: str) -> str | None:
        path = local_env_path_for_project(self._project_root)
        if not path.is_file():
            return None
        value = normalize_secret_input(str(dotenv_values(path).get(name) or ""))
        return value or None

    def set(self, values: Mapping[str, str]) -> None:
        self._persist(self._project_root, dict(values))

    def remove(self, names: Collection[str]) -> None:
        self._remove_values(self._project_root, set(names))

    def stored_in(self, environ: Mapping[str, str], names: Sequence[str]) -> StoreLocation | None:
        return "file" if self.source(environ, names) == "app store" else None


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


def _is_stored(store: KeyStore, name: str) -> bool:
    try:
        return store.get(name) is not None
    except (OSError, ValueError):
        return False


def _store_or_fail(store: KeyStore, values: dict[str, str], label: str) -> None:
    try:
        store.set(values)
    except (OSError, ValueError) as error:
        # ValueError covers a stored file that is not UTF-8 (UnicodeDecodeError).
        _LOGGER.warning("Storing the %s setting failed (%s)", label, type(error).__name__)
        raise ProviderSetupError(
            "SAVE_FAILED",
            f"The {label} key was verified but could not be saved in this app."
            if label != "Compatible endpoint"
            else "The endpoint choice could not be saved in this app.",
        ) from None


def _unstore_or_fail(store: KeyStore, names: set[str], what: str) -> None:
    try:
        store.remove(names)
    except (OSError, ValueError) as error:
        _LOGGER.warning("Removing the %s from the app store failed (%s)", what, type(error).__name__)
        raise ProviderSetupError(
            "SAVE_FAILED",
            f"The {what} could not be removed from this app, so it is still saved and in use.",
        ) from None


def _log_key_change(label: str, action: str) -> None:
    """One line per change: provider and action only, never key text."""
    _LOGGER.info("%s key %s.", label, action)


def default_bedrock_discoverer(environ: Mapping[str, str]) -> Mapping[str, ModelRuntimeProfile]:
    from utils.bedrock import discover_bedrock_profiles

    return discover_bedrock_profiles(environ)


def verify_and_save_bedrock(
    api_key: object,
    region: object,
    *,
    store: KeyStore,
    environ: MutableMapping[str, str],
    discoverer: Callable[[Mapping[str, str]], Mapping[str, ModelRuntimeProfile]] | None = None,
    prepare: Callable[[Mapping[str, str], Mapping[str, ModelRuntimeProfile]], Any] | None = None,
) -> BedrockSetupResult:
    """Validate, verify by listing models, then save to ``store`` and ``environ``.

    Nothing is saved unless discovery finds at least one supported model and
    ``prepare`` (when given) accepts the result. ``prepare`` receives the
    environment the key would produce and may raise ProviderSetupError.
    """
    key = validate_bedrock_key(api_key)
    clean_region = validate_bedrock_region(region)
    # A region the shell or config/app.env sets wins at the next start, so
    # it is used as it is and never stored; another region is refused.
    store_region = store.source(environ, (BEDROCK_REGION_ENV,)) != "environment"
    if not store_region and clean_region != str(environ.get(BEDROCK_REGION_ENV, "")).strip():
        raise ProviderSetupError(
            "KEY_READ_ONLY",
            "The region is set in the environment (your shell or the shared config file) as "
            f"{str(environ.get(BEDROCK_REGION_ENV, '')).strip()}. Use that region, or change it there.",
            "region",
        )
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
    replacing = _is_stored(store, BEDROCK_KEY_ENV)
    stored_values = values if store_region else {BEDROCK_KEY_ENV: key}
    _store_or_fail(store, stored_values, "Amazon Bedrock")
    environ.update(stored_values)
    _log_key_change("Amazon Bedrock", "replaced" if replacing else "saved")
    return BedrockSetupResult(region=clean_region, profiles=profiles, prepared=prepared)


def remove_bedrock(
    *,
    store: KeyStore,
    environ: MutableMapping[str, str],
) -> None:
    """Forget the Bedrock key and region in the store, then in this process.

    The store goes first: if it cannot be written, the key stays in use and
    the caller sees SAVE_FAILED. Only names whose value in use came from the
    store leave this process; a token or region from the shell or the shared
    config file stays.
    """
    held = store.held_names(environ, BEDROCK_ENV_KEYS)
    _unstore_or_fail(store, set(BEDROCK_ENV_KEYS), "key")
    for name in held:
        environ.pop(name, None)
    _log_key_change("Amazon Bedrock", "removed")


def _key_provider_label(provider: object) -> str:
    label = KEY_PROVIDER_LABELS.get(provider) if isinstance(provider, str) else None
    if label is None:
        raise ProviderSetupError("PROVIDER_UNKNOWN", "Choose OpenAI, Anthropic or OpenRouter.")
    return label


def verify_and_save_provider_key(
    provider: str,
    api_key: object,
    *,
    store: KeyStore,
    environ: MutableMapping[str, str],
    verifier: CredentialVerifier | None = None,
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
    replacing = any(_is_stored(store, name) for name in values)
    _store_or_fail(store, values, label)
    environ.update(values)
    _log_key_change(label, "replaced" if replacing else "saved")
    return KeySetupResult(provider=provider, prepared=prepared)


def remove_provider_key(
    provider: str,
    *,
    store: KeyStore,
    environ: MutableMapping[str, str],
) -> None:
    """Forget an OpenAI, Anthropic or OpenRouter key in the store, then here."""
    label = _key_provider_label(provider)
    name = PROVIDER_API_KEY_ENVS[provider]
    held = store.held_names(environ, (name,))
    _unstore_or_fail(store, {name}, "key")
    for held_name in held:
        environ.pop(held_name, None)
    _log_key_change(label, "removed")


def key_names(provider: str) -> tuple[str, ...]:
    """The names a provider's key is read from: Bedrock has two, the others one."""
    if provider == "bedrock":
        return BEDROCK_KEY_NAMES
    _key_provider_label(provider)
    return (PROVIDER_API_KEY_ENVS[provider],)


def move_key_to_keychain(
    provider: str,
    *,
    store: KeyStore,
    environ: Mapping[str, str],
) -> None:
    """Move a key this app keeps in the protected file into the keychain.

    The keychain copy is written and read back first; the file line goes only
    after the read-back matches, so a failed move deletes nothing. The value in
    use does not change, so this process keeps working as it was.
    """
    from utils.keychain_store import KeychainKeyStore

    label = provider_label(provider)
    names = key_names(provider)
    if not isinstance(store, KeychainKeyStore):
        raise ProviderSetupError(
            "KEYCHAIN_UNAVAILABLE",
            "No keychain is available on this computer, so the key stays in the protected file.",
        )
    try:
        in_file = store.file_held_names(environ, names)
    except (OSError, ValueError) as error:
        _LOGGER.warning("Checking where the %s key is saved failed (%s)", label, type(error).__name__)
        raise ProviderSetupError(
            "MOVE_FAILED",
            f"The {label} key could not be moved to the keychain because the keychain could not be read. "
            "The key is unchanged and still in use.",
        ) from None
    if not in_file:
        raise ProviderSetupError(
            "KEY_NOT_IN_FILE",
            f"The {label} key is not saved in the protected file, so there is nothing to move.",
        )
    try:
        store.move_to_keychain(in_file)
    except (OSError, ValueError) as error:
        _LOGGER.warning("Moving the %s key to the keychain failed (%s)", label, type(error).__name__)
        raise ProviderSetupError(
            "MOVE_FAILED",
            f"The {label} key could not be moved to the keychain. "
            "It is still saved in the protected file and in use.",
        ) from None
    _log_key_change(label, "moved to keychain")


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
            f"This endpoint needs {key_env}. Set it in the environment, then restart the app.",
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
    store: KeyStore,
    environ: MutableMapping[str, str],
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
    _store_or_fail(store, values, "Compatible endpoint")
    environ.update(values)
    _LOGGER.info("Compatible endpoint enabled.")
    return prepared


def disable_compatible_endpoint(
    endpoint_id: object,
    *,
    store: KeyStore,
    environ: MutableMapping[str, str],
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
        _store_or_fail(store, {ENABLED_CUSTOM_ENDPOINTS_ENV: remaining}, "Compatible endpoint")
        environ[ENABLED_CUSTOM_ENDPOINTS_ENV] = remaining
    else:
        _unstore_or_fail(store, {ENABLED_CUSTOM_ENDPOINTS_ENV}, "endpoint choice")
        environ.pop(ENABLED_CUSTOM_ENDPOINTS_ENV, None)
    _LOGGER.info("Compatible endpoint disabled.")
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


def key_store_mode(environ: Mapping[str, str]) -> KeyStoreMode:
    """The key store mode REPORT_AGENT_KEY_STORE asks for; a container is always "env".

    Raises ValueError for any other value, so a typo fails at startup instead
    of silently choosing a store.
    """
    if str(environ.get("REPORT_AGENT_CONTAINER", "") or "").strip() == "1":
        return "env"
    raw = str(environ.get(KEY_STORE_MODE_ENV, "") or "").strip().lower() or "auto"
    for mode in _KEY_STORE_MODES:
        if raw == mode:
            return mode
    raise ValueError(f"{KEY_STORE_MODE_ENV} must be one of: {', '.join(_KEY_STORE_MODES)}.")


def keys_from_environment(environ: Mapping[str, str]) -> bool:
    """True in a container or with REPORT_AGENT_KEY_STORE=env: keys are injected, read-only.

    Lenient on purpose: an unknown mode is reported by key_store_mode at
    startup, and here only "env" or a container count.
    """
    try:
        return key_store_mode(environ) == "env"
    except ValueError:
        return False


def web_setup_available(environ: Mapping[str, str]) -> bool:
    """The web key screen writes the app's key store, so it never runs on injected keys."""
    return not keys_from_environment(environ)


__all__ = [
    "BEDROCK_ENV_KEYS",
    "BEDROCK_KEY_MAX_LENGTH",
    "BEDROCK_KEY_NAMES",
    "BedrockSetupResult",
    "COMPATIBLE_ENDPOINTS_HINT",
    "KEY_PROVIDERS",
    "KEY_PROVIDER_LABELS",
    "KeySetupResult",
    "DotenvKeyStore",
    "KEY_STORE_MODE_ENV",
    "KeySource",
    "KeyStore",
    "KeyStoreMode",
    "StoreLocation",
    "NO_MODELS_MESSAGE",
    "OPENROUTER_MODELS_HINT",
    "ProviderSetupError",
    "bedrock_key_status",
    "compatible_endpoint_options",
    "disable_compatible_endpoint",
    "discover_compatible_endpoint_profiles",
    "enable_compatible_endpoint",
    "key_names",
    "key_store_mode",
    "keys_from_environment",
    "move_key_to_keychain",
    "normalize_secret_input",
    "provider_label",
    "remove_bedrock",
    "remove_provider_key",
    "select_compatible_endpoint",
    "validate_api_key",
    "validate_bedrock_key",
    "validate_bedrock_region",
    "verify_and_save_bedrock",
    "verify_and_save_provider_key",
    "verify_compatible_endpoint",
    "web_setup_available",
]

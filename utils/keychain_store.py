"""The OS keychain as the app's key store, with the protected file as the fallback.

The ``keyring`` package reaches the macOS Keychain, the Windows Credential
Locker and the Linux Secret Service. At startup ``open_key_store`` picks the
store once: the keychain when keyring has a real backend and a probe item
written there reads back the same, else the project .env file (owner-only,
mode 600), else, in a container or with REPORT_AGENT_KEY_STORE=env, the
environment the platform injects (read-only in the web key screen).

Only secrets (names ending in _API_KEY, and AWS_BEARER_TOKEN_BEDROCK) go to the
keychain. Settings that are not secrets, such as the Bedrock region and the
enabled endpoint, stay in the file. A key is never kept in both places: once a
keychain write reads back the same, the file's line for that name goes.

keyring has no way to list items, so the startup load asks for a fixed set of
names: the built-in providers' key names and the key names registered models
use. No message, exception or log line built here contains a key.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
import secrets
from typing import Any, Literal

from utils.model_runtime_profiles import PROVIDER_API_KEY_ENVS
from utils.provider_setup import (
    BEDROCK_KEY_NAMES,
    DotenvKeyStore,
    KeyStore,
    StoreLocation,
    key_store_mode,
    normalize_secret_input,
)


_LOGGER = logging.getLogger(__name__)

KEYCHAIN_SERVICE_ENV = "REPORT_AGENT_KEYCHAIN_SERVICE"
DEFAULT_KEYCHAIN_SERVICE = "epi-ai-agent"
_SERVICE_MAX_LENGTH = 128
# The item the startup probe writes, reads back and deletes.
_PROBE_NAME = "startup-check"

StoreKind = Literal["keychain", "file", "environment"]

KEYCHAIN_MESSAGE = "Saved in your computer's secure keychain."
FILE_FALLBACK_MESSAGE = "Saved in a protected file (mode 600) because no keychain is available."
FILE_CHOSEN_MESSAGE = "Saved in a protected file (mode 600), as the key store setting asks."
FILE_MESSAGE = "Saved in a protected file (mode 600)."
ENVIRONMENT_MESSAGE = "Keys come from the environment this app runs in, so they are read-only here."


class KeychainUnavailableError(OSError):
    """The keychain could not be read or written. Carries no backend text."""

    def __init__(self) -> None:
        super().__init__("The keychain could not be used.")


def is_secret_name(name: str) -> bool:
    """The names whose values are secrets, so they belong in the keychain."""
    return name.endswith("_API_KEY") or name == "AWS_BEARER_TOKEN_BEDROCK"


class KeychainKeyStore(KeyStore):
    """Secrets in the OS keychain; settings, and older file copies of keys, in the file.

    ``get`` of a secret prefers the keychain and falls back to the file, where
    an older version of this app saved keys; both are this app's own, so both
    count as "app store". ``set`` writes the keychain, reads every value back,
    and only then drops the file's lines for those names; if any step fails,
    the keychain items are put back as they were and the error goes on.
    """

    def __init__(self, backend: Any, *, service: str, file_store: DotenvKeyStore) -> None:
        self._backend = backend
        self._service = service
        self._file = file_store

    # --- keychain access, every error turned into one store-neutral OSError ----

    def keychain_value(self, name: str) -> str | None:
        """The keychain's value of ``name``, normalized, or None when it holds none."""
        try:
            value = self._backend.get_password(self._service, name)
        except Exception:
            # keyring raises KeyringError subclasses and platform errors alike.
            raise KeychainUnavailableError() from None
        if value is None:
            return None
        if not isinstance(value, str):
            raise KeychainUnavailableError()
        return normalize_secret_input(value) or None

    def _write(self, name: str, value: str) -> None:
        try:
            self._backend.set_password(self._service, name, value)
        except Exception:
            raise KeychainUnavailableError() from None

    def _delete(self, name: str) -> None:
        """Delete ``name``; deleting an item that is not there is not an error."""
        if self.keychain_value(name) is None:
            return
        try:
            self._backend.delete_password(self._service, name)
        except Exception:
            raise KeychainUnavailableError() from None
        if self.keychain_value(name) is not None:
            raise KeychainUnavailableError()

    def _restore(self, previous: Mapping[str, str | None]) -> None:
        """Put keychain items back as they were; a failure here is logged, never raised."""
        for name, value in previous.items():
            try:
                if value is None:
                    self._delete(name)
                else:
                    self._write(name, value)
            except KeychainUnavailableError:
                _LOGGER.warning("Restoring a keychain item after a failed change failed")

    def _write_verified(self, values: Mapping[str, str]) -> dict[str, str | None]:
        """Write every value, then read each back; on any failure restore and raise.

        Returns the values the keychain held before, for a later rollback.
        """
        previous = {name: self.keychain_value(name) for name in values}
        try:
            for name, value in values.items():
                self._write(name, value)
            for name, value in values.items():
                if self.keychain_value(name) != value:
                    raise KeychainUnavailableError()
        except KeychainUnavailableError:
            self._restore(previous)
            raise
        return previous

    # --- KeyStore ----------------------------------------------------------------

    def get(self, name: str) -> str | None:
        if is_secret_name(name):
            value = self.keychain_value(name)
            if value is not None:
                return value
        return self._file.get(name)

    def set(self, values: Mapping[str, str]) -> None:
        keys = {name: value for name, value in values.items() if is_secret_name(name)}
        settings = {name: value for name, value in values.items() if not is_secret_name(name)}
        previous = self._write_verified(keys) if keys else {}
        try:
            if settings:
                self._file.set(settings)
            if keys:
                # Never two places: the file's copy of each key name goes,
                # whatever its value (an older key is a stale secret).
                self._file.remove(set(keys))
        except (OSError, ValueError):
            self._restore(previous)
            raise

    def remove(self, names: Collection[str]) -> None:
        # The file goes first: if the keychain then fails, the key is still
        # saved there, as the caller's error message says.
        self._file.remove(set(names))
        for name in names:
            if is_secret_name(name):
                self._delete(name)

    def stored_in(self, environ: Mapping[str, str], names: Sequence[str]) -> StoreLocation | None:
        if self.source(environ, names) != "app store":
            return None
        try:
            return "file" if self.file_held_names(environ, names) else "keychain"
        except (OSError, ValueError):
            return None

    # --- moving a key out of the file ------------------------------------------

    def file_held_names(self, environ: Mapping[str, str], names: Sequence[str]) -> tuple[str, ...]:
        """The secret names in ``names`` whose value in use only the file holds."""
        held: list[str] = []
        for name in names:
            value = normalize_secret_input(str(environ.get(name, "") or ""))
            if not value or not is_secret_name(name):
                continue
            if self.keychain_value(name) != value and self._file.get(name) == value:
                held.append(name)
        return tuple(held)

    def drop_file_copies(self, names: Collection[str]) -> tuple[str, ...]:
        """Drop each file line whose value equals the keychain's; return the names that differ.

        An equal copy is a duplicate this app left behind, so removing it loses
        nothing. A different value (for example one typed into the file by
        hand) is left alone: the keychain value is the one in use.
        """
        duplicates: set[str] = set()
        differing: list[str] = []
        for name in names:
            if not is_secret_name(name):
                continue
            in_keychain = self.keychain_value(name)
            in_file = self._file.get(name)
            if in_keychain is None or in_file is None:
                continue
            if in_file == in_keychain:
                duplicates.add(name)
            else:
                differing.append(name)
        if duplicates:
            self._file.remove(duplicates)
        return tuple(differing)

    def move_to_keychain(self, names: Collection[str]) -> None:
        """Copy each file value into the keychain, read it back, then drop the file line.

        Raises OSError or ValueError with nothing deleted from the file when
        the write or the read-back fails, or when the file cannot be rewritten
        (the keychain items are then put back as they were).
        """
        values: dict[str, str] = {}
        for name in names:
            value = self._file.get(name)
            if value is None or not is_secret_name(name):
                raise ValueError("Only a key saved in the protected file can be moved.")
            values[name] = value
        previous = self._write_verified(values)
        try:
            self._file.remove(set(values))
        except (OSError, ValueError):
            self._restore(previous)
            raise


@dataclass(frozen=True)
class KeyStoreChoice:
    """The store picked at startup, and how the web key screen describes it."""

    store: KeyStore
    kind: StoreKind
    message: str

    @property
    def keychain_available(self) -> bool:
        return isinstance(self.store, KeychainKeyStore)


def file_choice(project_root: str | Path, message: str = FILE_MESSAGE) -> KeyStoreChoice:
    return KeyStoreChoice(store=DotenvKeyStore(project_root), kind="file", message=message)


def keychain_service(environ: Mapping[str, str]) -> str:
    """The keychain service name: REPORT_AGENT_KEYCHAIN_SERVICE, else epi-ai-agent."""
    service = str(environ.get(KEYCHAIN_SERVICE_ENV, "") or "").strip() or DEFAULT_KEYCHAIN_SERVICE
    if len(service) > _SERVICE_MAX_LENGTH or not service.isprintable():
        raise ValueError(
            f"{KEYCHAIN_SERVICE_ENV} must be printable text of at most {_SERVICE_MAX_LENGTH} characters."
        )
    return service


def _unusable_reason(backend: Any) -> str | None:
    """Why ``backend`` cannot keep keys safely, or None when it can."""
    from keyring.backends import chainer, fail, null

    if isinstance(backend, fail.Keyring):
        return "no keyring backend"
    if isinstance(backend, null.Keyring):
        return "the null keyring backend"
    if isinstance(backend, chainer.ChainerBackend) and not chainer.ChainerBackend.backends:
        return "a keyring chain with no usable backend"
    if type(backend).__module__.startswith("keyrings.alt"):
        # keyrings.alt keeps secrets in a plain or weakly encrypted file.
        return "a file-based keyring backend"
    return None


def _probe(backend: Any, service: str) -> bool:
    """Write a random probe item, read it back, delete it; True only on an exact match."""
    value = secrets.token_urlsafe(24)
    try:
        backend.set_password(service, _PROBE_NAME, value)
        matches = backend.get_password(service, _PROBE_NAME) == value
    except Exception as error:
        _LOGGER.warning("The keychain check failed (%s)", type(error).__name__)
        matches = False
    try:
        backend.delete_password(service, _PROBE_NAME)
    except Exception:
        # Absent after a failed write, or a backend that cannot delete:
        # either way the probe value is random and holds no secret.
        pass
    return matches


def select_key_store(
    project_root: str | Path,
    environ: Mapping[str, str],
    *,
    backend: Any = None,
) -> KeyStoreChoice:
    """Pick the store once at startup; ``backend`` replaces keyring's own in tests.

    Raises ValueError for an unknown REPORT_AGENT_KEY_STORE or keychain
    service setting.
    """
    mode = key_store_mode(environ)
    if mode == "env":
        return KeyStoreChoice(store=DotenvKeyStore(project_root), kind="environment", message=ENVIRONMENT_MESSAGE)
    if mode == "file":
        return file_choice(project_root, FILE_CHOSEN_MESSAGE)
    service = keychain_service(environ)
    if backend is None:
        try:
            import keyring

            backend = keyring.get_keyring()
        except Exception as error:
            # ImportError when keyring is not installed; anything else is a
            # broken keyring configuration. Either way the file still works.
            _LOGGER.warning("No keychain: keyring could not start (%s)", type(error).__name__)
            return file_choice(project_root, FILE_FALLBACK_MESSAGE)
    try:
        reason = _unusable_reason(backend)
    except ImportError:
        reason = "keyring is not installed"
    if reason is not None:
        _LOGGER.warning("No keychain: %s; keys are saved in the protected file.", reason)
        return file_choice(project_root, FILE_FALLBACK_MESSAGE)
    if not _probe(backend, service):
        _LOGGER.warning("No keychain: a test item did not read back; keys are saved in the protected file.")
        return file_choice(project_root, FILE_FALLBACK_MESSAGE)
    store = KeychainKeyStore(backend, service=service, file_store=DotenvKeyStore(project_root))
    return KeyStoreChoice(store=store, kind="keychain", message=KEYCHAIN_MESSAGE)


def startup_key_names(environ: Mapping[str, str]) -> tuple[str, ...]:
    """The key names the startup load asks the keychain for."""
    names = [*PROVIDER_API_KEY_ENVS.values(), *BEDROCK_KEY_NAMES]
    from utils.model_availability import registered_model_profiles

    try:
        profiles = registered_model_profiles(environ)
    except ValueError:
        # A broken config/custom_models.json is reported where it is used.
        profiles = {}
    names.extend(profile.api_key_env for profile in profiles.values() if profile.api_key_env)
    return tuple(name for name in dict.fromkeys(names) if is_secret_name(name))


def load_keychain_keys(
    choice: KeyStoreChoice,
    environ: MutableMapping[str, str],
    protected: Collection[str],
) -> None:
    """Put the keychain's keys into ``environ``, so a restart keeps them.

    A name in ``protected`` (set by the shell) is never overwritten. A keychain
    key wins over a file or config/app.env value of the same name, as a .env
    value wins over config/app.env. A file line equal to the keychain value
    is a leftover duplicate and is removed, so a key is kept in one place.
    """
    store = choice.store
    if not isinstance(store, KeychainKeyStore):
        return
    loaded: list[str] = []
    for name in startup_key_names(environ):
        if name in protected:
            continue
        try:
            value = store.keychain_value(name)
        except KeychainUnavailableError:
            _LOGGER.warning("Reading a key from the keychain failed at startup")
            continue
        if value is not None:
            environ[name] = value
            loaded.append(name)
    try:
        differing = store.drop_file_copies(loaded)
    except (OSError, ValueError) as error:
        _LOGGER.warning("Removing a duplicate key from the protected file failed (%s)", type(error).__name__)
        return
    for name in differing:
        _LOGGER.warning(
            "The protected file holds a different %s than the keychain; the keychain copy is used.",
            name,
        )


def open_key_store(
    project_root: str | Path,
    environ: MutableMapping[str, str],
    protected: Collection[str],
    *,
    backend: Any = None,
) -> KeyStoreChoice:
    """Pick the store and load the keychain's keys: the one startup call."""
    choice = select_key_store(project_root, environ, backend=backend)
    load_keychain_keys(choice, environ, protected)
    return choice


__all__ = [
    "DEFAULT_KEYCHAIN_SERVICE",
    "ENVIRONMENT_MESSAGE",
    "FILE_CHOSEN_MESSAGE",
    "FILE_FALLBACK_MESSAGE",
    "FILE_MESSAGE",
    "KEYCHAIN_MESSAGE",
    "KEYCHAIN_SERVICE_ENV",
    "KeyStoreChoice",
    "KeychainKeyStore",
    "KeychainUnavailableError",
    "StoreKind",
    "file_choice",
    "is_secret_name",
    "keychain_service",
    "load_keychain_keys",
    "open_key_store",
    "select_key_store",
    "startup_key_names",
]

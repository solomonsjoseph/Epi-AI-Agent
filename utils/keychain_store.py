"""The OS keychain as the app's key store, with the protected file as the fallback.

The ``keyring`` package reaches the macOS Keychain, the Windows Credential
Locker and the Linux Secret Service. At startup ``open_key_store`` picks the
store once: the keychain when keyring resolves to an approved OS backend and a
probe item written there reads back the same, else the project .env file
(owner-only, mode 600), else, in a container or with
REPORT_AGENT_KEY_STORE=env, the environment the platform injects (read-only in
the web key screen).

Only secrets (names ending in _API_KEY, and AWS_BEARER_TOKEN_BEDROCK) go to the
keychain. Settings that are not secrets, such as the Bedrock region and the
enabled endpoint, stay in the file. A key is never kept in both places: once a
keychain write reads back the same, the file's line for that name goes; and,
when the keychain fell back to the file but an approved backend exists, a
save or removal deletes the keychain item of that name.

When that delete cannot be done, the name (never the value) is written to the
file as a tombstone in REPORT_AGENT_KEYCHAIN_TOMBSTONES. A tombstoned keychain
item is never loaded or used; the next keychain-mode startup deletes it.
Without a tombstone the keychain wins at startup; a different file value is
left untouched and logged by name only. REPORT_AGENT_KEY_STORE=file never
touches the keychain at all.

keyring has no way to list items, so the startup load asks for a fixed set of
names: the built-in providers' key names, the key names registered models
use, and the tombstoned names. No message, exception or log line built here
contains a key.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
import re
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
TOMBSTONES_ENV = "REPORT_AGENT_KEYCHAIN_TOMBSTONES"
_SERVICE_MAX_LENGTH = 128
_NAME_PATTERN = re.compile(r"[A-Z][A-Z0-9_]*")
# The item the startup probe writes, reads back and deletes.
_PROBE_NAME = "startup-check"

# The OS backends keyring ships. Anything else (a third-party package, a
# keyrings.alt file backend, the fail or null backend) is refused.
APPROVED_BACKEND_MODULES: tuple[str, ...] = (
    "keyring.backends.macOS",
    "keyring.backends.Windows",
    "keyring.backends.SecretService",
    "keyring.backends.libsecret",
    "keyring.backends.kwallet",
)

StoreKind = Literal["keychain", "file", "environment"]

# The key screen's top line: where a NEW key is saved. Each provider row says
# where its own key is, which can differ (a key saved before a keychain worked).
KEYCHAIN_MESSAGE = "New keys are saved in your computer's keychain."
FILE_FALLBACK_MESSAGE = "New keys are saved in a protected file (mode 600) because no keychain is available."
FILE_CHOSEN_MESSAGE = "New keys are saved in a protected file (mode 600), as the key store setting asks."
FILE_MESSAGE = "New keys are saved in a protected file (mode 600)."
ENVIRONMENT_MESSAGE = "Keys come from the environment this app runs in, so they are read-only here."
STALE_KEYCHAIN_NOTICE = (
    "An older copy of a key may remain in your computer's keychain. "
    "The app ignores it and uses the key saved here."
)


class KeychainUnavailableError(OSError):
    """The keychain could not be read or written. Carries no backend text."""

    def __init__(self) -> None:
        super().__init__("The keychain could not be used.")


def is_secret_name(name: str) -> bool:
    """The names whose values are secrets, so they belong in the keychain."""
    return name.endswith("_API_KEY") or name == "AWS_BEARER_TOKEN_BEDROCK"


class KeychainAccess:
    """One keyring backend and service name; every error becomes KeychainUnavailableError."""

    def __init__(self, backend: Any, service: str) -> None:
        self.backend = backend
        self.service = service

    def value(self, name: str) -> str | None:
        """The keychain's value of ``name``, normalized, or None when it holds none."""
        try:
            value = self.backend.get_password(self.service, name)
        except Exception:
            # keyring raises KeyringError subclasses and platform errors alike.
            raise KeychainUnavailableError() from None
        if value is None:
            return None
        if not isinstance(value, str):
            raise KeychainUnavailableError()
        return normalize_secret_input(value) or None

    def write(self, name: str, value: str) -> None:
        try:
            self.backend.set_password(self.service, name, value)
        except Exception:
            raise KeychainUnavailableError() from None

    def delete(self, name: str) -> None:
        """Delete ``name`` and confirm it is gone; an absent item is not an error."""
        if self.value(name) is None:
            return
        try:
            self.backend.delete_password(self.service, name)
        except Exception:
            raise KeychainUnavailableError() from None
        if self.value(name) is not None:
            raise KeychainUnavailableError()


def read_tombstones(file_store: DotenvKeyStore) -> frozenset[str]:
    """The key names whose keychain items are stale and must never be used."""
    raw = file_store.get(TOMBSTONES_ENV) or ""
    return frozenset(
        part.strip() for part in raw.split(",") if _NAME_PATTERN.fullmatch(part.strip())
    )


def write_tombstones(file_store: DotenvKeyStore, names: Iterable[str]) -> None:
    """Record ``names`` (names only, never a value) as the tombstone list."""
    wanted = sorted({name for name in names if _NAME_PATTERN.fullmatch(name)})
    if wanted:
        file_store.set({TOMBSTONES_ENV: ",".join(wanted)})
    elif file_store.get(TOMBSTONES_ENV) is not None:
        file_store.remove({TOMBSTONES_ENV})


def _update_tombstones(file_store: DotenvKeyStore, add: Collection[str], clear: Collection[str]) -> None:
    current = read_tombstones(file_store)
    updated = (current | set(add)) - set(clear)
    if updated != current:
        write_tombstones(file_store, updated)


class FileKeyStore(DotenvKeyStore):
    """The protected file, which also forgets any keychain copy of a key it saves or removes.

    ``keychain`` is the approved backend found at startup even though it did
    not pass the probe, or None when there is none (and always None with
    REPORT_AGENT_KEY_STORE=file, which never touches the keychain). With no
    keychain nothing is deleted or tombstoned: there is no keychain copy this
    app could reach. A keychain item that cannot be confirmed gone is
    tombstoned.
    """

    def __init__(self, project_root: str | Path, *, keychain: KeychainAccess | None) -> None:
        super().__init__(project_root)
        self._keychain = keychain

    def set(self, values: Mapping[str, str]) -> None:
        super().set(values)
        self._forget_keychain_copies(values)

    def remove(self, names: Collection[str]) -> None:
        super().remove(names)
        self._forget_keychain_copies(names)

    def _forget_keychain_copies(self, names: Iterable[str]) -> None:
        stale: set[str] = set()
        gone: set[str] = set()
        if self._keychain is None:
            return
        for name in names:
            if not is_secret_name(name):
                continue
            try:
                self._keychain.delete(name)
            except KeychainUnavailableError:
                stale.add(name)
            else:
                gone.add(name)
        if stale:
            _LOGGER.warning("A keychain copy of a key could not be removed; it is marked as not to be used.")
        _update_tombstones(self, stale, gone)

    def keychain_copies_may_remain(self) -> bool:
        return bool(read_tombstones(self))


class KeychainKeyStore(KeyStore):
    """Secrets in the OS keychain; settings, and older file copies of keys, in the file.

    ``get`` of a secret prefers the keychain and falls back to the file, where
    an older version of this app saved keys; both are this app's own, so both
    count as "app store". A tombstoned keychain item is never used. ``set``
    writes the keychain, reads every value back, and only then drops the
    file's lines for those names; if any step fails, the keychain items are
    put back as they were and the error goes on.
    """

    def __init__(self, backend: Any, *, service: str, file_store: DotenvKeyStore) -> None:
        self._keychain = KeychainAccess(backend, service)
        self._file = file_store

    # --- keychain access --------------------------------------------------------

    def keychain_value(self, name: str) -> str | None:
        """The keychain value in use for ``name``: None when absent or tombstoned."""
        if name in read_tombstones(self._file):
            return None
        return self._keychain.value(name)

    def _restore(self, previous: Mapping[str, str | None]) -> None:
        """Put keychain items back as they were; a failure here is logged, never raised."""
        for name, value in previous.items():
            try:
                if value is None:
                    self._keychain.delete(name)
                else:
                    self._keychain.write(name, value)
            except KeychainUnavailableError:
                _LOGGER.warning("Restoring a keychain item after a failed change failed")

    def _write_verified(self, values: Mapping[str, str]) -> dict[str, str | None]:
        """Write every value, then read each back; on any failure restore and raise.

        Returns the values the keychain held before, for a later rollback.
        """
        previous = {name: self._keychain.value(name) for name in values}
        try:
            for name, value in values.items():
                self._keychain.write(name, value)
            for name, value in values.items():
                if self._keychain.value(name) != value:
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
                # whatever its value (an older key is a stale secret). The
                # keychain item is current again, so its tombstone goes too.
                self._file.remove(set(keys))
                _update_tombstones(self._file, (), keys)
        except (OSError, ValueError):
            self._restore(previous)
            raise

    def remove(self, names: Collection[str]) -> None:
        """Delete the keychain items, then the file lines.

        A keychain item that cannot be deleted is tombstoned before the file
        line goes, so it is never used again and the key screen says a copy
        may remain; the removal itself succeeds. If the tombstone or the file
        cannot be written, the error goes on and the key is still in use, as
        the caller's message says.
        """
        secret_names = [name for name in names if is_secret_name(name)]
        undeleted: list[str] = []
        for name in secret_names:
            try:
                self._keychain.delete(name)
            except KeychainUnavailableError:
                undeleted.append(name)
        if undeleted:
            _LOGGER.warning("A keychain copy of a key could not be removed; it is marked as not to be used.")
            _update_tombstones(self._file, undeleted, ())
        self._file.remove(set(names))
        try:
            _update_tombstones(self._file, (), [name for name in secret_names if name not in undeleted])
        except (OSError, ValueError) as error:
            # The key is gone from both places; a leftover tombstone names an
            # absent item and is cleared at the next keychain start.
            _LOGGER.warning("Clearing a keychain tombstone failed (%s)", type(error).__name__)

    def stored_in(self, environ: Mapping[str, str], names: Sequence[str]) -> StoreLocation | None:
        if self.source(environ, names) != "app store":
            return None
        try:
            return "file" if self.file_held_names(environ, names) else "keychain"
        except (OSError, ValueError):
            return None

    def keychain_copies_may_remain(self) -> bool:
        return bool(read_tombstones(self._file))

    # --- startup ------------------------------------------------------------------

    def load_into(
        self,
        environ: MutableMapping[str, str],
        names: Iterable[str],
        protected: Collection[str],
    ) -> None:
        """Load keychain keys into ``environ``.

        A tombstoned item (one a file-mode save or a removal could not delete)
        is deleted and never loaded, so the file value saved after it stays in
        use. Otherwise the keychain wins: a file value equal to it is a
        leftover duplicate and its line goes; a different file value is left
        untouched and logged by name only.
        """
        tombstones = read_tombstones(self._file)
        stale: set[str] = set()
        gone: set[str] = set()
        duplicates: set[str] = set()
        for name in dict.fromkeys([*names, *sorted(tombstones)]):
            if name in protected or not is_secret_name(name):
                continue
            try:
                in_keychain = self._keychain.value(name)
                if in_keychain is None:
                    gone.add(name)
                    continue
                in_file = self._file.get(name)
                if name in tombstones:
                    try:
                        self._keychain.delete(name)
                    except KeychainUnavailableError:
                        stale.add(name)
                    else:
                        gone.add(name)
                    continue
            except KeychainUnavailableError:
                _LOGGER.warning("Reading a key from the keychain failed at startup")
                continue
            environ[name] = in_keychain
            if in_file == in_keychain:
                duplicates.add(name)
            elif in_file is not None:
                _LOGGER.warning(
                    "The protected file holds a different %s than the keychain; the keychain copy is used.",
                    name,
                )
        try:
            if duplicates:
                self._file.remove(duplicates)
            _update_tombstones(self._file, stale, gone)
        except (OSError, ValueError) as error:
            _LOGGER.warning("Tidying the protected file at startup failed (%s)", type(error).__name__)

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
            _update_tombstones(self._file, (), values)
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


def _is_approved(backend: Any, approved: Collection[str]) -> bool:
    module = type(backend).__module__
    return any(module == prefix or module.startswith(prefix + ".") for prefix in approved)


def approved_backend(backend: Any, approved: Collection[str] = APPROVED_BACKEND_MODULES) -> Any | None:
    """The approved OS backend to use directly, or None.

    A keyring chain is unwrapped: its first approved member is used on its own,
    so an unapproved member never sees a key.
    """
    from keyring.backends import chainer

    if isinstance(backend, chainer.ChainerBackend):
        return next((member for member in chainer.ChainerBackend.backends if _is_approved(member, approved)), None)
    return backend if _is_approved(backend, approved) else None


def _resolve_backend(backend: Any, approved: Collection[str]) -> Any | None:
    """keyring's own backend (or ``backend``), vetted against ``approved``."""
    try:
        if backend is None:
            import keyring

            backend = keyring.get_keyring()
        return approved_backend(backend, approved)
    except Exception as error:
        # ImportError when keyring is not installed; anything else is a broken
        # keyring configuration. Either way the file still works.
        _LOGGER.warning("No keychain: keyring could not start (%s)", type(error).__name__)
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
    approved: Collection[str] = APPROVED_BACKEND_MODULES,
) -> KeyStoreChoice:
    """Pick the store once at startup; ``backend`` replaces keyring's own in tests.

    Raises ValueError for an unknown REPORT_AGENT_KEY_STORE or keychain
    service setting.
    """
    mode = key_store_mode(environ)
    if mode == "env":
        return KeyStoreChoice(store=DotenvKeyStore(project_root), kind="environment", message=ENVIRONMENT_MESSAGE)
    if mode == "file":
        # The user chose the file: keyring is not even imported.
        return KeyStoreChoice(
            store=FileKeyStore(project_root, keychain=None), kind="file", message=FILE_CHOSEN_MESSAGE,
        )
    service = keychain_service(environ)
    member = _resolve_backend(backend, approved)
    keychain = KeychainAccess(member, service) if member is not None else None
    if member is None:
        _LOGGER.warning("No keychain: no approved keyring backend; keys are saved in the protected file.")
    elif not _probe(member, service):
        _LOGGER.warning("No keychain: a test item did not read back; keys are saved in the protected file.")
    else:
        store = KeychainKeyStore(member, service=service, file_store=DotenvKeyStore(project_root))
        return KeyStoreChoice(store=store, kind="keychain", message=KEYCHAIN_MESSAGE)
    return KeyStoreChoice(
        store=FileKeyStore(project_root, keychain=keychain), kind="file", message=FILE_FALLBACK_MESSAGE,
    )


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

    A name in ``protected`` (set by the shell) is never overwritten. Otherwise
    a keychain key wins over a config/app.env value; see
    KeychainKeyStore.load_into for tombstones and differing file values.
    """
    store = choice.store
    if isinstance(store, KeychainKeyStore):
        store.load_into(environ, startup_key_names(environ), protected)


def open_key_store(
    project_root: str | Path,
    environ: MutableMapping[str, str],
    protected: Collection[str],
    *,
    backend: Any = None,
    approved: Collection[str] = APPROVED_BACKEND_MODULES,
) -> KeyStoreChoice:
    """Pick the store and load the keychain's keys: the one startup call."""
    choice = select_key_store(project_root, environ, backend=backend, approved=approved)
    load_keychain_keys(choice, environ, protected)
    return choice


__all__ = [
    "APPROVED_BACKEND_MODULES",
    "DEFAULT_KEYCHAIN_SERVICE",
    "ENVIRONMENT_MESSAGE",
    "FILE_CHOSEN_MESSAGE",
    "FILE_FALLBACK_MESSAGE",
    "FILE_MESSAGE",
    "FileKeyStore",
    "KEYCHAIN_MESSAGE",
    "KEYCHAIN_SERVICE_ENV",
    "KeyStoreChoice",
    "KeychainAccess",
    "KeychainKeyStore",
    "KeychainUnavailableError",
    "STALE_KEYCHAIN_NOTICE",
    "StoreKind",
    "TOMBSTONES_ENV",
    "approved_backend",
    "file_choice",
    "is_secret_name",
    "keychain_service",
    "load_keychain_keys",
    "open_key_store",
    "read_tombstones",
    "select_key_store",
    "startup_key_names",
    "write_tombstones",
]

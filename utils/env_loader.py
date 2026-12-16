from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import tempfile

from dotenv import dotenv_values
from dotenv.parser import parse_stream


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def app_env_path_for_project(project_root: str | Path = PROJECT_ROOT) -> Path:
    return Path(project_root) / "config" / "app.env"


def local_env_path_for_project(project_root: str | Path = PROJECT_ROOT) -> Path:
    return Path(project_root) / ".env"


def _load_env_file(path: Path, *, protected_keys: set[str]) -> None:
    if not path.exists():
        return
    for key, value in dotenv_values(path).items():
        if value is None or key in protected_keys:
            continue
        os.environ[key] = value


def load_app_environment(
    project_root: str | Path = PROJECT_ROOT,
    *,
    local_api_keys_only: bool = False,
) -> frozenset[str]:
    """Load shared defaults and the project's local environment file.

    When ``local_api_keys_only`` is enabled, inherited ``*_API_KEY`` values
    are discarded before loading the project files. This lets a local run use
    only credentials explicitly present in the app's own key store.

    Returns the names the shell set (after that discard): nothing loaded
    later, such as a key from the keychain, may overwrite them.
    """
    if local_api_keys_only:
        for key in tuple(os.environ):
            if key.endswith("_API_KEY"):
                os.environ.pop(key, None)

    protected_keys = set(os.environ)
    root = Path(project_root)
    app_path = app_env_path_for_project(root)
    _load_env_file(app_path, protected_keys=protected_keys)
    _load_env_file(local_env_path_for_project(root), protected_keys=protected_keys)
    return frozenset(protected_keys)


def persist_local_env_values(
    project_root: str | Path,
    values: dict[str, str],
) -> None:
    """Set ``values`` in the project-local .env, replacing every old assignment.

    python-dotenv's own parser finds each assignment the loader reads (plain,
    ``export KEY=``, spaced, quoted key). The first one of a key becomes the
    new line in place; later ones are dropped, so no old value (an old key)
    is left in the file.
    """
    path = local_env_path_for_project(project_root)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    replacements = {key: str(value) for key, value in values.items()}
    parts: list[str] = []
    seen: set[str] = set()
    for binding in parse_stream(io.StringIO(existing)):
        original = binding.original.string
        if binding.key is None or binding.key not in replacements:
            parts.append(original)
            continue
        if binding.key not in seen:
            # Keep the blank lines the parser attached before the assignment.
            leading = original[: len(original) - len(original.lstrip())]
            parts.append(leading[: leading.rfind("\n") + 1])
            parts.append(f"{binding.key}={replacements[binding.key]}\n")
            seen.add(binding.key)
    content = "".join(parts).rstrip()
    added = "".join(
        f"{key}={value}\n"
        for key, value in replacements.items()
        if key not in seen
    )
    _replace_private_file(path, (f"{content}\n" if content else "") + added)


def _replace_private_file(path: Path, content: str) -> None:
    """Atomically replace ``path`` with an owner-only file holding ``content``.

    The content can hold a key, so a failed write or replace deletes the
    temporary file before the error goes on; cleanup never hides that error.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
        temporary_path.chmod(0o600)
        temporary_path.replace(path)
    except BaseException:
        if temporary_path is not None:
            with contextlib.suppress(OSError):
                temporary_path.unlink(missing_ok=True)
        raise


def _without_assignments(text: str, keys: set[str]) -> tuple[str, bool]:
    """``text`` minus every assignment to ``keys``, and whether it had any.

    Uses python-dotenv's own parser, so every form the loader reads is found:
    ``export KEY=``, spaces around ``=``, a quoted key, a multi-line value.
    """
    kept: list[str] = []
    dropped = False
    for binding in parse_stream(io.StringIO(text)):
        if binding.key is not None and binding.key in keys:
            dropped = True
        else:
            kept.append(binding.original.string)
    content = "".join(kept).rstrip()
    return (f"{content}\n" if content else ""), dropped


def _remove_assignments(path: Path, keys: set[str], *, rewrite_unchanged: bool) -> None:
    if not path.exists():
        return
    remaining, dropped = _without_assignments(path.read_text(encoding="utf-8"), keys)
    if dropped or rewrite_unchanged:
        _replace_private_file(path, remaining)


def remove_local_env_values(
    project_root: str | Path,
    keys: set[str],
) -> None:
    """Atomically remove selected assignments from the project-local .env.

    The file is always rewritten owner-only, even when none of the keys is in it.
    """
    _remove_assignments(local_env_path_for_project(project_root), keys, rewrite_unchanged=True)


def remove_saved_env_values(
    project_root: str | Path,
    keys: set[str],
) -> None:
    """Remove ``keys`` from the project .env, and this app's copies in config/app.env.

    The project .env always loses every assignment to ``keys``. The shared
    config/app.env is not this app's file: it loses an assignment only where
    its value equals the .env value being removed (a copy this app made), so
    a different value someone set there stays. The .env goes first: if its
    rewrite fails, config/app.env is left exactly as it was.
    """
    local_path = local_env_path_for_project(project_root)
    app_path = app_env_path_for_project(project_root)
    local_values = dotenv_values(local_path) if local_path.exists() else {}
    app_values = dotenv_values(app_path) if app_path.exists() else {}
    our_copies = {
        key
        for key in keys
        if app_values.get(key) is not None and app_values.get(key) == local_values.get(key)
    }
    remove_local_env_values(project_root, keys)
    if our_copies:
        _remove_assignments(app_path, our_copies, rewrite_unchanged=False)

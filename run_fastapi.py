from __future__ import annotations

import argparse
import getpass
import ipaddress
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import TextIO

from api.deployment import (
    native_checkpoint_db_path,
    native_runtime_root,
    native_static_dir,
    native_study_root,
)
from utils.env_loader import (
    load_app_environment,
    persist_local_env_values,
    remove_local_env_values,
)
from utils.model_availability import (
    ModelAvailability,
    ProviderEndpoint,
    build_model_availability,
    configured_provider_endpoints,
    model_availability_from_configured_credentials,
    profile_endpoint,
    registered_model_profiles,
    setup_required_availability,
)
from utils.model_runtime_profiles import (
    ModelRuntimeProfile,
    OPENROUTER_BASE_URL,
    PROVIDER_API_KEY_ENVS,
    PROVIDER_OPENAI_COMPATIBLE,
    PROVIDER_OPENROUTER,
    enabled_custom_endpoint_ids,
    load_custom_endpoint_entries,
)
from utils.keychain_store import open_key_store
from utils.provider_setup import (
    COMPATIBLE_ENDPOINTS_HINT,
    KEY_STORE_MODE_ENV,
    DotenvKeyStore,
    KeyStore,
    OPENROUTER_MODELS_HINT,
    ProviderSetupError,
    compatible_endpoint_options,
    discover_compatible_endpoint_profiles,
    enable_compatible_endpoint,
    keys_from_environment,
    normalize_secret_input,
    remove_bedrock,
    remove_provider_key,
    verify_and_save_bedrock,
    verify_and_save_provider_key,
    web_setup_available,
)
from utils.provider_startup import (
    ProviderCredentialError,
    discover_openai_compatible_models,
    verify_provider_credential,
)


PROJECT_ROOT = Path(__file__).resolve().parent

_DEPRECATED_LOCAL_ENV_KEYS = {
    "REPORT_AGENT_MODEL",
    "REPORT_AGENT_ALLOWED_MODELS",
    "OPENAI_MODEL",
    "REPORT_AGENT_TITLE_MODEL",
    "REPORT_AGENT_CHECKPOINT_DB_PATH",
}
GUARDED_PYTHON_ACK_ENV = "REPORT_AGENT_GUARDED_PYTHON_ACKNOWLEDGED"
_GUARDED_PYTHON_WARNING = (
    "Generated Python runs with your local user-account permissions. "
    "Epi-AI-Agent applies policy checks and resource limits, but this is "
    "not an operating-system sandbox."
)


class StartupConfigurationError(RuntimeError):
    """A startup problem the participant can correct without a traceback."""


_KEYS_FROM_ENVIRONMENT_MESSAGE = (
    f"{KEY_STORE_MODE_ENV}=env: keys come from the environment, so this app does not "
    "save them. Set OPENAI_API_KEY, ANTHROPIC_API_KEY, OPENROUTER_API_KEY, or "
    "BEDROCK_API_KEY and BEDROCK_REGION in the environment, then restart."
)


def _keys_only_from_environment(environ: Mapping[str, str]) -> bool:
    """REPORT_AGENT_KEY_STORE=env: the terminal menu never saves a key.

    A container without the setting keeps its terminal menu, as before.
    """
    return str(environ.get(KEY_STORE_MODE_ENV, "") or "").strip().lower() == "env"


def ensure_guarded_python_acknowledgement(
    *,
    project_root: str | Path = PROJECT_ROOT,
    environ: MutableMapping[str, str] = os.environ,
    input_fn: Callable[[str], str] = input,
    persist_fn: Callable[
        [str | Path, dict[str, str]],
        None,
    ] = persist_local_env_values,
    interactive: bool | None = None,
) -> None:
    if environ.get(GUARDED_PYTHON_ACK_ENV, "").strip() == "1":
        return

    is_interactive = sys.stdin.isatty() if interactive is None else interactive
    error_message = (
        f"{_GUARDED_PYTHON_WARNING} Set {GUARDED_PYTHON_ACK_ENV}=1 "
        "after reviewing this warning."
    )
    if not is_interactive:
        raise StartupConfigurationError(error_message)
    try:
        answer = input_fn(
            f"{_GUARDED_PYTHON_WARNING}\nContinue? [y/N]: "
        ).strip().casefold()
    except (EOFError, KeyboardInterrupt) as error:
        raise StartupConfigurationError(error_message) from error
    if answer not in {"y", "yes"}:
        raise StartupConfigurationError(error_message)

    environ[GUARDED_PYTHON_ACK_ENV] = "1"
    persist_fn(project_root, {GUARDED_PYTHON_ACK_ENV: "1"})


SETUP_LOGGER_NAME = "utils.provider_setup"


def show_provider_setup_log_lines(stream: TextIO | None = None) -> None:
    """Print the key change lines (provider and action, never the key) at INFO.

    The app has no logging configuration, so without this the INFO lines of
    utils.provider_setup are dropped. Nothing happens if that logger already
    has a handler, so a later logging setup is never doubled.
    """
    logger = logging.getLogger(SETUP_LOGGER_NAME)
    if logger.handlers:
        return
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def load_startup_environment(
    *,
    project_root: str | Path = PROJECT_ROOT,
    environ: Mapping[str, str] = os.environ,
) -> frozenset[str]:
    """Load config/app.env and .env; return the names the shell set.

    Natively, inherited *_API_KEY values are dropped so only the app's own
    key store supplies keys. In a container or with REPORT_AGENT_KEY_STORE=env
    the platform injects the keys, so they are kept.
    """
    return load_app_environment(
        project_root,
        local_api_keys_only=not keys_from_environment(environ),
    )


def _provider_label(provider: str) -> str:
    return {
        "openai": "OpenAI",
        "anthropic": "Anthropic",
        "bedrock": "Amazon Bedrock",
        PROVIDER_OPENAI_COMPATIBLE: "Compatible endpoint",
        PROVIDER_OPENROUTER: "OpenRouter",
    }.get(provider, provider)


def _builtin_endpoint(provider: str) -> ProviderEndpoint:
    return ProviderEndpoint(
        provider=provider,
        api_key_env=PROVIDER_API_KEY_ENVS[provider],
        # OpenRouter is keyed per endpoint, so this must match the base_url
        # carried by its registered profiles.
        base_url=(
            OPENROUTER_BASE_URL if provider == PROVIDER_OPENROUTER else None
        ),
    )


def _verify_endpoint(
    endpoint: ProviderEndpoint,
    key: str,
    verifier: Callable[..., None],
) -> None:
    verifier(endpoint.provider, key, base_url=endpoint.base_url)


def _prompt_verified_builtin_key(
    endpoint: ProviderEndpoint,
    *,
    store: KeyStore,
    environ: MutableMapping[str, str],
    getpass_fn: Callable[[str], str],
    verifier: Callable[..., None],
    output_fn: Callable[[str], None],
) -> bool:
    label = _provider_label(endpoint.provider)
    while True:
        try:
            candidate = normalize_secret_input(
                getpass_fn(
                    f"Paste your {label} API key and press Enter to validate\n"
                    "(empty + Enter returns to provider setup): "
                )
            )
        except (EOFError, KeyboardInterrupt) as error:
            raise StartupConfigurationError(
                f"{label} API key setup was cancelled."
            ) from error
        if not candidate:
            return False
        try:
            verify_and_save_provider_key(
                endpoint.provider,
                candidate,
                store=store,
                environ=environ,
                verifier=verifier,
                base_url=endpoint.base_url,
                api_key_env=endpoint.api_key_env,
            )
        except ProviderSetupError as error:
            output_fn(f"{label} API key validation failed: {error}")
            continue
        output_fn(f"{label} API key verified and saved.")
        return True


def _configure_provider_menu(
    *,
    store: KeyStore,
    environ: MutableMapping[str, str],
    input_fn: Callable[[str], str],
    getpass_fn: Callable[[str], str],
    verifier: Callable[..., None],
    output_fn: Callable[[str], None],
    force: bool,
    bedrock_discoverer: Callable[..., Mapping[str, ModelRuntimeProfile]] | None = None,
) -> bool:
    """Run the terminal provider menu; return True to finish setup in the browser."""
    offer_web_setup = not force and web_setup_available(environ)
    while True:
        profiles = registered_model_profiles(environ)
        has_openrouter = any(
            profile.provider == PROVIDER_OPENROUTER
            for profile in profiles.values()
        )
        if force:
            prompt = (
                "Configure AI providers. Existing providers are retained.\n\n"
                "1. Configure or replace OpenAI (preferred)\n"
                "2. Configure or replace Anthropic\n"
                "3. Configure or replace OpenRouter\n"
                "4. Connect to a compatible endpoint (beta)\n"
                "5. Remove OpenAI\n"
                "6. Remove Anthropic\n"
                "7. Remove OpenRouter\n"
                "8. Keep current providers\n"
                "9. Configure or replace Amazon Bedrock\n"
                "10. Remove Amazon Bedrock\n"
                "Selection [8]: "
            )
            default = "8"
        else:
            prompt = (
                "No AI provider is configured.\n\n"
                "1. Configure OpenAI (preferred)\n"
                "2. Configure Anthropic\n"
                "3. Configure OpenRouter\n"
                "4. Connect to a compatible endpoint (beta)\n"
                "9. Configure Amazon Bedrock\n"
                + (
                    "11. Paste an Amazon Bedrock key in the web browser instead "
                    "(use this for keys of 1024 characters or more)\n"
                    if offer_web_setup
                    else ""
                )
                + "Selection: "
            )
            default = ""
        try:
            selection = input_fn(prompt).strip() or default
        except (EOFError, KeyboardInterrupt) as error:
            raise StartupConfigurationError(
                "AI provider setup was cancelled."
            ) from error

        if offer_web_setup and selection == "11":
            output_fn("Starting without a provider. Open the web page to paste your Amazon Bedrock key.")
            return True
        if selection == "9":
            try:
                candidate = normalize_secret_input(getpass_fn("Paste your Amazon Bedrock API key (empty returns): "))
                if not candidate:
                    continue
                default_region = str(environ.get("BEDROCK_REGION") or environ.get("AWS_REGION") or environ.get("AWS_DEFAULT_REGION") or "us-east-1")
                region = input_fn(f"Amazon Bedrock region [{default_region}]: ").strip() or default_region
                verify_and_save_bedrock(
                    candidate,
                    region,
                    store=store,
                    environ=environ,
                    discoverer=bedrock_discoverer,
                )
            except ProviderSetupError as error:
                output_fn(f"Amazon Bedrock setup failed: {error}")
                continue
            except (EOFError, KeyboardInterrupt) as error:
                raise StartupConfigurationError("Amazon Bedrock setup was cancelled.") from error
            output_fn("Amazon Bedrock key and region verified and saved. Model invocation access is checked when used.")
            return False
        if force and selection == "10":
            try:
                remove_bedrock(store=store, environ=environ)
            except ProviderSetupError as error:
                output_fn(f"Amazon Bedrock removal failed: {error}")
                continue
            return False

        providers = {
            "1": ("openai",),
            "2": ("anthropic",),
            "3": (PROVIDER_OPENROUTER,),
        }.get(selection)
        if providers is not None:
            configured_any = False
            for provider in providers:
                configured_any = (
                    _prompt_verified_builtin_key(
                        _builtin_endpoint(provider),
                        store=store,
                        environ=environ,
                        getpass_fn=getpass_fn,
                        verifier=verifier,
                        output_fn=output_fn,
                    )
                    or configured_any
                )
            if configured_any:
                if PROVIDER_OPENROUTER in providers and not has_openrouter:
                    output_fn(OPENROUTER_MODELS_HINT)
                return False
            continue
        if selection == "4":
            try:
                custom_options = compatible_endpoint_options(environ)
            except ProviderSetupError as error:
                output_fn(f"Compatible endpoint setup failed: {error}")
                continue
            if custom_options:
                endpoint_ids = tuple(custom_options)
                selected_endpoint = endpoint_ids[0]
                if len(endpoint_ids) > 1:
                    listing = "\n".join(
                        f"{index}. {custom_options[endpoint_id]} ({endpoint_id})"
                        for index, endpoint_id in enumerate(endpoint_ids, start=1)
                    )
                    try:
                        endpoint_choice = (
                            input_fn(
                                "Choose the compatible endpoint:\n"
                                f"{listing}\nSelection [1]: "
                            ).strip()
                            or "1"
                        )
                        selected_index = int(endpoint_choice)
                        if not 1 <= selected_index <= len(endpoint_ids):
                            raise ValueError
                        selected_endpoint = endpoint_ids[selected_index - 1]
                    except (IndexError, ValueError):
                        output_fn("Select one of the listed compatible endpoints.")
                        continue
                    except (EOFError, KeyboardInterrupt) as error:
                        raise StartupConfigurationError(
                            "Compatible endpoint setup was cancelled."
                        ) from error
                try:
                    enable_compatible_endpoint(
                        selected_endpoint,
                        store=store,
                        environ=environ,
                    )
                except ProviderSetupError as error:
                    output_fn(f"Compatible endpoint setup failed: {error}")
                    continue
                return False
            output_fn(COMPATIBLE_ENDPOINTS_HINT)
            continue
        if force and selection in {"5", "6", "7"}:
            provider = {"5": "openai", "6": "anthropic", "7": PROVIDER_OPENROUTER}[selection]
            try:
                remove_provider_key(
                    provider,
                    store=store,
                    environ=environ,
                )
            except ProviderSetupError as error:
                output_fn(f"{_provider_label(provider)} removal failed: {error}")
                continue
            return False
        if force and selection == "8":
            return False
        output_fn("Select one of the listed provider options.")


def configure_and_verify_providers(
    *,
    project_root: str | Path = PROJECT_ROOT,
    environ: MutableMapping[str, str] = os.environ,
    input_fn: Callable[[str], str] = input,
    getpass_fn: Callable[[str], str] = getpass.getpass,
    output_fn: Callable[[str], None] = print,
    verifier: Callable[..., None] = verify_provider_credential,
    discoverer: Callable[..., Sequence[object]] = discover_openai_compatible_models,
    persist: Callable[[str | Path, dict[str, str]], None] = persist_local_env_values,
    force: bool = False,
    bedrock_discoverer: Callable[..., Mapping[str, ModelRuntimeProfile]] | None = None,
    store: KeyStore | None = None,
) -> ModelAvailability:
    """Configure providers, verify each one, and return usable model IDs.

    Outside a container, returns a setup-required catalog (no usable model)
    instead of failing when the user chose web setup or a saved Bedrock key
    no longer verifies, so the browser key screen can fix it.

    ``store`` is the key store picked at startup (the web key screen uses the
    same one); without it, the project .env written through ``persist``.
    """
    # Provider keys and the endpoint choice are read and written only here.
    if store is None:
        store = DotenvKeyStore(project_root, persist=persist)
    remove_local_env_values(project_root, _DEPRECATED_LOCAL_ENV_KEYS)
    for key in _DEPRECATED_LOCAL_ENV_KEYS - {"REPORT_AGENT_CHECKPOINT_DB_PATH"}:
        environ.pop(key, None)

    has_builtin = any(
        normalize_secret_input(environ.get(key, ""))
        for key in PROVIDER_API_KEY_ENVS.values()
    )
    from utils.bedrock import bedrock_configured, discover_bedrock_profiles
    has_builtin = has_builtin or bedrock_configured(environ)
    has_selected_custom = bool(enabled_custom_endpoint_ids(environ))
    chose_web_setup = False
    bedrock_failed = False
    read_only = _keys_only_from_environment(environ)
    if (force or not (has_builtin or has_selected_custom)) and read_only:
        raise StartupConfigurationError(_KEYS_FROM_ENVIRONMENT_MESSAGE)
    if force or not (has_builtin or has_selected_custom):
        chose_web_setup = _configure_provider_menu(
            store=store,
            environ=environ,
            input_fn=input_fn,
            getpass_fn=getpass_fn,
            verifier=verifier,
            output_fn=output_fn,
            force=force,
            bedrock_discoverer=bedrock_discoverer,
        )

    verified: set[ProviderEndpoint] = set()
    profiles = registered_model_profiles(environ)
    discovered_profiles = {}
    if bedrock_configured(environ):
        try:
            bedrock_profiles = (bedrock_discoverer or discover_bedrock_profiles)(environ)
        except (ProviderCredentialError, ValueError) as error:
            bedrock_failed = True
            output_fn(f"Amazon Bedrock discovery failed: {error}")
        else:
            discovered_profiles.update(bedrock_profiles)
            verified.update(profile_endpoint(p) for p in bedrock_profiles.values())
            output_fn(f"Amazon Bedrock verified: {len(bedrock_profiles)} supported model choices discovered. Invocation access is checked when used.")
    discovery_endpoints = load_custom_endpoint_entries(environ=environ)
    for endpoint_id in enabled_custom_endpoint_ids(environ):
        entry = discovery_endpoints.get(endpoint_id)
        if entry is None:
            continue
        key = normalize_secret_input(
            environ.get(entry.api_key_env, "") if entry.api_key_env else ""
        )
        if entry.api_key_env and not key:
            output_fn(
                f"Warning: {entry.api_key_env} is required by compatible "
                f"endpoint {entry.base_url}; its models are unavailable."
            )
            continue
        try:
            endpoint_profiles = discover_compatible_endpoint_profiles(
                entry, environ, discoverer
            )
        except (ProviderCredentialError, ValueError) as error:
            output_fn(
                f"Compatible endpoint discovery failed for "
                f"{entry.base_url}: {error}"
            )
            continue
        duplicate_ids = sorted(
            set(endpoint_profiles) & (set(profiles) | set(discovered_profiles))
        )
        if duplicate_ids:
            raise StartupConfigurationError(
                "Discovered custom model id duplicates an existing model: "
                + ", ".join(duplicate_ids)
            )
        discovered_profiles.update(endpoint_profiles)
        verified.add(
            ProviderEndpoint(
                provider=PROVIDER_OPENAI_COMPATIBLE,
                api_key_env=entry.api_key_env,
                base_url=entry.base_url,
            )
        )
        output_fn(
            f"Compatible endpoint verified: {len(endpoint_profiles)} "
            f"model(s) discovered."
        )
    for endpoint in configured_provider_endpoints(environ):
        if endpoint in verified:
            continue
        key = normalize_secret_input(
            environ.get(endpoint.api_key_env, "") if endpoint.api_key_env else ""
        )
        endpoint_profiles = [
            profile
            for profile in profiles.values()
            if profile_endpoint(profile) == endpoint
        ]
        key_required = any(profile.api_key_required for profile in endpoint_profiles)
        if endpoint.api_key_env and key_required and not key:
            output_fn(
                f"Warning: {endpoint.api_key_env} is required by endpoint "
                f"{endpoint.base_url}; its models are unavailable."
            )
            continue
        try:
            _verify_endpoint(endpoint, key, verifier)
        except ProviderCredentialError as error:
            label = _provider_label(endpoint.provider)
            output_fn(f"{label} validation failed: {error}")
            if endpoint.provider == PROVIDER_OPENAI_COMPATIBLE:
                continue
            if read_only:
                output_fn(_KEYS_FROM_ENVIRONMENT_MESSAGE)
                continue
            if _prompt_verified_builtin_key(
                endpoint,
                store=store,
                environ=environ,
                getpass_fn=getpass_fn,
                verifier=verifier,
                output_fn=output_fn,
            ):
                verified.add(endpoint)
        else:
            if endpoint.api_key_env:
                environ[endpoint.api_key_env] = key
            verified.add(endpoint)
            output_fn(f"{_provider_label(endpoint.provider)} verified.")

    if (
        not verified
        and (chose_web_setup or bedrock_failed)
        and web_setup_available(environ)
    ):
        if bedrock_failed:
            output_fn(
                "Starting without a verified provider. Open the web page to "
                "replace the Amazon Bedrock key."
            )
        return setup_required_availability(environ)
    try:
        return build_model_availability(
            environ,
            verified,
            discovered_profiles,
        )
    except ValueError as error:
        raise StartupConfigurationError(str(error)) from error


def deployment_host(
    value: str,
    environ: Mapping[str, str] = os.environ,
) -> str:
    host = value.strip()
    if (
        host == "0.0.0.0"
        and environ.get("REPORT_AGENT_CONTAINER", "").strip() == "1"
    ):
        return host
    if host.casefold() == "localhost":
        return host
    try:
        address = ipaddress.ip_address(host)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "--host must be localhost or a loopback IP address"
        ) from error
    if not address.is_loopback:
        raise argparse.ArgumentTypeError(
            "--host must be localhost or a loopback IP address"
        )
    return host


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start the Epidemiology Research Agent demo."
    )
    parser.add_argument("--host", type=deployment_host, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--reconfigure",
        action="store_true",
        help="Re-open the model provider selection even if one is saved.",
    )
    return parser.parse_args(argv)


def choose_native_directory() -> Path | None:
    if sys.platform != "darwin":
        return None
    result = subprocess.run(
        ["osascript", "-e", 'POSIX path of (choose folder with prompt "Choose RePORT Agent data folder")'],
        check=False,
        capture_output=True,
        text=True,
    )
    selected = result.stdout.strip()
    return Path(selected) if result.returncode == 0 and selected else None


def _require_writable_directory(path: Path, *, create: bool) -> Path:
    resolved = path.expanduser().resolve()
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    if not resolved.is_dir():
        raise StartupConfigurationError(f"Data folder is not a directory: {resolved}")
    try:
        with tempfile.NamedTemporaryFile(dir=resolved, delete=True):
            pass
    except OSError as exc:
        raise StartupConfigurationError(
            f"Data folder is not writable: {resolved}"
        ) from exc
    return resolved


def configure_native_runtime(
    *,
    project_root: str | Path = PROJECT_ROOT,
    environ: MutableMapping[str, str] = os.environ,
    input_fn: Callable[[str], str] = input,
    choose_directory: Callable[[], Path | None] = choose_native_directory,
    persist: bool = True,
) -> Path:
    configured = environ.get("REPORT_AGENT_RUNTIME_ROOT", "").strip()
    if configured:
        return _require_writable_directory(Path(configured), create=False)
    root = Path(project_root).resolve()
    default = root / "runtime"
    selected_option = input_fn(
        f"Choose RePORT Agent data folder:\n1. {default} (default)\n2. Choose another folder\nSelection [1]: "
    ).strip()
    target = default
    if selected_option == "2":
        target = choose_directory()
        if target is None:
            entered = input_fn("Enter an absolute data folder path: ").strip()
            if not entered:
                raise StartupConfigurationError("A data folder is required to start RePORT Agent.")
            target = Path(entered)
        if not target.exists():
            answer = input_fn(f"Create data folder {target}? [y/N]: ").strip().lower()
            if answer not in {"y", "yes"}:
                raise StartupConfigurationError(f"Data folder was not created: {target}")
    elif selected_option not in {"", "1"}:
        raise StartupConfigurationError("Select 1 for the default folder or 2 for another folder.")
    selected = _require_writable_directory(target, create=True)
    checkpoint = selected / "agent_memory_fastapi.db"
    environ["REPORT_AGENT_RUNTIME_ROOT"] = str(selected)
    environ["REPORT_AGENT_CHECKPOINT_DB_PATH"] = str(checkpoint)
    if persist:
        persist_local_env_values(
            root,
            {
                "REPORT_AGENT_RUNTIME_ROOT": str(selected),
            },
        )
    return selected


def prepare_environment(
    *,
    project_root: str | Path = PROJECT_ROOT,
    environ: MutableMapping[str, str] = os.environ,
) -> None:
    root = Path(project_root).resolve()
    environ.setdefault("REPORT_AGENT_STATIC_DIR", str(native_static_dir(root)))
    environ.setdefault("REPORT_AGENT_RUNTIME_ROOT", str(native_runtime_root(root)))
    environ.setdefault("REPORT_AGENT_STUDY_ROOT", str(native_study_root(root)))
    environ.setdefault(
        "REPORT_AGENT_CHECKPOINT_DB_PATH",
        str(native_checkpoint_db_path(root)),
    )


def validate_python_version(
    python_version: Sequence[int] = sys.version_info,
) -> None:
    if tuple(python_version[:2]) != (3, 12):
        found = ".".join(str(part) for part in python_version[:2])
        raise StartupConfigurationError(
            f"Python 3.12 is required; this interpreter is Python {found}. "
            "Activate the project environment first: source .venv/bin/activate"
        )


def validate_startup(
    *,
    project_root: str | Path = PROJECT_ROOT,
    environ: MutableMapping[str, str] = os.environ,
    python_version: Sequence[int] = sys.version_info,
    model_availability: ModelAvailability | None = None,
) -> None:
    validate_python_version(python_version)

    if model_availability is None:
        try:
            model_availability_from_configured_credentials(environ)
        except ValueError as error:
            raise StartupConfigurationError(str(error)) from error

    configured_static = environ.get("REPORT_AGENT_STATIC_DIR", "").strip()
    static_root = (
        Path(configured_static)
        if configured_static
        else native_static_dir(project_root)
    )
    index_path = static_root / "index.html"
    if not index_path.is_file():
        expected = Path(project_root) / "frontend" / "dist" / "index.html"
        display = "frontend/dist/index.html" if index_path == expected else index_path
        raise StartupConfigurationError(
            f"The built browser UI is missing at '{display}'. "
            "Restore the committed frontend/dist files."
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    show_provider_setup_log_lines()
    try:
        validate_python_version()
        shell_names = load_startup_environment()
        # Once, right after the files: a keychain key wins over a file value
        # of the same name, never over one the shell set.
        key_store = open_key_store(PROJECT_ROOT, os.environ, shell_names)
        print(f"Provider keys: {key_store.message}")
        ensure_guarded_python_acknowledgement()
        configure_native_runtime()
        prepare_environment()
        model_availability = configure_and_verify_providers(
            force=args.reconfigure,
            store=key_store.store,
        )
        validate_startup(model_availability=model_availability)
    except StartupConfigurationError as exc:
        print(f"Startup configuration error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Startup configuration error: {exc}", file=sys.stderr)
        return 2

    runtime = Path(os.environ["REPORT_AGENT_RUNTIME_ROOT"])
    runtime.mkdir(parents=True, exist_ok=True)

    import uvicorn
    from api.app import build_application

    application = build_application(
        environ=os.environ,
        model_availability=model_availability,
        project_root=PROJECT_ROOT,
        key_store=key_store,
    )

    print(f"Epidemiology Research Agent: http://{args.host}:{args.port}")
    if model_availability.setup_required:
        print("No AI provider is ready yet: open the address above to add an API key.")
    uvicorn.run(
        application,
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

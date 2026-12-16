"""The web key screen's service: save, replace or remove provider keys at runtime."""
from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from pathlib import Path
import threading
from typing import Any

from utils.env_loader import persist_local_env_values, remove_saved_env_values
from utils.model_availability import (
    ModelAvailability,
    ProviderEndpoint,
    profile_endpoint,
    registered_model_profiles,
    replace_provider_models,
)
from utils.model_runtime_profiles import (
    ENABLED_CUSTOM_ENDPOINTS_ENV,
    OPENROUTER_BASE_URL,
    PROVIDER_API_KEY_ENVS,
    PROVIDER_OPENAI_COMPATIBLE,
    PROVIDER_OPENROUTER,
    ModelRuntimeProfile,
    enabled_custom_endpoint_ids,
)
from utils.provider_setup import (
    BEDROCK_ENV_KEYS,
    BEDROCK_KEY_NAMES,
    COMPATIBLE_ENDPOINTS_HINT,
    KEY_PROVIDERS,
    OPENROUTER_MODELS_HINT,
    CompatibleDiscoverer,
    CredentialVerifier,
    ProviderSetupError,
    bedrock_key_status,
    compatible_endpoint_options,
    disable_compatible_endpoint,
    enable_compatible_endpoint,
    provider_label,
    remove_bedrock,
    remove_provider_key,
    saved_key_source,
    verify_and_save_bedrock,
    verify_and_save_provider_key,
    verify_compatible_endpoint,
    web_setup_available,
)


EXTRA_ORIGINS_ENV = "REPORT_AGENT_KEY_SCREEN_EXTRA_ORIGINS"

BedrockDiscoverer = Callable[[Mapping[str, str]], Mapping[str, ModelRuntimeProfile]]

_READ_ONLY_MESSAGE = (
    "This {label} setting comes from the environment (your shell or config/app.env), "
    "not from this app, so it can only be changed there."
)


def _container_message(provider: str) -> str:
    if provider == "bedrock":
        names = "BEDROCK_API_KEY and BEDROCK_REGION"
    elif provider == PROVIDER_OPENAI_COMPATIBLE:
        names = ENABLED_CUSTOM_ENDPOINTS_ENV
    else:
        names = PROVIDER_API_KEY_ENVS[provider]
    return f"In the container, set {names} in the container environment instead, then restart it."


class ProviderSetupController:
    """Owns the current model catalog and swaps it when a provider setting changes.

    ``apply`` installs a new catalog into the running application. Network
    verification runs under this controller's own lock only, never under the
    runtime's lock, so open conversations keep responding meanwhile.
    """

    def __init__(
        self,
        *,
        availability: ModelAvailability,
        environ: MutableMapping[str, str],
        project_root: str | Path,
        apply: Callable[[ModelAvailability], None],
        discoverer: BedrockDiscoverer | None = None,
        verifier: CredentialVerifier | None = None,
        compatible_discoverer: CompatibleDiscoverer | None = None,
        persist: Callable[[str | Path, dict[str, str]], None] = persist_local_env_values,
        remove: Callable[[str | Path, set[str]], None] = remove_saved_env_values,
    ) -> None:
        self._availability = availability
        self._environ = environ
        self._project_root = project_root
        self._apply = apply
        self._discoverer = discoverer
        self._verifier = verifier
        self._compatible_discoverer = compatible_discoverer
        self._persist = persist
        self._remove = remove
        self._lock = threading.Lock()

    @property
    def availability(self) -> ModelAvailability:
        return self._availability

    @property
    def web_setup_available(self) -> bool:
        return web_setup_available(self._environ)

    @property
    def extra_page_origins(self) -> frozenset[str]:
        """Origins besides the app's own page allowed to change keys (dev servers).

        Set REPORT_AGENT_KEY_SCREEN_EXTRA_ORIGINS to a comma-separated list of
        exact origins, such as http://127.0.0.1:5173 for the Vite dev server.
        """
        raw = str(self._environ.get(EXTRA_ORIGINS_ENV, "") or "")
        return frozenset(part.strip().lower() for part in raw.split(",") if part.strip())

    # --- status ---------------------------------------------------------------

    def _provider_state(self, configured: bool, provider: str) -> str:
        catalog = self._availability
        working = any(
            catalog.registered_profiles[model_id].provider == provider
            for model_id in catalog.available_model_ids
        )
        if not configured:
            return "not_set"
        return "working" if working else "not_working"

    def _source(self, names: tuple[str, ...]) -> str:
        return saved_key_source(self._project_root, self._environ, names)

    def _compatible_status(self) -> dict[str, Any]:
        enabled = set(enabled_custom_endpoint_ids(self._environ))
        catalog = self._availability
        working = {
            catalog.registered_profiles[model_id].custom_endpoint_id
            for model_id in catalog.available_model_ids
            if catalog.registered_profiles[model_id].provider == PROVIDER_OPENAI_COMPATIBLE
        }
        try:
            options = compatible_endpoint_options(self._environ)
            config_error = None
        except ProviderSetupError as error:
            options = {}
            config_error = error.message
        endpoints = [
            {
                "id": endpoint_id,
                "label": label,
                "enabled": endpoint_id in enabled,
                "state": (
                    "not_set"
                    if endpoint_id not in enabled
                    else "working" if endpoint_id in working else "not_working"
                ),
            }
            for endpoint_id, label in options.items()
        ]
        return {
            "source": self._source((ENABLED_CUSTOM_ENDPOINTS_ENV,)),
            "endpoints": endpoints,
            "hint": config_error or (None if endpoints else COMPATIBLE_ENDPOINTS_HINT),
        }

    def _openrouter_models_registered(self) -> bool:
        try:
            profiles = registered_model_profiles(self._environ)
        except ValueError:
            return False
        return any(profile.provider == PROVIDER_OPENROUTER for profile in profiles.values())

    def status(self) -> dict[str, Any]:
        """Setup state only: per provider, whether a key is set, where from, and if it works.

        Nothing here is derived from a key's value beyond "set or not".
        """
        bedrock = bedrock_key_status(self._environ)
        providers: dict[str, dict[str, Any]] = {}
        for provider in KEY_PROVIDERS:
            configured = bool(str(self._environ.get(PROVIDER_API_KEY_ENVS[provider], "") or "").strip())
            providers[provider] = {
                "configured": configured,
                "state": self._provider_state(configured, provider),
                "source": self._source((PROVIDER_API_KEY_ENVS[provider],)),
            }
        providers[PROVIDER_OPENROUTER]["hint"] = (
            None if self._openrouter_models_registered() else OPENROUTER_MODELS_HINT
        )
        return {
            "setup_required": self._availability.setup_required,
            "web_setup_available": self.web_setup_available,
            "bedrock": {
                **bedrock,
                "state": self._provider_state(bedrock["configured"], "bedrock"),
                "source": self._source(BEDROCK_KEY_NAMES),
            },
            "providers": providers,
            "compatible": self._compatible_status(),
        }

    # --- guards ---------------------------------------------------------------

    def _require_web_setup(self, provider: str) -> None:
        if not self.web_setup_available:
            raise ProviderSetupError("WEB_SETUP_UNAVAILABLE", _container_message(provider))

    def _require_app_managed(self, provider: str, names: tuple[str, ...]) -> None:
        """Refuse to change a setting that comes from the shell or config/app.env."""
        if self._source(names) == "environment":
            raise ProviderSetupError(
                "KEY_READ_ONLY",
                _READ_ONLY_MESSAGE.format(label=provider_label(provider)),
            )

    # --- Amazon Bedrock -------------------------------------------------------

    def save_bedrock(self, api_key: object, region: object) -> dict[str, Any]:
        self._require_web_setup("bedrock")
        with self._lock:
            self._require_app_managed("bedrock", BEDROCK_KEY_NAMES)
            current = self._availability

            def prepare(
                candidate: Mapping[str, str],
                profiles: Mapping[str, ModelRuntimeProfile],
            ) -> ModelAvailability:
                return replace_provider_models(current, candidate, "bedrock", profiles)

            result = verify_and_save_bedrock(
                api_key,
                region,
                project_root=self._project_root,
                environ=self._environ,
                discoverer=self._discoverer,
                persist=self._persist,
                prepare=prepare,
            )
            self._install(result.prepared)
        return self.status()

    def remove_bedrock(self) -> dict[str, Any]:
        self._require_web_setup("bedrock")
        with self._lock:
            self._require_app_managed("bedrock", BEDROCK_KEY_NAMES)
            without_bedrock = {
                name: value
                for name, value in self._environ.items()
                if name not in BEDROCK_ENV_KEYS
            }
            updated = self._without_provider(without_bedrock, "bedrock", "the key")
            remove_bedrock(project_root=self._project_root, environ=self._environ, remove=self._remove)
            self._install(updated)
        return self.status()

    # --- OpenAI, Anthropic and OpenRouter -------------------------------------

    def _require_key_provider(self, provider: str) -> None:
        if provider not in KEY_PROVIDERS:
            raise ProviderSetupError("PROVIDER_UNKNOWN", "Choose OpenAI, Anthropic or OpenRouter.")

    def save_key(self, provider: str, api_key: object) -> dict[str, Any]:
        self._require_key_provider(provider)
        self._require_web_setup(provider)
        with self._lock:
            self._require_app_managed(provider, (PROVIDER_API_KEY_ENVS[provider],))
            current = self._availability

            def prepare(candidate: Mapping[str, str]) -> ModelAvailability:
                # Only the endpoint just checked becomes verified. A registered
                # model with its own key name or base_url keeps the state
                # startup gave it: still usable if it was, never newly usable.
                checked = ProviderEndpoint(
                    provider=provider,
                    api_key_env=PROVIDER_API_KEY_ENVS[provider],
                    base_url=OPENROUTER_BASE_URL if provider == PROVIDER_OPENROUTER else None,
                )
                profiles = {
                    model_id: profile
                    for model_id, profile in registered_model_profiles(candidate).items()
                    if profile.provider == provider and profile_endpoint(profile) == checked
                }
                profiles.update(
                    {
                        model_id: current.registered_profiles[model_id]
                        for model_id in current.available_model_ids
                        if current.registered_profiles[model_id].provider == provider
                        and profile_endpoint(current.registered_profiles[model_id]) != checked
                    }
                )
                return replace_provider_models(current, candidate, provider, profiles)

            result = verify_and_save_provider_key(
                provider,
                api_key,
                project_root=self._project_root,
                environ=self._environ,
                verifier=self._verifier,
                persist=self._persist,
                prepare=prepare,
            )
            self._install(result.prepared)
        return self.status()

    def remove_key(self, provider: str) -> dict[str, Any]:
        self._require_key_provider(provider)
        self._require_web_setup(provider)
        with self._lock:
            names = (PROVIDER_API_KEY_ENVS[provider],)
            self._require_app_managed(provider, names)
            without_key = {name: value for name, value in self._environ.items() if name not in names}
            updated = self._without_provider(without_key, provider, "the key")
            remove_provider_key(
                provider,
                project_root=self._project_root,
                environ=self._environ,
                remove=self._remove,
            )
            self._install(updated)
        return self.status()

    # --- compatible endpoints -------------------------------------------------

    def enable_endpoint(self, endpoint_id: object) -> dict[str, Any]:
        self._require_web_setup(PROVIDER_OPENAI_COMPATIBLE)
        with self._lock:
            self._require_app_managed(PROVIDER_OPENAI_COMPATIBLE, (ENABLED_CUSTOM_ENDPOINTS_ENV,))
            current = self._availability

            def prepare(candidate: Mapping[str, str]) -> ModelAvailability:
                selected = str(candidate[ENABLED_CUSTOM_ENDPOINTS_ENV])
                profiles = self._checked_endpoint_profiles(selected, candidate, current)
                return replace_provider_models(current, candidate, PROVIDER_OPENAI_COMPATIBLE, profiles)

            updated = enable_compatible_endpoint(
                endpoint_id,
                project_root=self._project_root,
                environ=self._environ,
                persist=self._persist,
                prepare=prepare,
            )
            self._install(updated)
        return self.status()

    def disable_endpoint(self, endpoint_id: object) -> dict[str, Any]:
        self._require_web_setup(PROVIDER_OPENAI_COMPATIBLE)
        with self._lock:
            self._require_app_managed(PROVIDER_OPENAI_COMPATIBLE, (ENABLED_CUSTOM_ENDPOINTS_ENV,))
            current = self._availability

            def prepare(candidate: Mapping[str, str]) -> ModelAvailability:
                still_enabled = set(enabled_custom_endpoint_ids(candidate))
                kept = {
                    model_id: current.registered_profiles[model_id]
                    for model_id in current.available_model_ids
                    if current.registered_profiles[model_id].provider == PROVIDER_OPENAI_COMPATIBLE
                    and current.registered_profiles[model_id].custom_endpoint_id in still_enabled
                }
                return replace_provider_models(current, candidate, PROVIDER_OPENAI_COMPATIBLE, kept)

            updated = disable_compatible_endpoint(
                endpoint_id,
                project_root=self._project_root,
                environ=self._environ,
                persist=self._persist,
                remove=self._remove,
                prepare=prepare,
            )
            self._install(updated)
        return self.status()

    def _checked_endpoint_profiles(
        self,
        endpoint_id: str,
        candidate: Mapping[str, str],
        current: ModelAvailability,
    ) -> dict[str, ModelRuntimeProfile]:
        from utils.provider_startup import (
            discover_openai_compatible_models,
            verify_provider_credential,
        )

        profiles = verify_compatible_endpoint(
            endpoint_id,
            candidate,
            verifier=self._verifier or verify_provider_credential,
            discoverer=self._compatible_discoverer or discover_openai_compatible_models,
        )
        # Startup refuses a discovered id that another model already uses.
        others = {
            model_id
            for model_id, profile in current.registered_profiles.items()
            if profile.provider != PROVIDER_OPENAI_COMPATIBLE
        }
        if set(profiles) & others:
            raise ProviderSetupError(
                "ENDPOINT_MODEL_ID_CONFLICT",
                "The endpoint serves a model whose id is already used by another model. "
                "Rename the endpoint in config/custom_models.json, then retry.",
            )
        return profiles

    # --- shared ---------------------------------------------------------------

    def _without_provider(
        self,
        environ_after: Mapping[str, str],
        provider: str,
        what: str,
    ) -> ModelAvailability:
        try:
            return replace_provider_models(self._availability, environ_after, provider, {})
        except ValueError:
            raise ProviderSetupError(
                "NO_USABLE_MODEL",
                f"Removing {what} would leave no model that can be chosen by default.",
            ) from None

    def _install(self, availability: ModelAvailability) -> None:
        # The runtime swaps its catalog first, as one snapshot; graphs and
        # titles read only that snapshot. This copy feeds status() and the next
        # change, and is published second, so status() never reports a model
        # the runtime does not offer yet.
        self._apply(availability)
        self._availability = availability


__all__ = ["BedrockDiscoverer", "ProviderSetupController"]

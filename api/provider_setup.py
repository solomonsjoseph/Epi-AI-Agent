"""The web key screen's service: save, replace or remove the Bedrock key at runtime."""
from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from pathlib import Path
import threading
from typing import Any

from utils.env_loader import persist_local_env_values, remove_saved_env_values
from utils.model_availability import ModelAvailability, replace_provider_models
from utils.model_runtime_profiles import ModelRuntimeProfile
from utils.provider_setup import (
    BEDROCK_ENV_KEYS,
    ProviderSetupError,
    bedrock_key_status,
    remove_bedrock,
    verify_and_save_bedrock,
    web_setup_available,
)


EXTRA_ORIGINS_ENV = "REPORT_AGENT_KEY_SCREEN_EXTRA_ORIGINS"

BedrockDiscoverer = Callable[[Mapping[str, str]], Mapping[str, ModelRuntimeProfile]]


class ProviderSetupController:
    """Owns the current model catalog and swaps it when the Bedrock key changes.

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
        persist: Callable[[str | Path, dict[str, str]], None] = persist_local_env_values,
        remove: Callable[[str | Path, set[str]], None] = remove_saved_env_values,
    ) -> None:
        self._availability = availability
        self._environ = environ
        self._project_root = project_root
        self._apply = apply
        self._discoverer = discoverer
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

    def status(self) -> dict[str, Any]:
        """Setup state only: whether a key is saved and works, and its region."""
        bedrock = bedrock_key_status(self._environ)
        catalog = self._availability
        working = any(
            catalog.registered_profiles[model_id].provider == "bedrock"
            for model_id in catalog.available_model_ids
        )
        if not bedrock["configured"]:
            state = "not_set"
        elif working:
            state = "working"
        else:
            state = "not_working"
        return {
            "setup_required": catalog.setup_required,
            "web_setup_available": self.web_setup_available,
            "bedrock": {**bedrock, "state": state},
        }

    def _require_web_setup(self) -> None:
        if not self.web_setup_available:
            raise ProviderSetupError(
                "WEB_SETUP_UNAVAILABLE",
                "In the container, set BEDROCK_API_KEY and BEDROCK_REGION in the "
                "container environment instead.",
            )

    def save_bedrock(self, api_key: object, region: object) -> dict[str, Any]:
        self._require_web_setup()
        with self._lock:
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
        self._require_web_setup()
        with self._lock:
            without_bedrock = {
                name: value
                for name, value in self._environ.items()
                if name not in BEDROCK_ENV_KEYS
            }
            try:
                updated = replace_provider_models(self._availability, without_bedrock, "bedrock", {})
            except ValueError:
                raise ProviderSetupError(
                    "NO_USABLE_MODEL",
                    "Removing the key would leave no model that can be chosen by default.",
                ) from None
            remove_bedrock(project_root=self._project_root, environ=self._environ, remove=self._remove)
            self._install(updated)
        return self.status()

    def _install(self, availability: ModelAvailability) -> None:
        # The runtime swaps its catalog first, as one snapshot; graphs and
        # titles read only that snapshot. This copy feeds status() and the next
        # change, and is published second, so status() never reports a model
        # the runtime does not offer yet.
        self._apply(availability)
        self._availability = availability


__all__ = ["ProviderSetupController"]

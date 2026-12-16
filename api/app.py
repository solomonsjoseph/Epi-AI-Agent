from __future__ import annotations

import logging
from collections.abc import Mapping, MutableMapping
import os
from pathlib import Path

from fastapi import FastAPI

from api.activity_store import SqliteActivityStore
from api.auth import RequestIdentity
from api.conversation_history import (
    ConversationTitleGenerator,
    ConversationHistoryStore,
)
from api.deployment import (
    checkpoint_db_path,
    runtime_root,
    static_dir,
    study_root,
)
from api.provider_setup import BedrockDiscoverer, ProviderSetupController
from api.runtime import GraphBuildContext, ReportAgentApiRuntime, RuntimeSettings
from api.schemas import RuntimeCapabilities, RuntimeCapability
from api.server import create_app
from db_rag.config import resolve_db_rag_reranker_model
from db_rag.embedding_routes import EmbeddingRoute
from db_rag.embedding_startup import (
    assess_study_compatibility,
    initialize_embedding,
)
from db_rag.readiness import DbRagReadiness, resolve_db_rag_readiness
from db_rag.retrieval_status import lexical_fallback_status
from db_rag.session_studies import bind_session_studies
from epi_agent.activity import NULL_ACTIVITY_SINK
from epi_agent.studies import StudyRegistry
from epi_agent.runtimes.python import LocalPythonRuntime
from graph.builder import build_graph
from llm_vllm import build_chat_llm, build_openai_llm, resolve_provider_api_key
from study_package.registry import discover_studies
from utils.env_loader import PROJECT_ROOT, load_app_environment
from utils.keychain_store import KeyStoreChoice, open_key_store
from utils.provider_setup import CompatibleDiscoverer, CredentialVerifier
from utils.model_availability import (
    ModelAvailability,
    model_availability_from_configured_credentials,
)
from utils.model_runtime_profiles import (
    PROVIDER_ANTHROPIC,
    PROVIDER_BEDROCK,
    ModelRuntimeProfile,
)
from utils.upload_plug import (
    LEASE_NO_KEY_MESSAGE,
    LEASE_PROVIDER_UNSUPPORTED_MESSAGE,
    LeaseKey,
    UploadPlugError,
    UploadPlugSettings,
)
from utils.runtime_defaults import (
    DEFAULT_MAX_AUTO_STEPS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    configured_epi_agent_max_iterations,
)


_NO_STUDY_MESSAGE = "No study package is installed."
_LOGGER = logging.getLogger(__name__)


def _history_store(
    db_path: str | os.PathLike[str],
) -> ConversationHistoryStore:
    """Open history and claim legacy rows for the fixed local principal."""
    store = ConversationHistoryStore(db_path)
    store.claim_unowned("local-user")
    return store


def _provider_key(
    profile: ModelRuntimeProfile,
    environ: Mapping[str, str],
) -> str:
    if profile.provider == "bedrock":
        from utils.bedrock import resolve_bedrock_settings
        return resolve_bedrock_settings(environ).api_key
    configured = (
        str(environ.get(profile.api_key_env, "") or "").strip()
        if profile.api_key_env
        else ""
    )
    if not configured and profile.api_key_required:
        env_name = profile.api_key_env or "the provider API key"
        raise ValueError(f"{env_name} is required.")
    return resolve_provider_api_key(profile, api_key=configured)


def upload_plug_lease_key(
    profile: ModelRuntimeProfile | None,
    environ: Mapping[str, str],
) -> LeaseKey:
    """The key the upload checker borrows for one upload window (contract 6).

    It is the key of the provider this conversation's model runs on, read from
    ``environ`` the same way that model's own calls read it (``_provider_key``):
    the Amazon Bedrock key and region, or the Anthropic key. Any other provider
    is unsupported; a model with no usable key (``profile`` is None) or a
    missing key or region is "no key". Never a process-environment fallback.
    """
    if profile is None:
        raise UploadPlugError("LEASE_NO_KEY", LEASE_NO_KEY_MESSAGE)
    if profile.provider == PROVIDER_BEDROCK:
        from utils.bedrock import resolve_bedrock_settings

        try:
            settings = resolve_bedrock_settings(environ)
        except ValueError:
            raise UploadPlugError("LEASE_NO_KEY", LEASE_NO_KEY_MESSAGE) from None
        return LeaseKey(provider="bedrock", key=settings.api_key, region=settings.region)
    if profile.provider == PROVIDER_ANTHROPIC:
        # _provider_key falls back to the process environment, or to a placeholder for a
        # profile that needs no key; the lease takes only a key held in ``environ``.
        if not str(environ.get(profile.api_key_env or "", "") or "").strip():
            raise UploadPlugError("LEASE_NO_KEY", LEASE_NO_KEY_MESSAGE)
        try:
            key = _provider_key(profile, environ)
        except ValueError:
            raise UploadPlugError("LEASE_NO_KEY", LEASE_NO_KEY_MESSAGE) from None
        return LeaseKey(provider="anthropic", key=key)
    raise UploadPlugError("LEASE_PROVIDER_UNSUPPORTED", LEASE_PROVIDER_UNSUPPORTED_MESSAGE)


def _db_rag_readiness(
    studies: StudyRegistry,
    *,
    embedding_route: EmbeddingRoute,
) -> DbRagReadiness:
    if not studies.values:
        return DbRagReadiness(
            status="not_configured",
            message=_NO_STUDY_MESSAGE,
        )
    readiness = [
        resolve_db_rag_readiness(
            paths=paths,
            expected_embedding_model=(
                embedding_route.model if embedding_route.available else None
            ),
        )
        for study in studies.values
        if (paths := getattr(study, "db_rag_paths", None)) is not None
    ]
    available_count = sum(item.available for item in readiness)
    if available_count:
        if not embedding_route.available:
            fallback_status = lexical_fallback_status(
                embedding_route.model,
                embedding_route.unavailable_reason_code
                or "EMBEDDING_CONFIGURATION_UNAVAILABLE",
                provider=embedding_route.provider,
                credential_env=embedding_route.credential_env,
            )
            return DbRagReadiness(
                status="available",
                message=(
                    "DB-RAG dataset retrieval is available with lexical fallback; "
                    f"{fallback_status.as_dict()['message']}"
                ),
            )
        return DbRagReadiness(
            status="available",
            message=(
                "DB-RAG dataset retrieval is available for "
                f"{available_count} installed "
                f"stud{'y' if available_count == 1 else 'ies'}."
            ),
        )
    return DbRagReadiness(
        status="not_configured",
        message="No installed study package has an available DB-RAG dataset.",
    )


def _capability(
    studies: StudyRegistry,
    attribute: str,
    label: str,
) -> RuntimeCapability:
    if not studies.values:
        return RuntimeCapability(
            status="not_configured",
            message=_NO_STUDY_MESSAGE,
        )
    available_count = sum(
        getattr(study, attribute, None) is not None
        for study in studies.values
    )
    if not available_count:
        return RuntimeCapability(
            status="not_configured",
            message=f"No installed study package has {label}.",
        )
    return RuntimeCapability(
        status="available",
        message=(
            f"{label.capitalize()} is available for {available_count} installed "
            f"stud{'y' if available_count == 1 else 'ies'}."
        ),
    )


def _default_timeout_seconds(catalog: ModelAvailability) -> float | None:
    if catalog.setup_required:
        return None
    return catalog.registered_profiles[catalog.default_model_id].workflow_timeout_seconds


def build_application(
    *,
    environ: MutableMapping[str, str] | None = None,
    model_availability: ModelAvailability | None = None,
    project_root: str | os.PathLike[str] = PROJECT_ROOT,
    bedrock_discoverer: BedrockDiscoverer | None = None,
    provider_verifier: CredentialVerifier | None = None,
    compatible_discoverer: CompatibleDiscoverer | None = None,
    key_store: KeyStoreChoice | None = None,
    upload_plug: UploadPlugSettings | None = None,
) -> FastAPI:
    """Build one fully configured application from startup-time settings.

    A setup-required ``model_availability`` (no usable model) starts the app
    with no models so the browser can show the provider key screen.

    ``key_store`` is the store run_fastapi picked at startup. Without it, an
    app that loads its own environment picks one the same way; a caller that
    passes ``environ`` gets the protected file.

    ``upload_plug`` is for tests; without it the plug settings come from the
    process environment.
    """
    if environ is None:
        shell_names = load_app_environment()
        environ = os.environ
        if key_store is None:
            key_store = open_key_store(project_root, environ, shell_names)

    initial_catalog = model_availability or model_availability_from_configured_credentials(
        environ
    )
    max_iterations = configured_epi_agent_max_iterations(environ)
    if not initial_catalog.setup_required:
        _provider_key(initial_catalog.registered_profiles[initial_catalog.default_model_id], environ)
        _provider_key(initial_catalog.registered_profiles[initial_catalog.title_model_id], environ)

    runtime_root_path = (
        Path(environ["REPORT_AGENT_RUNTIME_ROOT"])
        if environ.get("REPORT_AGENT_RUNTIME_ROOT", "").strip()
        else runtime_root()
    )
    selected_study_root = (
        Path(environ["REPORT_AGENT_STUDY_ROOT"])
        if environ.get("REPORT_AGENT_STUDY_ROOT", "").strip()
        else study_root()
    )
    db_path = (
        Path(environ["REPORT_AGENT_CHECKPOINT_DB_PATH"])
        if environ.get("REPORT_AGENT_CHECKPOINT_DB_PATH", "").strip()
        else checkpoint_db_path(runtime_root_path)
    )
    try:
        activity_store: SqliteActivityStore | None = SqliteActivityStore(db_path)
    except Exception:
        _LOGGER.exception("Agent activity persistence is unavailable")
        activity_store = None
    selected_static_dir = (
        Path(environ["REPORT_AGENT_STATIC_DIR"])
        if environ.get("REPORT_AGENT_STATIC_DIR", "").strip()
        else static_dir()
    )

    studies = discover_studies(selected_study_root / "studies")
    embedding_startup = initialize_embedding(environ)
    embedding_route = embedding_startup.route
    embedding_startup_status = assess_study_compatibility(
        embedding_startup.status,
        embedding_route,
        studies,
    )
    db_rag_embedding_model = embedding_route.model
    db_rag_readiness = _db_rag_readiness(
        studies,
        embedding_route=embedding_route,
    )

    def graph_factory(
        settings: RuntimeSettings,
        context: GraphBuildContext,
    ):
        bound_studies = bind_session_studies(
            studies,
            embedding_route=embedding_route,
        )
        # Read the runtime's catalog snapshot, never the provider controller's
        # copy: this runs under the runtime lock the catalog swaps under, so
        # the profile comes from the catalog the graph is tagged with.
        profile = report_runtime.model_catalog().registered_models[settings.model_name]
        llm_builder = (
            build_openai_llm
            if profile.provider == "openai"
            else build_chat_llm
        )
        llm_kwargs = dict(
            model_name=settings.model_name,
            api_key=_provider_key(profile, environ),
            temperature=settings.temperature,
            top_p=settings.top_p,
        )
        if profile.provider != "openai":
            llm_kwargs["profile"] = profile
        llm = llm_builder(**llm_kwargs)
        return build_graph(
            llm,
            model_profile=profile,
            db_path=db_path,
            runtime_root=runtime_root_path,
            storage=context.storage,
            studies=bound_studies.studies,
            db_rag_readiness_by_study=bound_studies.readiness,
            db_rag_embedding_model=db_rag_embedding_model,
            max_iterations=max_iterations,
            python_runtime=LocalPythonRuntime(
                runtime_root=context.storage.execution,
            ),
            activity_sink=activity_store or NULL_ACTIVITY_SINK,
        )

    runtime_settings = {
        "model_name": initial_catalog.default_model_id,
        "temperature": DEFAULT_TEMPERATURE,
        "top_p": DEFAULT_TOP_P,
        "max_steps": DEFAULT_MAX_AUTO_STEPS,
        "timeout_seconds": _default_timeout_seconds(initial_catalog),
        "db_rag_embedding_model": db_rag_embedding_model,
        "db_rag_reranker_model": resolve_db_rag_reranker_model() or "disabled",
    }
    history_store = _history_store(db_path)

    def title_generator(_settings: RuntimeSettings, _provider_api_key: str) -> ConversationTitleGenerator | None:
        # One snapshot for the title model and its profile. A key removal can
        # leave no title model while a send is finishing: then skip the title.
        catalog = report_runtime.model_catalog()
        title_profile = catalog.registered_models.get(catalog.title_model_name)
        if title_profile is None:
            return None
        return ConversationTitleGenerator(
            build_chat_llm(
                model_name=catalog.title_model_name,
                profile=title_profile,
                api_key=_provider_key(title_profile, environ),
            )
        )

    report_runtime = ReportAgentApiRuntime(
        graph_factory=graph_factory,
        default_runtime_settings=runtime_settings,
        models=list(initial_catalog.available_model_ids),
        registered_models=initial_catalog.registered_profiles,
        runtime_root=runtime_root_path,
        checkpoint_path=db_path,
        history_store=history_store,
        title_generator_factory=title_generator,
        title_model_name=initial_catalog.title_model_id,
        capabilities=RuntimeCapabilities(
            python_execution=RuntimeCapability(
                status="available",
                message=(
                    "Generated Python is available in Guarded Local mode with "
                    "host permissions and no operating-system security boundary."
                ),
            ),
            publication_knowledge=_capability(
                studies,
                "knowledge",
                "publication knowledge",
            ),
            study_design=_capability(
                studies,
                "study_design",
                "study design",
            ),
            db_rag_dataset=RuntimeCapability(
                status=db_rag_readiness.status,
                message=db_rag_readiness.message,
            ),
        ),
        embedding_startup_status=embedding_startup_status,
        activity_store=activity_store,
    )


    def apply_catalog(catalog: ModelAvailability) -> None:
        report_runtime.replace_model_catalog(
            models=catalog.available_model_ids,
            registered_models=catalog.registered_profiles,
            default_model_name=catalog.default_model_id,
            default_timeout_seconds=_default_timeout_seconds(catalog),
            title_model_name=catalog.title_model_id,
        )

    provider_setup = ProviderSetupController(
        availability=initial_catalog,
        environ=environ,
        project_root=project_root,
        apply=apply_catalog,
        discoverer=bedrock_discoverer,
        verifier=provider_verifier,
        compatible_discoverer=compatible_discoverer,
        key_store=key_store,
    )
    def lease_key(identity: RequestIdentity, thread_id: str) -> LeaseKey:
        # Read fresh on every window open: a saved, removed or moved key counts at once.
        return upload_plug_lease_key(
            report_runtime.thread_model_profile(identity, thread_id),
            environ,
        )

    application = create_app(
        runtime=report_runtime,
        provider_api_key="local-environment",
        static_dir=selected_static_dir,
        upload_plug=upload_plug,
        provider_setup=provider_setup,
        upload_plug_lease_key=lease_key,
    )
    application.state.report_agent_runtime = report_runtime
    return application


__all__ = ["build_application", "upload_plug_lease_key"]

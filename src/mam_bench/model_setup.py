"""Discover serving constraints before running cases; YAML owns request choices."""

import logging
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import quote

from freehand.runtime import providers
from freehand.runtime.agent import DEFAULT_CONFIG
from genai_prices.data_snapshot import get_snapshot
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from mam_bench.config import ModelSelection

logger = logging.getLogger(__name__)


class EndpointMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    name: str = ""
    tag: str
    provider_name: str
    status: int
    context_length: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    max_prompt_tokens: int | None = Field(default=None, gt=0)
    supported_parameters: list[str] | None = None
    supports_tool_choice: dict[str, bool] | None = None


class ModelEndpointData(BaseModel):
    model_config = ConfigDict(extra="ignore")
    endpoints: list[EndpointMetadata]


class EndpointResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    data: ModelEndpointData


class AdvertisedReasoning(BaseModel):
    """Catalog reasoning options, kept whole as evidence; never enforced."""

    model_config = ConfigDict(extra="allow")
    supported_efforts: list[str] | None = None


class CatalogEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    reasoning: AdvertisedReasoning | None = None


class CatalogResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    data: list[CatalogEntry]


class OpenRouterSettings(BaseSettings):
    """OpenRouter connection settings loaded from the environment or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="OPENROUTER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    base_url: str = "https://openrouter.ai/api/v1"
    api_key: SecretStr = Field(min_length=1)


class ResolvedModelSetup(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    selection: ModelSelection
    context_window_tokens: int
    output_ceiling: int
    config: dict[str, Any]
    metadata: dict[str, object]
    router: OpenRouterSettings | None = Field(default=None, repr=False, exclude=True)


def _resolved(
    selection: ModelSelection,
    context: int,
    ceiling: int,
    metadata: dict[str, object],
    router: OpenRouterSettings | None = None,
) -> ResolvedModelSetup:
    options = selection.freehand
    if options.max_output_tokens is not None and options.max_output_tokens > ceiling:
        raise ValueError("freehand.max_output_tokens exceeds the selected serving limit")
    provider = {
        "openai": providers.RESPONSES,
        "anthropic": providers.ANTHROPIC,
        "openrouter": providers.CHAT,
    }[selection.runtime]
    if (
        selection.runtime == "anthropic"
        and options.reasoning_effort is not None
        and providers.claude_name(selection.model).startswith(providers.NO_ADAPTIVE_THINKING)
    ):
        raise ValueError("Freehand does not apply reasoning_effort to this Anthropic model")
    cfg: dict[str, Any] = {
        "provider": provider,
        "model": selection.model,
        "api_base": providers.get(provider).api_base,
        "context_window": context,
        "reasoning_effort": DEFAULT_CONFIG["reasoning_effort"],
        "max_output_tokens": DEFAULT_CONFIG["max_output_tokens"],
        **options.model_dump(exclude_none=True),
    }
    # Keep compaction enabled for persistent sessions, including short contexts.
    threshold = int(context * 0.7)
    cfg["compaction"] = {
        "enabled": True,
        "threshold_tokens": threshold,
        "reserve_tokens": context - threshold,
        "keep_recent_tokens": min(40_000, threshold // 4),
    }
    if router is not None:
        cfg["stream"] = False  # Inspect final choice errors and missing usage before accounting.
        cfg["api_base"] = router.base_url
        cfg.setdefault("request_extra", {})["provider"] = {
            "only": [selection.provider],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
    return ResolvedModelSetup(
        selection=selection,
        context_window_tokens=context,
        output_ceiling=ceiling,
        config=cfg,
        metadata=metadata,
        router=router,
    )


async def _fetch_endpoints(
    model: str, connection: OpenRouterSettings
) -> tuple[EndpointResponse, AdvertisedReasoning | None]:
    """Endpoint limits plus the model's advertised reasoning options, if any."""
    async with AsyncOpenAI(
        base_url=connection.base_url,
        api_key=connection.api_key.get_secret_value(),
        max_retries=0,
        timeout=30,
    ) as client:
        payload = await client.get(
            f"/models/{quote(model, safe='/')}/endpoints", cast_to=dict[str, object]
        )
        # Only the catalog listing carries reasoning options; record, never enforce.
        catalog = CatalogResponse.model_validate(
            await client.get("/models", cast_to=dict[str, object])
        )
        reasoning = next((e.reasoning for e in catalog.data if e.id == model), None)
        return EndpointResponse.model_validate(payload), reasoning


def _matches_provider(endpoint: EndpointMetadata, provider: str) -> bool:
    selected = provider.casefold()
    tag = endpoint.tag.casefold()
    return selected in (tag, endpoint.provider_name.casefold()) or (
        "/" not in selected and tag.startswith(selected + "/")
    )


async def resolve_model_setup(selection: ModelSelection) -> ResolvedModelSetup:
    """Resolve provider constraints before constructing any Agent Session."""
    if selection.runtime in ("openai", "anthropic"):
        try:
            _, entry = get_snapshot().find_provider_model(
                selection.model, provider=None, provider_id=selection.runtime, provider_api_url=None
            )
            context = entry.context_window
        except LookupError:
            context = None
        if context is None:
            service = "OpenAI" if selection.runtime == "openai" else "Anthropic"
            raise ValueError(f"Selected {service} model has no genai-prices context metadata")
        return _resolved(
            selection,
            context,
            context,
            {
                "source": "genai_prices",
                "model": selection.model,
                "context_window_tokens": context,
                "advertised_reasoning": None,
            },
        )

    requested_provider = selection.provider
    assert requested_provider is not None
    connection = OpenRouterSettings()
    response, advertised = await _fetch_endpoints(selection.model, connection)
    endpoints = [
        endpoint
        for endpoint in response.data.endpoints
        if _matches_provider(endpoint, requested_provider) and endpoint.status == 0
    ]
    if not endpoints:
        raise ValueError(f"No active endpoints for selected provider {selection.provider!r}")
    if any(endpoint.context_length is None for endpoint in endpoints):
        raise ValueError("Selected OpenRouter endpoints do not report their serving context limits")
    context = min(
        endpoint.context_length for endpoint in endpoints if endpoint.context_length is not None
    )
    prompt_limits = [e.max_prompt_tokens for e in endpoints if e.max_prompt_tokens is not None]
    prompt_context = min([context, *prompt_limits])
    output_limits = [
        e.max_completion_tokens for e in endpoints if e.max_completion_tokens is not None
    ]
    known_parameters = [
        set(endpoint.supported_parameters)
        for endpoint in endpoints
        if endpoint.supported_parameters is not None
    ]
    supported = set[str].intersection(*known_parameters) if known_parameters else None
    if supported is not None and not {"tools", "tool_choice"} <= supported:
        raise ValueError("Selected provider endpoints do not support tools and tool_choice")
    options = selection.freehand
    extra = options.request_extra
    if (
        extra
        and supported is not None
        and (unsupported := set(extra.model_dump(exclude_none=True)) - supported)
    ):
        raise ValueError(f"Unsupported OpenRouter settings: {sorted(unsupported)}")
    choice = extra.tool_choice if extra else None
    effort = options.reasoning_effort
    efforts = advertised.supported_efforts if advertised is not None else None
    if effort is not None and efforts is not None and effort not in efforts:
        # OpenRouter remaps valid-but-unadvertised efforts without an error.
        logger.warning("reasoning_effort.unadvertised effort=%s advertised=%s", effort, efforts)

    completion_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    if supported is not None and "max_tokens" not in supported:
        if "max_completion_tokens" not in supported:
            raise ValueError("Selected endpoints have no shared completion token parameter")
        completion_parameter = "max_completion_tokens"

    unsupported_modes = {
        mode
        for endpoint in endpoints
        for mode, allowed in (endpoint.supports_tool_choice or {}).items()
        if allowed is False
    }
    if {"auto", "required"} <= unsupported_modes:
        raise ValueError("Selected endpoints have no shared usable tool_choice mode")
    if choice in unsupported_modes:
        raise ValueError("Explicit tool_choice is unsupported by selected endpoints")
    effective = selection
    # Provider routing takes slugs; metadata may also match a display name.
    if requested_provider.casefold() == endpoints[0].provider_name.casefold():
        matching_tags = {endpoint.tag.split("/", 1)[0] for endpoint in endpoints}
        if len(matching_tags) != 1:
            raise ValueError("Provider display name matches multiple slugs; choose a provider tag")
        effective = effective.model_copy(update={"provider": matching_tags.pop()})
    return _resolved(
        effective,
        prompt_context,
        min([context, *output_limits]),
        {
            "source": "openrouter_model_endpoints",
            "fetched_at": datetime.now(UTC).isoformat(),
            "model": selection.model,
            "provider": effective.provider,
            "requested_provider": selection.provider,
            "endpoints": [endpoint.model_dump(mode="json") for endpoint in endpoints],
            "context_window_tokens": prompt_context,
            "context_length": context,
            "supported_parameters": sorted(supported) if supported is not None else None,
            "parameter_metadata_complete": len(known_parameters) == len(endpoints),
            "completion_token_parameter": completion_parameter,
            "required_tool_choice_supported": False if "required" in unsupported_modes else None,
            "endpoint_status_policy": "Only status=0 accepted; not a health guarantee",
            "advertised_reasoning": advertised.model_dump(mode="json")
            if advertised is not None
            else None,
        },
        router=connection,
    )

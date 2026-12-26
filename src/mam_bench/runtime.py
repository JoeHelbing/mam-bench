"""Native SDK transports for Freehand. Credentials never enter the agent sandbox."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import anthropic
import openai
from freehand.runtime import providers
from freehand.runtime.agent import Agent
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from mam_bench.artifacts import ArtifactWriter
from mam_bench.config import AgentSettings, ModelSelection
from mam_bench.diagnostics import ExecutionFailure
from mam_bench.qualification import FallbackLedger


@dataclass(frozen=True)
class CaseRuntime:
    """Model access, agent settings, and artifacts for exactly one test case."""

    model: Model
    settings: AgentSettings
    writer: ArtifactWriter
    context_window_tokens: int
    # A benchmark run shares one ledger across its cases; standalone cases have none.
    fallbacks: FallbackLedger | None = None


class VLLMSettings(BaseSettings):
    """vLLM credentials loaded from the environment or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="VLLM_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
        hide_input_in_errors=True,
    )

    # Use a placeholder for the OpenAI client's credential check.
    api_key: SecretStr = SecretStr("api-key-not-set")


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


def tool_outputs(body: dict[str, Any]) -> Iterator[str]:
    """Only the most recent batch of Bash results, in the selected provider's format."""
    for item in reversed(body.get("messages") or body.get("input") or []):
        if item.get("role") == "assistant" or item.get("type") == "function_call":
            break
        if item.get("role") == "tool":
            yield item["content"]
        elif item.get("type") == "function_call_output":
            yield item["output"]
        elif isinstance(item.get("content"), list):
            for block in item["content"]:
                if block.get("type") == "tool_result":
                    yield block["content"]


class Model:
    def __init__(
        self, selection: ModelSelection, client: openai.AsyncOpenAI | anthropic.AsyncAnthropic
    ) -> None:
        self.selection = selection
        self.client = client
        self.ledger: ArtifactWriter | None = None
        self.spent = 0
        self.provider = {"openai": providers.Responses, "anthropic": providers.Anthropic}.get(
            selection.runtime, providers.Chat
        )()

    def track(self, writer: ArtifactWriter) -> None:
        self.ledger = writer
        path = writer.directory / "budget.jsonl"
        if path.exists():
            with path.open() as stream:
                self.spent = sum(json.loads(line)["tokens"] for line in stream)

    def charge(self, tokens: int) -> None:
        if tokens > 0 and self.spent + tokens > self.selection.settings.run_output_tokens:
            raise ExecutionFailure("budget", "Run output token allowance exhausted")
        if self.ledger:
            self.ledger.append("budget.jsonl", {"tokens": tokens})
        self.spent += tokens

    def configure(self, agent: Agent, context: int) -> None:
        settings = self.selection.settings
        agent.provider = self.provider
        agent.cfg.update(
            model=self.selection.model,
            api_base=str(self.client.base_url),
            stream=False,
            context_window=context,
            max_output_tokens=settings.max_completion_tokens,
            reasoning_effort=None,
            max_turns=None,
            max_cost_usd=None,
            compaction={
                "enabled": True,
                "threshold_tokens": int(context * settings.compaction_trigger_fraction),
                "keep_recent_tokens": settings.compaction_tail(context),
            },
        )
        agent.log_to_stderr = False
        agent.user = "sandbox user"

    def body(self, agent: Agent | SimpleNamespace) -> dict[str, Any]:
        selection = self.selection
        settings = selection.settings
        effort = settings.reasoning_effort
        provider = self.provider
        cap = agent.cfg.get("max_output_tokens") or 16384
        if not agent.tools:
            cap = min(cap, settings.summary_completion_tokens or cap)
        if isinstance(provider, providers.Anthropic):
            body = provider.params(agent)
            body["max_tokens"] = cap
            if effort is None or effort == "none":
                body.pop("thinking", None)
                body.pop("output_config", None)
            else:
                body["output_config"] = {"effort": effort}
        elif isinstance(provider, providers.Responses):
            body = provider.body(agent, False)
            body["max_output_tokens"] = cap
            if effort is None:
                body.pop("reasoning", None)
            else:
                body["reasoning"] = {"effort": effort}
        else:
            body = provider.body(agent)
            body.pop("max_completion_tokens", None)
            body.pop("max_tokens", None)
            body[selection.completion_token_parameter] = cap
            if selection.runtime == "openrouter":
                body["provider"] = {
                    "only": [selection.provider],
                    "allow_fallbacks": False,
                    "require_parameters": True,
                }
                if effort is not None:
                    body["reasoning"] = {"effort": effort}
            else:
                if selection.repetition_detection:
                    body["repetition_detection"] = selection.repetition_detection.model_dump()
                if effort is not None:
                    if selection.model.split("/")[-1].lower().startswith("qwen3.8-27b"):
                        template: dict[str, object] = {"enable_thinking": effort != "none"}
                        if effort != "none":
                            template["reasoning_effort"] = effort
                        body["chat_template_kwargs"] = template
                    else:
                        body["reasoning_effort"] = effort
        for key in ("temperature", "top_p", "top_k"):
            if (value := getattr(settings, key)) is not None:
                body[key] = value
        if agent.tools and (choice := settings.tool_choice):
            if selection.required_tool_choice_supported is False:
                choice = "auto"
            body["tool_choice"] = (
                {"type": "any" if choice == "required" else "auto"}
                if selection.runtime == "anthropic"
                else choice
            )
        if not agent.tools:
            body.pop("tools", None)
            body.pop("parallel_tool_calls", None)
        return body

    async def request(self, body: dict[str, Any]) -> dict[str, Any]:
        # Reserve the full cap before yielding. Interrupted calls retain their reservation.
        cap = (
            body.get("max_tokens") or body.get("max_completion_tokens") or body["max_output_tokens"]
        )
        self.charge(cap)
        route = {"openai": "/responses", "anthropic": "/v1/messages"}.get(
            self.selection.runtime, "/chat/completions"
        )
        try:
            data: dict[str, Any] = await self.client.post(route, cast_to=dict[str, Any], body=body)
        except (openai.APIError, anthropic.APIError) as exc:
            raise ExecutionFailure("provider", str(exc)) from exc
        usage = data.get("usage") or {}
        if isinstance(self.provider, providers.Chat):
            if not data.get("choices") or data["choices"][0].get("finish_reason") == "error":
                raise ExecutionFailure("provider", "Provider returned no completed choice")
            result = self.provider.from_json(data)
            result["finish_reason"] = data["choices"][0].get("finish_reason")
            if "cost" in usage:
                result["usage"]["cost_usd"] = usage["cost"]
        elif isinstance(self.provider, providers.Anthropic):
            read = usage.get("cache_read_input_tokens", 0)
            written = usage.get("cache_creation_input_tokens", 0)
            stop = data["stop_reason"]
            result = {
                "output": data["content"],
                "stop_reason": stop,
                "status": "incomplete" if stop == "max_tokens" else "completed",
                "usage": {
                    **usage,
                    "input_tokens": usage.get("input_tokens", 0) + read + written,
                    "input_tokens_details": {"cached_tokens": read, "cache_write_tokens": written},
                },
            }
        else:
            if data.get("error") or data.get("status") not in ("completed", "incomplete"):
                raise ExecutionFailure("provider", "Responses API returned a failed request")
            result = data
        used = usage.get("completion_tokens", usage.get("output_tokens"))
        if used is not None:
            self.charge(used - cap)
        return result


def create_model(selection: ModelSelection) -> Model:
    opts = dict(max_retries=3, timeout=selection.settings.timeout_seconds)
    if selection.runtime == "anthropic":
        return Model(
            selection,
            anthropic.AsyncAnthropic(max_retries=3, timeout=selection.settings.timeout_seconds),
        )
    if selection.runtime == "openai" and selection.settings.top_k is not None:
        raise ValueError("OpenAI does not support settings.top_k")
    kwargs: dict[str, Any] = {}
    if selection.runtime == "vllm":
        kwargs.update(
            base_url=selection.base_url, api_key=VLLMSettings().api_key.get_secret_value()
        )
    if selection.runtime == "openrouter":
        router = OpenRouterSettings()
        kwargs.update(
            base_url=router.base_url,
            api_key=router.api_key.get_secret_value(),
            default_headers={"X-Title": "MAM-Bench"},
        )
    return Model(selection, openai.AsyncOpenAI(**kwargs, **opts))

"""One resolved model per run. Freehand owns provider I/O, retries and history."""

import asyncio
import json
import os
import random
from contextlib import suppress
from pathlib import Path
from threading import Lock
from typing import Any

from freehand.runtime import providers
from freehand.runtime.agent import Agent, ModelError
from pydantic import BaseModel, ConfigDict, Field

from mam_bench.artifacts import ArtifactWriter
from mam_bench.diagnostics import ExecutionFailure
from mam_bench.model_setup import ResolvedModelSetup
from mam_bench.qualification import FallbackLedger
from mam_bench.telemetry import current_meter


class Model:
    def __init__(self, setup: ResolvedModelSetup, writer: ArtifactWriter | None = None) -> None:
        self.benchmark = setup.selection.benchmark
        self.setup = setup
        self.ledger = writer
        self.spent = 0
        self.lock = Lock()
        if setup.router:
            self.provider = RouterChat()
            self.key = setup.router.api_key.get_secret_value()
        else:
            self.provider = providers.get(setup.config["provider"])
            self.key = os.environ.get(self.provider.api_key_env)
        if not self.key:
            raise ValueError(f"Set {self.provider.api_key_env} before starting the benchmark")
        if writer and (path := writer.directory / "budget.jsonl").exists():
            with path.open() as stream:
                self.spent = sum(json.loads(line)["tokens"] for line in stream)

    def charge(self, tokens: int) -> None:
        # Freehand sends concurrently in the cohort's worker threads.
        with self.lock:
            if tokens > 0 and self.spent + tokens > self.benchmark.run_output_tokens:
                raise ExecutionFailure("budget", "Run output token allowance exhausted")
            if self.ledger:
                self.ledger.append("budget.jsonl", {"tokens": tokens})
            self.spent += tokens

    async def probe(self, directory: Path) -> None:
        agent = Probe(self, directory)
        agent.prompt = "Reply with OK."
        agent.items = [self.provider.user([{"type": "input_text", "text": agent.prompt}])]
        if extra := agent.cfg.get("request_extra"):
            agent.cfg["request_extra"] = {k: v for k, v in extra.items() if k != "tool_choice"}
        try:
            await asyncio.to_thread(agent.call_model)
        except asyncio.CancelledError:
            agent.cancel()
            raise
        except ExecutionFailure as exc:
            if exc.kind != "provider":
                raise
            raise ExecutionFailure(
                "provider_probe", f"Provider refused the startup request: {exc}"
            ) from exc


class CaseRuntime(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    model: Model
    writer: ArtifactWriter
    fallbacks: FallbackLedger | None = None
    event_lock: Lock = Field(default_factory=Lock, repr=False, exclude=True)


class RouterChat(providers.Chat):
    """Translate OpenRouter errors for Freehand's existing retry policy."""

    def send(self, agent: object, token: str | None, kind: str) -> dict[str, Any]:
        try:
            return super().send(agent, token, kind)
        except providers.HTTPStatusError as exc:
            if exc.status != 429 or exc.retry_after is not None:
                raise
            # OpenRouter's numeric 429 hides the upstream overload from Freehand.
            # Stagger the cohort without changing the provider or retry limit.
            with suppress(json.JSONDecodeError):
                match json.loads(exc.body):
                    case {"error": {"metadata": {"provider_error_code": "engine_overloaded"}}}:
                        exc.retry_after = random.randint(12, 23)
            raise

    def from_json(self, data: dict[str, Any]) -> dict[str, Any]:
        choice = providers.check_json_reply(
            data["choices"][0], lambda c: c["finish_reason"] != "error"
        )
        result = super().from_json(data)
        result["finish_reason"] = choice["finish_reason"]
        if (data.get("usage") or {}).get("completion_tokens") is None:
            result["usage"].pop("output_tokens", None)
        return result


class RunAgent(Agent):
    def __init__(self, model: Model, root: Path) -> None:
        super().__init__(root)
        self.model = model
        self.provider = model.provider
        self.cfg.update(model.setup.config)
        self.cfg.update(max_turns=None, max_cost_usd=None, unbounded_connection_retries=False)
        self.log_to_stderr = False
        self.user = "sandbox user"

    def credentials(self, force_refresh: bool = False) -> tuple[str | None, str]:
        return self.model.key, "api_key"

    def sending(
        self, body: dict[str, Any], key: str, cache_points: list[int] | None = None
    ) -> None:
        self._check_cancel()
        setup = self.model.setup
        # The endpoint's advertised token field takes precedence over model-name heuristics.
        if parameter := setup.metadata.get("completion_token_parameter"):
            for name in ("max_completion_tokens", "max_tokens"):
                if name in body and name != parameter:
                    body[str(parameter)] = body.pop(name)
                    break
        self.reserved = (
            body.get("max_tokens")
            or body.get("max_output_tokens")
            or body.get("max_completion_tokens")
            or setup.output_ceiling
        )
        self.model.charge(self.reserved)
        self.record("request", body=body)

    def call_model(self) -> dict[str, Any]:
        try:
            result = super().call_model()
        except (ModelError, providers.StreamInterrupted) as exc:
            raise ExecutionFailure("provider", str(exc)) from exc
        usage = result.get("usage") or {}
        if (used := usage.get("output_tokens")) is not None:
            self.model.charge(used - self.reserved)
        self.record("response", body=result)
        if meter := current_meter.get():
            counter = meter.create_counter("gen_ai.client.token.usage")
            for name in ("input_tokens", "output_tokens"):
                counter.add(usage.get(name) or 0, {"type": name})
        return result

    def record(self, kind: str, **fields: object) -> None:
        raise NotImplementedError


class Probe(RunAgent):
    @property
    def tools(self) -> list[dict[str, Any]]:
        return []

    def record(self, kind: str, **fields: object) -> None:
        if self.model.ledger:
            self.model.ledger.append("probe.jsonl", {"kind": kind, **fields})

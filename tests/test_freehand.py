import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2 as httpx
from anthropic import AsyncAnthropic
from freehand.runtime.agent import Agent
from openai import AsyncOpenAI

from mam_bench.artifacts import ArtifactWriter
from mam_bench.config import AgentSettings, ModelSelection
from mam_bench.diagnostics import ExecutionFailure
from mam_bench.model_setup import probe_request, resolve_model_setup
from mam_bench.runtime import Model, create_model


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    @patch.dict(os.environ, OPENROUTER_API_KEY="offline")
    async def test_freehand_request_has_only_bash_and_preserves_pinned_route(self) -> None:
        model = create_model(
            ModelSelection(
                runtime="openrouter",
                model="vendor/m",
                provider="route",
                settings=AgentSettings(reasoning_effort="high", max_completion_tokens=512),
            )
        )
        self.addAsyncCleanup(model.client.close)
        with tempfile.TemporaryDirectory() as root:
            agent = Agent(Path(root))
            model.configure(agent, 8192)
            request = model.body(agent)
            self.assertEqual([t["function"]["name"] for t in request["tools"]], ["bash"])
            self.assertEqual(
                request["provider"],
                dict(only=["route"], allow_fallbacks=False, require_parameters=True),
            )
            self.assertEqual(request["reasoning"], {"effort": "high"})
            self.assertEqual(request["max_tokens"], 512)

    async def test_provider_requests_and_usage_at_http_boundary(self) -> None:
        for runtime, name, path in [
            ("openai", "gpt-4.1-mini", "/v1/responses"),
            ("anthropic", "claude-sonnet-4-5", "/v1/messages"),
            ("vllm", "Qwen3.8-27B", "/v1/chat/completions"),
            ("openrouter", "vendor/m", "/v1/chat/completions"),
        ]:
            with self.subTest(runtime=runtime), tempfile.TemporaryDirectory() as root:
                requests = []

                def respond(request: httpx.Request, requests: list = requests) -> httpx.Response:
                    requests.append(request)
                    return httpx.Response(
                        200,
                        json={
                            "usage": {
                                "input_tokens": 12,
                                "output_tokens": 4,
                                "prompt_tokens": 12,
                                "completion_tokens": 4,
                                "cost": 0.03,
                            },
                            "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                            "content": [{"type": "text", "text": "OK"}],
                            "stop_reason": "end_turn",
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": "OK"}],
                                }
                            ],
                        },
                    )

                selection = ModelSelection.model_validate(
                    {
                        "runtime": runtime,
                        "model": name,
                        "settings": {
                            "max_completion_tokens": 16,
                            "run_output_tokens": 18,
                            "reasoning_effort": "none",
                        }
                        if runtime == "vllm"
                        else {"max_completion_tokens": 16, "run_output_tokens": 18},
                        **({"provider": "vendor"} if runtime == "openrouter" else {}),
                        **({"base_url": "https://unit.test/v1"} if runtime == "vllm" else {}),
                    }
                )
                client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
                sdk = (
                    AsyncAnthropic(
                        api_key="offline", http_client=client, base_url="https://unit.test"
                    )
                    if runtime == "anthropic"
                    else AsyncOpenAI(
                        api_key="offline", http_client=client, base_url="https://unit.test/v1"
                    )
                )
                async with sdk:
                    model = Model(selection, sdk)
                    ledger = ArtifactWriter(Path(root) / "run")
                    model.track(ledger)
                    agent = Agent(Path(root))
                    model.configure(agent, 16384)
                    agent.prompt = "Test"
                    agent.items = [model.provider.user([{"type": "input_text", "text": "Go"}])]
                    body = model.body(agent)
                    result = await model.request(body)
                    self.assertEqual(requests[0].url.path, path)
                    self.assertEqual(result["usage"]["output_tokens"], 4)
                    self.assertEqual(model.provider.digest(result)[2], "OK")
                    if runtime == "vllm":
                        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
                    resumed = Model(selection, sdk)
                    resumed.track(ledger)
                    with self.assertRaises(ExecutionFailure) as failure:
                        await resumed.request(body)
                    self.assertEqual(failure.exception.kind, "budget")
                    self.assertEqual(len(requests), 1)

    async def test_rejected_probe_is_infrastructure_failure(self) -> None:
        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": {"message": "unsupported effort"}})

        selected = ModelSelection(runtime="openai", model="gpt-4.1-mini")
        setup = await resolve_model_setup(selected)
        async with AsyncOpenAI(
            api_key="offline", http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
        ) as client:
            with self.assertRaises(ExecutionFailure) as failed:
                await probe_request(Model(setup.selection, client), setup.selection.settings)
            self.assertEqual(failed.exception.kind, "provider_probe")
            self.assertIn("unsupported effort", str(failed.exception))

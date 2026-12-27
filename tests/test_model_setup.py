"""Serving preflight through real discovery responses, without inference calls."""

import json
import logging
import os
import unittest
from unittest.mock import patch

import httpx2 as httpx
from openai import AsyncOpenAI
from pydantic import ValidationError

from mam_bench.config import FreehandSettings, ModelSelection
from mam_bench.model_setup import ResolvedModelSetup, resolve_model_setup

PARAMETERS = ["tools", "tool_choice", "max_tokens", "temperature", "top_p", "top_k", "reasoning"]


def endpoint(**updates: object) -> dict[str, object]:
    return {
        "tag": "provider",
        "provider_name": "Provider",
        "status": 0,
        "context_length": 128000,
        "max_completion_tokens": 32000,
        "supported_parameters": PARAMETERS,
        "supports_tool_choice": {"auto": True, "required": True},
        **updates,
    }


def router(**settings: object) -> ModelSelection:
    return ModelSelection(
        runtime="openrouter",
        model="vendor/model",
        provider="provider",
        freehand=FreehandSettings.model_validate(settings),
    )


@patch.dict(
    os.environ,
    {"OPENROUTER_API_KEY": "offline-test-key", "UNUSED_OFFLINE_TEST_KEY": "offline-test-key"},
)
class ModelSetupTests(unittest.IsolatedAsyncioTestCase):
    async def discover(
        self, selected: ModelSelection, payload: object, catalog: list[object] | None = None
    ) -> ResolvedModelSetup:
        # Exercise SDK HTTP serialization and application response parsing.
        def respond(request: httpx.Request) -> httpx.Response:
            if selected.runtime == "openrouter" and request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": catalog or []})
            expected = "/v1/models/vendor/model/endpoints"
            self.assertEqual((request.method, request.url.path), ("GET", expected))
            return httpx.Response(200, json=payload)

        async with AsyncOpenAI(
            api_key="offline-test-key",
            base_url="https://provider.example.test/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as client:
            with patch("mam_bench.model_setup.AsyncOpenAI", return_value=client):
                return await resolve_model_setup(selected)

    async def test_router_selects_regional_limits_without_changing_requested_defaults(self) -> None:
        selected = router()
        original = selected.model_dump()
        setup = await self.discover(
            selected,
            {
                "data": {
                    "endpoints": [
                        endpoint(),
                        endpoint(
                            tag="provider/region", context_length=64000, max_prompt_tokens=48000
                        ),
                        endpoint(tag="other", provider_name="Other", context_length=1000),
                    ]
                }
            },
        )
        self.assertEqual(setup.context_window_tokens, 48000)
        self.assertEqual(setup.metadata["context_length"], 64000)
        self.assertEqual(setup.config["reasoning_effort"], "high")
        self.assertIsNone(setup.config["max_output_tokens"])
        self.assertEqual(selected.model_dump(), original)
        self.assertEqual(setup.output_ceiling, 32000)
        json.dumps(setup.metadata)

    async def test_router_checks_output_limits_separately_from_prompt_limits(self) -> None:
        selected = router(max_output_tokens=8000, request_extra={"temperature": 0.5})
        setup = await self.discover(
            selected,
            {
                "data": {
                    "endpoints": [endpoint(max_prompt_tokens=4000, max_completion_tokens=16000)]
                }
            },
        )
        self.assertEqual(setup.context_window_tokens, 4000)
        self.assertEqual(setup.config["max_output_tokens"], 8000)
        self.assertEqual(setup.config["request_extra"]["temperature"], 0.5)

    async def test_router_uses_known_capabilities_and_leaves_unknown_requests_unchanged(
        self,
    ) -> None:
        selected = router(request_extra={"temperature": 0.5}, max_output_tokens=1000)
        for facts in (
            [endpoint(supported_parameters=None, max_completion_tokens=None)],
            [endpoint(), endpoint(tag="provider/region", supported_parameters=None)],
        ):
            with self.subTest(endpoints=facts):
                setup = await self.discover(selected, {"data": {"endpoints": facts}})
                self.assertEqual(setup.selection.freehand, selected.freehand)
                self.assertFalse(setup.metadata["parameter_metadata_complete"])
        self.assertIsNone(
            (
                await self.discover(
                    selected, {"data": {"endpoints": [endpoint(supported_parameters=None)]}}
                )
            ).metadata["supported_parameters"]
        )
        for cap, expected in ((None, None), (1000, 1000)):
            with self.subTest(completion_cap=cap):
                setup = await self.discover(
                    router(max_output_tokens=cap),
                    {
                        "data": {
                            "endpoints": [
                                endpoint(
                                    supported_parameters=[
                                        "tools",
                                        "tool_choice",
                                        "max_completion_tokens",
                                    ]
                                )
                            ]
                        }
                    },
                )
                self.assertEqual(
                    setup.metadata["completion_token_parameter"], "max_completion_tokens"
                )
                self.assertEqual(setup.config["max_output_tokens"], expected)
        for requested in (None, "auto"):
            with self.subTest(tool_choice=requested):
                setup = await self.discover(
                    router(request_extra={"tool_choice": requested}),
                    {
                        "data": {
                            "endpoints": [
                                endpoint(supports_tool_choice={"auto": True, "required": False})
                            ]
                        }
                    },
                )
                self.assertEqual(setup.config["request_extra"].get("tool_choice"), requested)
                self.assertFalse(setup.metadata["required_tool_choice_supported"])
        setup = await self.discover(
            router(request_extra={"tool_choice": "required"}),
            {"data": {"endpoints": [endpoint(supports_tool_choice=None)]}},
        )
        self.assertIsNone(setup.metadata["required_tool_choice_supported"])

    async def test_router_normalizes_a_display_name_for_provider_routing(self) -> None:
        selected = router().model_copy(update={"provider": "Provider Display"})
        setup = await self.discover(
            selected,
            {
                "data": {
                    "endpoints": [endpoint(tag="provider-slug", provider_name="Provider Display")]
                }
            },
        )
        self.assertEqual(setup.selection.provider, "provider-slug")
        self.assertEqual(selected.provider, "Provider Display")

    async def test_router_preflight_rejects_unusable_or_incompatible_serving_facts(self) -> None:
        scenarios = [
            ("missing context", [endpoint(context_length=None)], router(), "context"),
            (
                "wrong provider",
                [endpoint(tag="other", provider_name="Other")],
                router(),
                "active endpoints",
            ),
            ("unavailable", [endpoint(status=-1)], router(), "active endpoints"),
            ("no tools", [endpoint(supported_parameters=["max_tokens"])], router(), "tools"),
            (
                "no tool choice",
                [endpoint(supported_parameters=["tools", "max_tokens"])],
                router(),
                "tool_choice",
            ),
            (
                "action too large",
                [endpoint(context_length=16000, max_completion_tokens=2000)],
                router(max_output_tokens=3000),
                "limit",
            ),
            (
                "unknown sampling",
                [endpoint(supported_parameters=["tools", "tool_choice", "max_tokens"])],
                router(request_extra={"top_k": 10}),
                "top_k",
            ),
            (
                "required unsupported",
                [endpoint(supports_tool_choice={"auto": True, "required": False})],
                router(request_extra={"tool_choice": "required"}),
                "tool_choice",
            ),
            (
                "auto unsupported",
                [endpoint(supports_tool_choice={"auto": False, "required": True})],
                router(request_extra={"tool_choice": "auto"}),
                "tool_choice",
            ),
            (
                "no usable mode",
                [endpoint(supports_tool_choice={"auto": False, "required": False})],
                router(),
                "tool_choice",
            ),
        ]
        for settings in ({}, {"max_output_tokens": 1000}):
            scenarios.append(
                (
                    f"missing completion parameter {settings}",
                    [endpoint(supported_parameters=["tools", "tool_choice"])],
                    router(**settings),
                    "completion",
                )
            )
        for name, endpoints, selected, error in scenarios:
            with self.subTest(scenario=name), self.assertRaisesRegex(ValueError, error):
                await self.discover(selected, {"data": {"endpoints": endpoints}})
        with self.assertRaises(ValidationError):
            await self.discover(router(), {"data": {"endpoints": [{"tag": "provider"}]}})

    async def test_router_forwards_explicit_settings_and_records_advertised_efforts(self) -> None:
        # Endpoint metadata no longer vetoes values; the provider decides at request time.
        terse = endpoint()
        reasoning = {"supported_efforts": ["max", "high", "low", "none"], "default_effort": "high"}
        catalog: list[object] = [{"id": "vendor/model", "reasoning": reasoning}]
        for effort, warned in (("max", False), ("xhigh", True)):
            with self.subTest(effort=effort), self.assertLogs("mam_bench", "INFO") as logs:
                logging.getLogger("mam_bench").info("sentinel")
                setup = await self.discover(
                    router(reasoning_effort=effort),
                    {"data": {"endpoints": [terse]}},
                    catalog,
                )
                self.assertEqual(setup.selection.freehand.reasoning_effort, effort)
                self.assertEqual(setup.metadata["advertised_reasoning"], reasoning)
                self.assertEqual(
                    any("reasoning_effort.unadvertised" in line for line in logs.output), warned
                )
        setup = await self.discover(router(), {"data": {"endpoints": [endpoint()]}})
        self.assertIsNone(setup.metadata["advertised_reasoning"])

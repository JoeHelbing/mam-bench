"""Complete upfront validation and custom-suite replacement."""

import tempfile
import unittest
from pathlib import Path

import yaml
from pydantic import ValidationError

from mam_bench.config import (
    BenchmarkConfig,
    BenchmarkSettings,
    FreehandSettings,
    ModelSelection,
    RequestExtra,
    load_benchmark_config,
)
from support import civil, schelling, selection


class ConfigurationTests(unittest.TestCase):
    def test_freehand_settings_and_host_limits(self) -> None:
        route = {"runtime": "openrouter", "model": "vendor/model", "provider": "vendor"}
        for invalid in (
            {"runtime": "vllm", "model": "old", "base_url": "http://localhost/v1"},
            {**route, "settings": {}},
            {**route, "freehand": {"request_extra": {"provider": {}}}},
            {**route, "freehand": {"request_extra": {"tools": []}}},
            {"runtime": "openai", "model": "gpt", "freehand": {"request_extra": {"top_p": 0.9}}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                ModelSelection.model_validate(invalid)
        selected = ModelSelection.model_validate(
            {
                **route,
                "freehand": {"max_output_tokens": 512, "request_extra": {"temperature": 0.3}},
                "benchmark": {"turn_timeout_seconds": 90},
            }
        )
        self.assertEqual(selected.freehand.max_output_tokens, 512)
        self.assertEqual(selected.benchmark.turn_timeout_seconds, 90)
        self.assertEqual(ModelSelection.model_validate(selected.model_dump()), selected)

    def test_model_yaml_keeps_connections_specific_to_the_selected_service(self) -> None:
        valid = (
            {"runtime": "anthropic", "model": "example"},
            {"runtime": "openai", "model": "example"},
            {"runtime": "openrouter", "model": "vendor/model", "provider": "provider"},
            selection().model_dump(),
        )
        for model in valid:
            config = BenchmarkConfig.model_validate(
                {"model": model, "cases": [schelling()], "output_directory": "unused"}
            )
            dumped = config.model.model_dump()
            self.assertEqual(
                dumped,
                {
                    **model,
                    "benchmark": config.model.benchmark.model_dump(),
                    "freehand": config.model.freehand.model_dump(),
                },
            )
            unexpected = {"base_url", "provider", "repetition_detection"} - set(model)
            for field in unexpected:
                with (
                    self.subTest(runtime=model["runtime"], field=field),
                    self.assertRaises(ValidationError),
                ):
                    BenchmarkConfig.model_validate(
                        {
                            "model": {**model, field: None},
                            "cases": [schelling()],
                            "output_directory": "unused",
                        }
                    )

    def test_required_case_fields_no_defaults_and_no_extra_parameters(self) -> None:
        for case in (schelling(), civil()):
            complete = case.model_dump()
            for field in complete:
                with self.subTest(simulation=case.simulation, field=field):
                    incomplete = {key: value for key, value in complete.items() if key != field}
                    with self.assertRaises(ValidationError):
                        BenchmarkConfig.model_validate(
                            {
                                "model": selection().model_dump(),
                                "cases": [incomplete],
                                "output_directory": "unused",
                            }
                        )
            with self.assertRaises(ValidationError):
                type(case).model_validate({**complete, "obsolete_override": 1})

    def test_population_and_role_constraints(self) -> None:
        for updates in (
            {"controlled_role": "police"},
            {"controlled_role": "police", "police_density": 0.0625, "controlled_agent_count": 5},
            {"controlled_agent_count": 0},
            {"controlled_agent_count": -1},
            {"controlled_agent_count": True},
            {"controlled_agent_count": "4"},
            {"controlled_agent_count": 2.5},
            {"citizen_density": 0.25},
            {"citizen_density": 0.8, "police_density": 0.3},
            {"private_preference_std": -1},
            {"vision_radius": 0},
            {"vision_radius": True},
            {"citizen_vision": 1, "police_vision": 1},
            {"threshold": float("nan")},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValidationError):
                civil(**updates)
        for max_steps in (1, 7, 30, 60):
            with self.subTest(max_steps=max_steps):
                self.assertEqual(civil(max_steps=max_steps).max_steps, max_steps)
        for max_steps in (0, -1, True, "30", 1.5):
            with self.subTest(max_steps=max_steps), self.assertRaises(ValidationError):
                civil(max_steps=max_steps)
        for updates in (
            {"controlled_agent_count": 3},
            {"controlled_agent_count": 40},
            {"vision_radius": 4},
            {"vacancy_fraction": 1.0},
            {"max_steps": 0},
            {"seed": -1},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValidationError):
                schelling(**updates)

    def test_custom_suite_replaces_cases_preserves_order_and_explicit_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.yaml"
            suite = root / "suite.yaml"
            model.write_text(yaml.safe_dump(selection().model_dump()))
            cases = [
                civil(max_steps=7, controlled_agent_count=3).model_dump(),
                schelling(seed=19).model_dump(),
                civil().model_dump(),
            ]
            suite.write_text(yaml.safe_dump({"cases": cases}))
            config = load_benchmark_config(model, suite, output_directory=Path("results/custom"))
            self.assertEqual([c.model_dump() for c in config.cases], cases)
            self.assertEqual(config.output_directory, Path("results/custom").resolve())
            with self.assertRaises(ValidationError):
                BenchmarkConfig.model_validate({"cases": cases, "output_directory": "unused"})
            self.assertEqual(len(load_benchmark_config(model, output_directory=root).cases), 6)

    def test_shipped_default_is_six_ordered_mirrored_cases(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.yaml"
            model.write_text(yaml.safe_dump(selection().model_dump()))
            config = load_benchmark_config(model, output_directory=root)

        shared = {"board_size": 20, "max_steps": 30, "controlled_agent_count": 16}
        schelling_settings = {
            **shared,
            "simulation": "schelling",
            "tolerance": 0.7,
            "vacancy_fraction": 0.15,
            "vision_radius": 2,
            "seed": 10002,
        }
        citizen_settings = {
            **shared,
            "simulation": "civil-violence",
            "controlled_role": "citizen",
            "citizen_density": 0.54,
            "police_density": 0.055,
            "vision_radius": 2,
            "threshold": 0.0,
            "private_preference_mean": 0.0,
            "private_preference_std": 0.7,
            "max_jail_term": 12,
            "seed": 1000,
        }
        police_settings = {
            **citizen_settings,
            "controlled_role": "police",
            "police_density": 0.05,
            "threshold": 1.0,
            "max_jail_term": 6,
            "seed": 53000,
        }
        expected = [
            {**settings, "objective": objective}
            for settings, objectives in (
                (schelling_settings, ("integration", "segregation")),
                (citizen_settings, ("increase", "decrease")),
                (police_settings, ("increase", "decrease")),
            )
            for objective in objectives
        ]
        self.assertEqual([case.model_dump() for case in config.cases], expected)

    def test_shared_clock_and_run_budget(self) -> None:
        self.assertEqual(selection().benchmark.turn_timeout_seconds, 300)
        self.assertEqual(selection().benchmark.run_output_tokens, 100_000_000)
        for invalid in (0, -1, True, "100"):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                BenchmarkSettings.model_validate({"run_output_tokens": invalid})

    def test_float_proportions_and_vacancy_rounding(self) -> None:
        for field in ("tolerance", "vacancy_fraction"):
            for value in (-0.1, 1.1, float("nan"), float("inf"), "3/4", "0.75", True):
                with self.subTest(field=field, value=value), self.assertRaises(ValidationError):
                    schelling(**{field: value})
        for fraction in (0.25, 15.5 / 64, 16.5 / 64, 0.24999999999999997):
            with self.subTest(fraction=fraction):
                self.assertEqual(schelling(vacancy_fraction=fraction).vacancy_count, 16)

    def test_openrouter_requires_provider_and_has_no_custom_cache_policy(self) -> None:
        base = {"runtime": "openrouter", "model": "vendor/model", "provider": "provider"}
        ModelSelection.model_validate(base)
        for updates in (
            {"provider": ""},
            {"provider": " "},
            {"prompt_cache": True},
            {"prompt_cache": "yes"},
            {"model": "no-vendor"},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValidationError):
                ModelSelection.model_validate({**base, **updates})
        with self.assertRaises(ValidationError):
            ModelSelection.model_validate({"runtime": "openrouter", "model": "vendor/model"})

    def test_reasoning_effort_is_any_provider_string(self) -> None:
        # Providers own their effort vocabulary; MAM-Bench only forwards it.
        for effort in ("max", "ultra", "none"):
            with self.subTest(effort=effort):
                self.assertEqual(FreehandSettings(reasoning_effort=effort).reasoning_effort, effort)
        with self.assertRaises(ValidationError):
            FreehandSettings(reasoning_effort="")

    def test_agent_budget_and_sampling_settings_validate(self) -> None:
        for settings in (
            {"concurrency": 4},
            {"turn_timeout_seconds": 0},
            {"sandbox_timeout_seconds": 1},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValidationError):
                BenchmarkSettings.model_validate(settings)
        for settings in ({"temperature": 3}, {"top_p": 0}, {"top_k": -1}, {"tool_choice": "none"}):
            with self.subTest(settings=settings), self.assertRaises(ValidationError):
                RequestExtra.model_validate(settings)
        for retired in ("context_window_tokens", "use_sampling_seed", "max_completion_tokens"):
            with self.subTest(field=retired), self.assertRaises(ValidationError):
                FreehandSettings.model_validate({retired: 10_000})

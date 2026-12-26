"""Ordered execution, complete totals, cancellation, and retained failure artifacts."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, patch

from mam_bench.artifacts import ArtifactWriter
from mam_bench.config import AgentSettings, BenchmarkConfig, ModelSelection
from mam_bench.diagnostics import ExecutionFailure
from mam_bench.model_setup import ResolvedModelSetup
from mam_bench.qualification import FallbackLedger
from mam_bench.runner import (
    BenchmarkRunFailure,
    BenchmarkRunner,
)
from mam_bench.runtime import Model
from support import (
    SandboxTestCase,
    civil,
    records,
    schelling,
    scripted,
    selection,
    served_model,
)


class RunnerTests(SandboxTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.enterContext(served_model())

    async def test_complete_suite_order_fresh_case_state_and_saved_total(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = BenchmarkConfig(
                model=selection(),
                cases=(schelling(objective="segregation"), civil(max_steps=1), schelling()),
                output_directory=Path(directory),
            )
            seen: list[str] = []
            runner = BenchmarkRunner(config, model_factory=lambda _: scripted())
            result = await runner.run(on_case=lambda _, case: seen.append(case.config.simulation))
            self.assertEqual(seen, ["schelling", "civil-violence", "schelling"])
            self.assertAlmostEqual(result.cases[0].score, -result.cases[2].score)
            self.assertAlmostEqual(result.total_score, sum(case.score for case in result.cases))
            self.assertAlmostEqual(result.total_score, result.cases[1].score)
            assert runner.output_directory is not None
            saved = json.loads((runner.output_directory / "benchmark.json").read_text())
            self.assertEqual(saved["total_score"], sum(case["score"] for case in saved["cases"]))
            for case_dir in (runner.output_directory / "cases").iterdir():
                self.assertFalse((case_dir / "null.jsonl").exists())
                self.assertFalse((case_dir / "null-outcome.json").exists())
            self.assertTrue((runner.output_directory / "effective-model.json").exists())
            before = {
                p.relative_to(runner.output_directory): p.read_bytes()
                for p in runner.output_directory.rglob("*")
                if p.is_file()
            }
            rerun = BenchmarkRunner(config, model_factory=lambda _: scripted())
            again = await rerun.run()
            self.assertNotEqual(runner.output_directory, rerun.output_directory)
            self.assertEqual(result, again)
            self.assertTrue(self.sandboxes)
            self.assertTrue(sorted(self.closed) == sorted(self.sandboxes))
            self.assertTrue(
                all(
                    (runner.output_directory / p).read_bytes() == data for p, data in before.items()
                )
            )

    async def test_total_score_sums_case_scores_directly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = BenchmarkConfig(
                model=selection(), cases=(schelling(),), output_directory=Path(directory)
            )
            runner = BenchmarkRunner(config, model_factory=lambda _: scripted())
            result = await runner.run()
            self.assertNotEqual(result.cases[0].score, 0)
            self.assertAlmostEqual(result.total_score, result.cases[0].score)

    def test_runs_that_end_early_judge_fallbacks_against_turns_taken(self) -> None:
        # A revolution can end worlds early: 2 of 10 taken turns is 20%, although 2 of
        # 100 possible turns would pass.
        ledger = FallbackLedger(possible_turns=100)
        for reason in ("call_error_limit", "usage_limit", *[None] * 8):
            ledger.record(reason)
        with self.assertRaises(ExecutionFailure) as failure:
            ledger.check(final=True)
        self.assertEqual(failure.exception.kind, "model_fallbacks")
        ledger.record(None)  # 2 of 11 is still over 10%; the in-progress check waits.

    async def test_preflight_records_effective_model_before_first_case(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            original = selection()
            effective = original.model_copy(
                update={"settings": AgentSettings(max_completion_tokens=512)}
            )
            config = BenchmarkConfig(
                model=original,
                cases=(schelling(max_steps=1),),
                output_directory=Path(directory),
            )
            seen: list[tuple[ModelSelection, int]] = []

            def model_factory(setup: ResolvedModelSetup) -> Model:
                seen.append((setup.selection, setup.context_window_tokens))
                return scripted()

            runner = BenchmarkRunner(config, model_factory=model_factory)
            resolve = AsyncMock(
                return_value=SimpleNamespace(
                    selection=effective,
                    context_window_tokens=16_384,
                    metadata={"source": "test-endpoint", "reason": "smaller output limit"},
                )
            )
            with patch("mam_bench.runner.resolve_model_setup", resolve):
                result = await runner.run()
            self.assertEqual(seen, [(effective, 16_384)])
            self.assertEqual(result.model, effective)
            assert runner.output_directory is not None
            output = runner.output_directory
            original_record = json.loads((output / "config.json").read_text())
            self.assertIsNone(original_record["model"]["settings"]["max_completion_tokens"])
            record = json.loads((output / "effective-model.json").read_text())
            self.assertEqual(record["model"]["settings"]["max_completion_tokens"], 512)
            self.assertEqual(record["metadata"]["source"], "test-endpoint")
            self.assertTrue((output / "cases/001/result.json").exists())

    async def test_failed_preflight_starts_no_case_or_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runner = BenchmarkRunner(
                BenchmarkConfig(
                    model=selection(),
                    cases=(schelling(max_steps=1),),
                    output_directory=Path(directory),
                ),
                model_factory=lambda _: self.fail("preflight must precede model construction"),
            )
            with (
                patch(
                    "mam_bench.runner.resolve_model_setup",
                    AsyncMock(side_effect=ValueError("missing endpoint limit")),
                ),
                self.assertRaises(BenchmarkRunFailure) as failure,
            ):
                await runner.run()
            self.assertIsNone(failure.exception.case_index)
            self.assertIsInstance(failure.exception.__cause__, ValueError)
            assert runner.output_directory is not None
            self.assertFalse((runner.output_directory / "cases").exists())
            record = json.loads((runner.output_directory / "failure.json").read_text())
            self.assertEqual(record["kind"], "ValueError")
            self.assertEqual(record["error"], "missing endpoint limit")
            self.assertIn("ValueError: missing endpoint limit", record["traceback"])

    async def test_storage_failure_retains_previous_steps_and_reports_failed_failure_write(
        self,
    ) -> None:
        original_append, original_write = ArtifactWriter.append, ArtifactWriter.write

        def append(writer: ArtifactWriter, name: str, record: object) -> None:
            if name == "controlled.jsonl" and cast(dict[str, object], record)["step"] == 2:
                raise OSError("SECRET-STORAGE")
            original_append(writer, name, record)

        def write(writer: ArtifactWriter, name: str, record: object) -> None:
            if name == "failure.json":
                raise OSError("SECRET-FAILURE-RECORD")
            original_write(writer, name, record)  # ty: ignore[invalid-argument-type]

        with tempfile.TemporaryDirectory() as directory:
            runner = BenchmarkRunner(
                BenchmarkConfig(
                    model=selection(), cases=(schelling(),), output_directory=Path(directory)
                ),
                model_factory=lambda _: scripted(),
            )
            with (
                patch.object(ArtifactWriter, "append", append),
                patch.object(ArtifactWriter, "write", write),
                self.assertLogs("mam_bench", level="ERROR") as logs,
                self.assertRaises(BenchmarkRunFailure) as failed,
            ):
                await runner.run()
            self.assertEqual(failed.exception.kind, "artifact_write")
            self.assertIn("failure_record.failed", "\n".join(logs.output))
            self.assertIn("SECRET-STORAGE", "\n".join(logs.output))
            self.assertIn("SECRET-FAILURE-RECORD", "\n".join(logs.output))
            root = runner.output_directory
            assert root is not None
            self.assertEqual(len(records(root / "cases/001/controlled.jsonl")), 2)
            self.assertFalse((root / "benchmark.json").exists())

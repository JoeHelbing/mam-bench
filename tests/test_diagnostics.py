import os
from unittest.mock import patch

from mam_bench.diagnostics import configure_logging
from support import SandboxTestCase


class DiagnosticsTests(SandboxTestCase):
    def test_environment_log_level_overrides_config(self) -> None:
        with patch("mam_bench.diagnostics.logging.getLogger") as get_logger:
            with patch.dict(os.environ, {}, clear=True):
                configure_logging("DEBUG")
            get_logger.return_value.setLevel.assert_called_with("DEBUG")
            with patch.dict(os.environ, {"MAM_BENCH_LOG_LEVEL": "warning"}):
                configure_logging("DEBUG")
            get_logger.return_value.setLevel.assert_called_with("WARNING")

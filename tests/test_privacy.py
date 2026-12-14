"""The project promises that it does not contact the internet."""

import subprocess
import sys

CHECK = """
import os
import {module}
assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
assert os.environ["HF_HUB_OFFLINE"] == "1"
"""


def test_main_and_app_turn_off_network_features() -> None:
    # A new Python process: here the variables may already be set by other tests.
    for module in ("main", "app"):
        subprocess.run([sys.executable, "-c", CHECK.format(module=module)], check=True)

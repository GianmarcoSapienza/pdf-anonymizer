"""Settings that must be active before any module of this package loads.

Python runs this file first whenever something is imported from src/, so
main.py, app.py and the scripts are all covered by this single line.
"""

import os

# ONNX Runtime (the engine behind the OCR) sends usage statistics to Microsoft
# by default. We saw the connection while testing. Its own function
# disable_telemetry_events() runs too late to prevent it: only this variable,
# set before the library loads, does.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

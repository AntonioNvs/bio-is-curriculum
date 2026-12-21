"""NI-label boundary tests, isolated because gates.py forbids torch imports."""

import subprocess
import sys
from pathlib import Path


ANALYSIS = Path(__file__).resolve().parents[2] / "analysis" / "paper"
CASES = r"""
import sys
sys.path.insert(0, sys.argv[1])
from gates import ni_label

D = 0.01
cases = [
    (-0.009, 0.025, "Yes"),       # lower CI bound meets the NI margin, even if wide
    (-0.049, -0.026, "No"),       # entire CI shows loss beyond the margin (Reuters-90)
    (-0.020, -0.005, "n.e."),     # CI crosses the NI threshold
    (-0.010, 0.020, "Yes"),       # equality at the NI boundary passes
    (-0.020, -0.010, "n.e."),     # touching, not below, the loss boundary
]
for lo, hi, expected in cases:
    got = ni_label(lo, hi, D)
    assert got == expected, (lo, hi, expected, got)
print("ok", len(cases))
"""


def test_ni_label_uses_both_ci_bounds():
    result = subprocess.run(
        [sys.executable, "-c", CASES, str(ANALYSIS)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("ok")

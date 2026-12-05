"""The pre-registered G-F2 decision rule (analysis/paper/gates.py::bracket_verdict).

The rule was fixed on 2026-12-05, before the short-budget runs, so its outcome on
every CI configuration is pinned here. gates.py refuses to load once torch is in
``sys.modules`` (other test modules import the package), so the cases run in a
fresh interpreter.
"""

import subprocess
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[2] / "analysis" / "paper"

CASES = r"""
import sys
sys.path.insert(0, sys.argv[1])
from gates import bracket_verdict

D = 0.01
def ci(lo, hi):
    return {"ci_low": lo, "ci_high": hi}

cases = [
    # (minus, plus, minus_exists, verdict, outcome substring)
    (ci(-0.006, -0.004), None, True, "FAIL", "cheaper and better"),
    (ci(-0.003, 0.004), None, True, "FAIL", "equivalent within delta"),
    (ci(0.002, 0.006), ci(-0.008, -0.002), True, "PASS", "by less than delta"),
    (ci(0.012, 0.020), ci(-0.008, -0.002), True, "PASS", "beats short training"),
    (ci(0.002, 0.006), ci(-0.020, -0.012), True, "INCONCLUSIVE", "frontier"),
    (ci(0.002, 0.006), None, True, "PENDING", "R+ not run"),
    (ci(-0.015, 0.005), ci(0.0, 0.01), True, "INCONCLUSIVE", "not established"),
    (None, ci(-0.020, -0.015), True, "INCONCLUSIVE", "loses to R+"),
    (None, ci(-0.005, 0.001), True, "PENDING", "R- not run"),
    (None, None, True, "PENDING", "not run"),
    (None, ci(-0.005, 0.001), False, "PASS", "no Raw@k is cheaper"),
    (None, ci(-0.020, -0.012), False, "INCONCLUSIVE", "cheaper than every"),
]
for minus, plus, exists, want, text in cases:
    got, outcome = bracket_verdict(minus, plus, D, minus_exists=exists)
    assert got == want, (minus, plus, exists, got, outcome)
    assert text in outcome, (minus, plus, exists, outcome)

# The margin note fires only when the whole win stays under delta.
assert "less than delta" not in bracket_verdict(ci(0.002, 0.012), ci(-0.005, 0.0), D)[1]
print("ok", len(cases))
"""


def test_bracket_verdict_cases():
    result = subprocess.run(
        [sys.executable, "-c", CASES, str(ANALYSIS)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("ok")

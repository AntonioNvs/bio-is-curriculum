"""Index and bootstrap plan coverage for review-2 follow-up controls."""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "analysis" / "paper"


def _run_script_check(code):
    return subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(PAPER_DIR)!r}); {code}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


def test_new_y3_arms_are_expected_only_after_package_c_lands():
    _run_script_check(
        "import build_index as b; "
        "base=b.expected_cells(set()); "
        "assert not any(c[0]=='Y3' and c[2] in {'sel_random_fixed','sel_q100'} for c in base); "
        "obs={('Y3','yelp_2013','sel_random_fixed',0)}; expected=b.expected_cells(obs); "
        "assert all(('Y3',d,'sel_random_fixed',f) in expected for d in ('yelp_2013','dblp') for f in range(5)); "
        "assert all(('Y3',d,'sel_q100',f) in expected for d in ('books','reuters90') for f in range(5))"
    )


def test_new_diagnostic_comparisons_are_added_only_when_complete():
    _run_script_check(
        "import stats_bootstrap as s; "
        "a={('Y3','yelp_2013','sel_random_fixed'),('Y1','yelp_2013','is_cl'),"
        "('Y3','dblp','sel_random_fixed'),('Y1','dblp','is_cl'),"
        "('Y3','books','sel_q100'),('Y3','books','sel_composite'),('Y1','books','is_cl')}; "
        "c={r['comparison']:r for r in s.build_comparisons(a)}; "
        "assert 'FixedSet-RandomPhases-SPURS/yelp_2013' in c; "
        "assert 'FixedSet-RandomPhases-SPURS/dblp' in c; "
        "assert 'Q100-Composite/books' in c and 'Q100-SPURS/books' in c; "
        "assert 'Q100-Composite/reuters90' not in c; "
        "assert not c['FixedSet-RandomPhases-SPURS/yelp_2013']['gate']; "
        "assert not c['Q100-Composite/books']['gate']"
    )

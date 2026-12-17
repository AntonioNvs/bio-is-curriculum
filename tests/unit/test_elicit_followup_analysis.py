"""Index + bootstrap coverage for the Elicit follow-up campaigns (y8/y9/y10).

These pin the routing and comparison plan so the new runs are picked up
automatically instead of being silently dropped (build_index.campaign_of) or
never compared (stats_bootstrap.build_comparisons).  They run the analysis
modules in a subprocess exactly like test_review2_controls_analysis.py, because
both modules assert torch/transformers are absent from sys.modules.
"""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "analysis" / "paper"


def _run_script_check(code):
    return subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(PAPER_DIR)!r}); {code}"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )


def test_campaign_of_routes_budget_and_seed_suffixes():
    _run_script_check(
        "import build_index as b; "
        "assert b.campaign_of('reuters90', 'raw_budget') == 'Y8'; "
        "assert b.campaign_of('reuters90', 's1042_spurs') == 'Y9'; "
        "assert b.campaign_of('reuters90', 's2042_raw_ep2') == 'Y9'; "
        "assert b.campaign_of('reuters90', 's1042_raw_budget') == 'Y9'; "
        # the seed suffix must NOT be swallowed by the Y2 raw_ep[1234] rule
        "assert b.campaign_of('reuters90', 'raw_ep2') == 'Y2'; "
        "assert b.campaign_of('reuters90', 'raw_budget_reuters90') is None; "
        "assert b.campaign_of('reuters90', 'sweep_b0.3_t0.2') == 'Y5'"
    )


def test_elicit_cells_expected_only_after_landing():
    _run_script_check(
        "import build_index as b; "
        "base = b.expected_cells(set()); "
        "assert not any(c[0] in ('Y8','Y9') for c in base); "
        "assert not any(c[0]=='Y2' and c[1]=='medline' for c in base); "
        # a single landed Y9 seed cell pulls in the whole seed package
        "obs = {('Y9','reuters90','s1042_spurs',0)}; e = b.expected_cells(obs); "
        "assert all(('Y9','reuters90',f's{s}_{a}',f) in e "
        "           for s in ('1042','2042') for a in ('spurs','raw_ep2','raw_budget') "
        "           for f in range(5)); "
        # a single landed budget cell pulls in both datasets' raw_budget
        "obs2 = {('Y8','reuters90','raw_budget',1)}; e2 = b.expected_cells(obs2); "
        "assert all(('Y8',d,'raw_budget',f) in e2 for d in ('reuters90','books') for f in range(5)); "
        # medline raw_ep2 is its own gated package
        "obs3 = {('Y2','medline','raw_ep2',3)}; e3 = b.expected_cells(obs3); "
        "assert all(('Y2','medline','raw_ep2',f) in e3 for f in range(5))"
    )


def test_y9_declared_factors_cover_the_seed_and_budget():
    _run_script_check(
        "import build_index as b; "
        "assert b.DECLARED_FACTORS['Y8'] == {'epochs','max_steps'}; "
        "assert b.DECLARED_FACTORS['Y9'] == {'train_seed','epochs','max_steps'}; "
        "assert b.Y1_COUNTERPART.get('Y8') == 'raw'"
    )


def test_budget_and_seed_comparisons_added_only_when_complete():
    _run_script_check(
        "import stats_bootstrap as s; "
        "Y1={'is_cl','raw','is','cl'}; "
        "a={('Y1',d,x) for d in ('reuters90','books') for x in Y1}; "
        "a |= {('Y8','reuters90','raw_budget'), ('Y8','books','raw_budget')}; "
        "a |= {('Y9','reuters90',f's{seed}_{arm}') for seed in ('1042','2042') "
        "      for arm in ('spurs','raw_ep2','raw_budget')}; "
        "c={r['comparison']:r for r in s.build_comparisons(a)}; "
        "assert 'SPURS-Raw@budget/reuters90' in c; "
        "assert 'SPURS-Raw@budget/books' in c; "
        "assert 'SPURS-s1042-Raw@2/reuters90' in c; "
        "assert 'SPURS-s2042-Raw@budget/reuters90' in c; "
        "assert not c['SPURS-Raw@budget/reuters90']['gate']; "
        "assert not c['SPURS-s1042-Raw@2/reuters90']['gate']; "
        # absent arms -> no comparison (and no block: the fixed plan is intact)
        "c2={r['comparison'] for r in s.build_comparisons({('Y1','reuters90','is_cl')})}; "
        "assert 'SPURS-Raw@budget/reuters90' not in c2; "
        "assert 'SPURS-s1042-Raw@2/reuters90' not in c2"
    )


def test_medline_raw2_comparison_is_gated_on_both_arms():
    _run_script_check(
        "import stats_bootstrap as s; "
        "a={('Y1','medline','is_cl'), ('Y2','medline','raw_ep2')}; "
        "c={r['comparison']:r for r in s.build_comparisons(a)}; "
        "assert 'SPURS-Raw@2/medline' in c; "
        "assert not c['SPURS-Raw@2/medline']['gate']; "
        "c2={r['comparison'] for r in s.build_comparisons({('Y2','medline','raw_ep2')})}; "
        "assert 'SPURS-Raw@2/medline' not in c2"
    )

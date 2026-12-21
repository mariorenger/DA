"""CPU unit & integration tests for the `ecav` (BayesFalsify) package."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ecav.falsifier import evaluate_hypothesis
from ecav.fdpo_pairs import extract_fdpo_pairs
from ecav.schema import extract_json_object, extract_python_code, normalize_spec


def test_schema_extraction_and_role_filtering():
    raw_text = """<think>Analyzing confounding...</think>
```json
{
  "variable_roles": {
    "pre_treatment_confounders": ["age", "income"],
    "post_treatment_or_bad_controls": ["post_wage"]
  },
  "identification_output": {
    "strategy": "did",
    "causal_quantity": "att",
    "treatments": ["treated"],
    "outcomes": ["y"],
    "controls": ["age", "income", "post_wage", "treated"],
    "time_variable": "year",
    "group_variable": "state"
  }
}
```
```python
print('{"effect_estimate": 1.2, "standard_error": 0.3}')
```"""
    j = extract_json_object(raw_text)
    assert j is not None
    sp = normalize_spec(j)
    assert sp["strategy"] == "Difference-in-Differences"
    assert sp["causal_quantity"] == "ATT"
    assert sp["controls"] == ["age", "income"]  # post_wage & treated excluded
    code = extract_python_code(raw_text, j)
    assert code is not None and "effect_estimate" in code


def test_falsifier_catches_rct_imbalance_and_hardcoded_placebo():
    rng = np.random.default_rng(0)
    n = 400
    age = rng.normal(0, 1, n)
    # Strongly observational treatment assignment
    p_d = 1.0 / (1.0 + np.exp(-(2.5 * age)))
    d = rng.binomial(1, p_d)
    y = 2.0 * d + 1.5 * age + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"d": d, "y": y, "age": age})

    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "data.csv"
        df.to_csv(csv_p, index=False)

        # 1. Wrong RCT claim + hardcoded constant script -> must fail BOTH balance & placebo!
        spec_bad = {"strategy": "RCT", "causal_quantity": "ATE", "treatments": ["d"], "outcomes": ["y"], "controls": []}
        code_hardcoded = (
            "import json\n"
            "# references d and y in comment\n"
            "print(json.dumps({'effect_estimate': 2.0, 'standard_error': 0.1}))\n"
        )
        res_bad = evaluate_hypothesis(df, csv_p, spec_bad, code_hardcoded, python_exe=sys.executable)
        assert any("RCT FALSIFIED" in f for f in res_bad.flags), res_bad.flags
        assert any("PLACEBO REFUTATION FAILED" in f for f in res_bad.flags), res_bad.flags

        # 2. Valid Conditional Exogeneity + real OLS script -> must pass!
        spec_good = {
            "strategy": "Conditional Exogeneity",
            "causal_quantity": "ATE",
            "treatments": ["d"],
            "outcomes": ["y"],
            "controls": ["age"],
        }
        code_good = (
            "import json, sys, pandas as pd, statsmodels.api as sm\n"
            "df = pd.read_csv(sys.argv[1])\n"
            "X = sm.add_constant(df[['d', 'age']])\n"
            "m = sm.OLS(df['y'], X).fit(cov_type='HC1')\n"
            "print(json.dumps({'effect_estimate': float(m.params['d']), 'standard_error': float(m.bse['d'])}))\n"
        )
        res_good = evaluate_hypothesis(df, csv_p, spec_good, code_good, python_exe=sys.executable)
        assert len(res_good.flags) == 0, res_good.flags
        assert res_good.log_likelihood > res_bad.log_likelihood + 5.0
        assert abs(res_good.exec_effect - 2.0) < 0.3


def test_falsifier_catches_weak_iv_and_broken_rdd():
    rng = np.random.default_rng(1)
    n = 500
    z_good = rng.normal(0, 1, n)
    z_noise = rng.normal(0, 1, n)
    d = 0.8 * z_good + rng.normal(0, 0.5, n)
    y = 1.5 * d + rng.normal(0, 1.0, n)
    rv = rng.uniform(-1, 1, n)
    d_rdd = (rv >= 0.0).astype(float)
    df = pd.DataFrame({"z_good": z_good, "z_noise": z_noise, "d": d, "y": y, "rv": rv, "d_rdd": d_rdd})

    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "data.csv"
        df.to_csv(csv_p, index=False)

        # Weak IV caught vs strong IV passes
        r_weak = evaluate_hypothesis(
            df, csv_p,
            {"strategy": "Instrumental Variable", "treatments": ["d"], "outcomes": ["y"], "controls": [], "instrument": ["z_noise"], "is_encouragement_design": False},
            code=None, enable_refutation=False, enable_ovb_route=False,
        )
        r_strong = evaluate_hypothesis(
            df, csv_p,
            {"strategy": "Instrumental Variable", "treatments": ["d"], "outcomes": ["y"], "controls": [], "instrument": ["z_good"], "is_encouragement_design": False},
            code=None, enable_refutation=False, enable_ovb_route=False,
        )
        assert any("IV WEAK FIRST STAGE" in f for f in r_weak.flags)
        assert len(r_strong.flags) == 0
        assert r_strong.log_likelihood > r_weak.log_likelihood

        # Wrong RDD cutoff caught vs true cutoff passes
        r_rdd_bad = evaluate_hypothesis(
            df, csv_p,
            {"strategy": "Regression Discontinuity", "treatments": ["d_rdd"], "outcomes": ["y"], "controls": [], "running_variable": "rv", "cutoff": 0.5},
            code=None, enable_refutation=False, enable_ovb_route=False,
        )
        r_rdd_good = evaluate_hypothesis(
            df, csv_p,
            {"strategy": "Regression Discontinuity", "treatments": ["d_rdd"], "outcomes": ["y"], "controls": [], "running_variable": "rv", "cutoff": 0.0},
            code=None, enable_refutation=False, enable_ovb_route=False,
        )
        assert r_rdd_good.log_likelihood > r_rdd_bad.log_likelihood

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


def test_evalue_calibration_and_falsifier_integration():
    from ecav.evalue import compute_composite_evalue, merge_evalues, p_to_e, pval_did_panel

    assert abs(p_to_e(1.0, kappa=0.5) - 0.5) < 1e-9
    assert p_to_e(1e-4, kappa=0.5) > 40.0
    assert abs(merge_evalues([0.5, 1.5]) - 1.0) < 1e-9
    assert pval_did_panel(True, panel_score=0.8) == 1.0
    assert pval_did_panel(False, panel_score=0.1) < pval_did_panel(False, panel_score=0.9)

    # Monte Carlo null calibration across m_s in {1, 4}
    rng = np.random.default_rng(42)
    for m in (1, 4):
        es = [
            compute_composite_evalue({f"p{j}": float(u) for j, u in enumerate(rng.uniform(0.0, 1.0, m))})[0]
            for _ in range(3000)
        ]
        assert np.mean(es) <= 1.05, f"m={m} mean E={np.mean(es)}"

    # Integration with evaluate_hypothesis(..., scoring_mode="evalue")
    n = 300
    age = rng.normal(0, 1, n)
    p_d = 1.0 / (1.0 + np.exp(-(2.5 * age)))
    d = rng.binomial(1, p_d)
    y = 2.0 * d + age + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"d": d, "y": y, "age": age})
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "data.csv"
        df.to_csv(csv_p, index=False)
        r_bad = evaluate_hypothesis(
            df, csv_p,
            {"strategy": "RCT", "treatments": ["d"], "outcomes": ["y"], "controls": []},
            code=None, enable_refutation=False, enable_ovb_route=False, scoring_mode="evalue",
        )
        r_good = evaluate_hypothesis(
            df, csv_p,
            {"strategy": "Conditional Exogeneity", "treatments": ["d"], "outcomes": ["y"], "controls": ["age"]},
            code=None, enable_refutation=False, enable_ovb_route=False, scoring_mode="evalue",
        )
        assert r_bad.e_value > 10.0
        assert r_good.e_value <= 1.0
        assert r_good.log_likelihood > r_bad.log_likelihood
        assert "E_falsify=" in r_bad.to_certificate_text()
        assert "evalue" in r_bad.details

        # Proposition 2 Part 3: sharp RDD placebo contrast distinguishes true cutoff vs wrong cutoff
        rv = rng.uniform(-1.0, 1.0, n)
        d_rdd = (rv >= 0.0).astype(float)
        df_rdd = pd.DataFrame({"rv": rv, "d_rdd": d_rdd, "y": 1.5 * d_rdd + rng.normal(0, 0.5, n)})
        rdd_csv = Path(td) / "rdd.csv"
        df_rdd.to_csv(rdd_csv, index=False)
        r_true = evaluate_hypothesis(
            df_rdd, rdd_csv,
            {"strategy": "Regression Discontinuity", "treatments": ["d_rdd"], "outcomes": ["y"], "controls": [], "running_variable": "rv", "cutoff": 0.0},
            code=None, enable_refutation=False, enable_ovb_route=False, scoring_mode="evalue",
        )
        r_wrong = evaluate_hypothesis(
            df_rdd, rdd_csv,
            {"strategy": "Regression Discontinuity", "treatments": ["d_rdd"], "outcomes": ["y"], "controls": [], "running_variable": "rv", "cutoff": 0.5},
            code=None, enable_refutation=False, enable_ovb_route=False, scoring_mode="evalue",
        )
        assert r_true.details["evalue"]["placebo_contrast"] > r_wrong.details["evalue"]["placebo_contrast"]
        assert r_true.calibrated_ll > r_wrong.calibrated_ll


def test_cvrp_vetoes_strong_mediator_and_keeps_confounder():
    from ecav.cvrp import build_cvrp_messages, parse_cvrp_response, select_controls_cvrp, symbolic_bad_control_veto

    rng = np.random.default_rng(7)
    n = 500
    conf = rng.normal(0, 1, n)
    noise = rng.normal(0, 1, n)
    d = 0.6 * conf + rng.normal(0, 0.8, n)
    # Mediator has MUCH stronger correlation with BOTH d and y than true confounder
    med = 1.5 * d + rng.normal(0, 0.2, n)
    y = 1.5 * med + 0.5 * conf + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"d": d, "y": y, "conf": conf, "med": med, "noise": noise})

    msgs = build_cvrp_messages("Effect of d on y", "conf is baseline; med is post-treatment.", ["d"], ["y"], ["conf", "med", "noise"], strategy="Conditional Exogeneity")
    assert len(msgs) == 2 and "med" in msgs[1]["content"]

    llm_txt = """```json
    {"variable_role_probes": [
      {"col": "conf", "role": "confounder", "affected_by_treatment": false, "measured_after_treatment": false, "confidence": 0.9},
      {"col": "med", "role": "post_treatment_mediator", "affected_by_treatment": true, "measured_after_treatment": true, "confidence": 0.95},
      {"col": "noise", "role": "irrelevant", "affected_by_treatment": false, "measured_after_treatment": false, "confidence": 0.85}
    ]}
    ```"""
    probes = parse_cvrp_response(llm_txt, valid_cols=["conf", "med", "noise"])
    vetted, vetoed, reasons = symbolic_bad_control_veto(probes)
    assert vetted == ["conf"]
    assert "med" in vetoed and "noise" in vetoed
    assert reasons["med"] == "affected_by_treatment"

    sel = select_controls_cvrp(df, "d", "y", probes)
    assert sel["selected_controls"] == ["conf"]
    assert "med" not in sel["selected_controls"]


def test_fdpo_intra_strategy_pairing_filters_cross_strategy():
    import gzip

    rec = {
        "index": "10",
        "raw_candidates": [
            {"arm": "p0", "text": "CE good response", "spec": {"strategy": "Conditional Exogeneity"}, "log_likelihood": 0.0, "flags": []},
            {"arm": "p1", "text": "RDD good response", "spec": {"strategy": "Regression Discontinuity"}, "log_likelihood": -0.2, "flags": []},
            {"arm": "p2", "text": "RDD bad cutoff response", "spec": {"strategy": "Regression Discontinuity"}, "log_likelihood": -3.0, "flags": ["RDD WARNING"]},
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        gz_p = Path(td) / "raw.jsonl.gz"
        with gzip.open(gz_p, "wt", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        intra = extract_fdpo_pairs(gz_p, min_chosen_ll=-1.5, min_margin=1.5, intra_strategy_only=True)
        assert len(intra) == 1
        assert intra[0]["same_strategy"] is True
        assert intra[0]["chosen_strategy"] == "Regression Discontinuity"
        assert intra[0]["rejected_strategy"] == "Regression Discontinuity"
        assert intra[0]["chosen_arm"] == "p1" and intra[0]["rejected_arm"] == "p2"

        both = extract_fdpo_pairs(gz_p, min_chosen_ll=-1.5, min_margin=1.5, intra_strategy_only=False)
        assert len(both) == 1
        assert both[0]["chosen_strategy"] == "Conditional Exogeneity"
        assert both[0]["rejected_strategy"] == "Regression Discontinuity"
        assert both[0]["same_strategy"] is False


def test_causalds_adapter_and_conformal_abstention():
    from ecav.causalds_adapter import (
        calibrate_abstention_threshold,
        decide_with_abstention,
        evaluate_abstention_curve,
        summarize_causalds_exam,
    )

    tau = calibrate_abstention_threshold([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], alpha=0.20)
    assert tau == 2.0
    assert decide_with_abstention(2.5, tau, 1.23)["final_answer"] == "ABSTAIN"
    assert decide_with_abstention(1.5, tau, 1.23)["final_answer"] == 1.23
    curve = evaluate_abstention_curve([True, True, False, False], [3.0, 1.0, 0.5, 2.5], tau)
    assert curve["abstention_recall"] == 0.5 and curve["false_abstention_rate"] == 0.5

    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "benchmark" / "main"
        base.mkdir(parents=True)
        exam = {
            "exam_id": "test_exam",
            "seed": 1,
            "items": [
                {"scene_id": "s1", "task_type": "identification", "rung": 2, "output_type": "bool", "output_variant": "identifiable", "observation_variant": "clean", "input_mode": "data", "is_symbolic": False, "scene_structure_label": "iv", "response_schema": {"enum": ["yes", "non_id"]}, "prompt": "Is ATE identifiable?", "scoring_key": {}},
                {"scene_id": "s2", "task_type": "prediction", "rung": 1, "output_type": "float", "output_variant": "point", "observation_variant": "proxy", "input_mode": "data", "is_symbolic": False, "scene_structure_label": "chain", "response_schema": {"type": "number"}, "prompt": "Predict Y.", "scoring_key": {}},
            ],
        }
        (base / "exam.json").write_text(json.dumps(exam), encoding="utf-8")
        (base / "exam_composition.json").write_text(json.dumps({"requested": {"total_scenes": 2, "composition": {"name": "realistic"}}}), encoding="utf-8")
        s = summarize_causalds_exam(Path(td))
        assert s["n_items"] == 2 and s["n_unique_scenes"] == 2
        assert s["items_with_non_id_or_abstain_schema"] == 1
        assert s["by_rung"] == {"1": 1, "2": 1}


def test_spec_curve_posterior_sign_agreement():
    from ecav.spec_curve import compute_posterior_spec_curve

    cands = [
        {"log_likelihood": 0.0, "exec_effect": 2.0, "exec_se": 0.5},
        {"log_likelihood": -0.2, "exec_effect": 1.5, "exec_se": 0.4},
        {"log_likelihood": -1.0, "exec_effect": -0.5, "exec_se": 0.6},
    ]
    sc = compute_posterior_spec_curve(cands, beta=1.0)
    assert sc["ok"] is True
    assert sc["se_total"] >= sc["se_estimation"]
    assert 0.5 < sc["posterior_sign_agreement"] < 1.0


def test_notebook_bundles_import_cleanly():
    import ast
    import base64
    import subprocess
    import zlib

    for nb_name in ("ecav_pilot_kaggle.ipynb", "ecav_fdpo_kaggle.ipynb"):
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / nb_name
        assert nb_path.exists(), f"Missing notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cell3_src = "".join(nb["cells"][3]["source"])
        payload = None
        for node in ast.parse(cell3_src).body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PAYLOAD" for t in node.targets):
                payload = ast.literal_eval(node.value)
                break
        assert payload is not None, f"PAYLOAD not found in {nb_name}"
        bundle = json.loads(zlib.decompress(base64.b64decode(payload)).decode("utf-8"))
        with tempfile.TemporaryDirectory() as td:
            for rel, text in bundle.items():
                p = Path(td) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONPATH"] = td
            mods = "ecav.falsifier, ecav.cvrp, ecav.evalue, ecav.pilot_runner, ecav.fdpo_pairs, ecav.spec_curve"
            proc = subprocess.run(
                [sys.executable, "-c", f"import {mods}; print('OK')"],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, f"{nb_name} import failed:\n{proc.stderr}"


def test_duplicate_csv_columns_no_series_ambiguity():
    rng = np.random.default_rng(123)
    n = 120
    d = rng.binomial(1, 0.5, n)
    z = rng.normal(0, 1, n)
    y = 1.5 * d + rng.normal(0, 0.5, n)
    df = pd.DataFrame(
        np.column_stack([d, d, y, z, z]),
        columns=["d", "d", "y", "z", "z"],
    )
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "dup.csv"
        df.to_csv(csv_p, index=False)
        res = evaluate_hypothesis(
            df, csv_p,
            {"strategy": "Instrumental Variable", "treatments": ["d"], "outcomes": ["y"], "controls": ["z"], "instrument": ["z"], "is_encouragement_design": False},
            code=None, enable_refutation=False, enable_ovb_route=True, scoring_mode="evalue",
        )
        assert isinstance(res.log_likelihood, float)


def test_fair_preamble_fixes_missing_json_import():
    from ecav.falsifier import execute_estimation_code

    df = pd.DataFrame({"d": [0, 1, 0, 1, 0, 1], "y": [1.0, 3.0, 1.2, 2.8, 0.9, 3.1]})
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "toy.csv"
        df.to_csv(csv_p, index=False)
        # Deliberately omits `import json` and `import pandas as pd`
        code = (
            "df = pd.read_csv('data.csv')\n"
            "est = df.loc[df.d==1, 'y'].mean() - df.loc[df.d==0, 'y'].mean()\n"
            "print(json.dumps({'effect_estimate': float(est), 'standard_error': 0.25}))\n"
        )
        ex = execute_estimation_code(code, csv_p)
        assert ex["ok"] is True
        assert abs(ex["effect"] - 1.933333) < 0.05
        assert abs(ex["se"] - 0.25) < 1e-6


def test_factorized_posterior_locks_verified_spec_during_code_repair():
    from ecav.pilot_runner import BaseBackend, run_single_query

    rng = np.random.default_rng(99)
    n = 120
    x1 = rng.normal(0, 1, n)
    d = (x1 + rng.normal(0, 1, n) > 0).astype(int)
    y = 2.0 * d + 1.5 * x1 + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"d": d, "y": y, "x1": x1})

    class BrokenCodeGoodSpecBackend(BaseBackend):
        def __init__(self):
            self.calls = 0

        def generate(self, messages, max_new_tokens=1200, temperature=0.0, n=1):
            self.calls += 1
            last = messages[-1]["content"]
            if "is LOCKED as:" in last:
                # Stage 2B: returns fixed Python code ONLY (even if it mentions another strategy in prose)
                txt = (
                    "Fixed script:\n```python\n"
                    "import statsmodels.api as sm\n"
                    "df = pd.read_csv('data.csv')\n"
                    "m = sm.OLS(df['y'], sm.add_constant(df[['d', 'x1']])).fit(cov_type='HC1')\n"
                    "print(json.dumps({'effect_estimate': float(m.params['d']), 'standard_error': float(m.bse['d'])}))\n"
                    "```\n"
                )
                return [(txt, 50, 40)] * n
            # Stage 1: valid CE spec with broken code
            spec = {
                "variable_roles": {"pre_treatment_confounders": ["x1"], "post_treatment_or_bad_controls": [], "design_variables": ["d", "y"]},
                "identification_output": {
                    "strategy": "Conditional Exogeneity",
                    "causal_quantity": "ATC",
                    "treatments": ["d"],
                    "outcomes": ["y"],
                    "controls": ["x1"],
                },
            }
            txt = f"```json\n{json.dumps(spec)}\n```\n```python\nraise RuntimeError('hallucinated import')\n```"
            return [(txt, 50, 40)] * n

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        df.to_csv(td_p / "d.csv", index=False)
        (td_p / "m.txt").write_text("Observational study with pre-treatment x1.", encoding="utf-8")
        q_item = {"causal_question": "What is the ATC of d on y?", "metadata_path": "m.txt", "data_path": "d.csv"}
        rec = run_single_query(
            "1", q_item, td_p, BrokenCodeGoodSpecBackend(),
            arms=["M1_bayesfalsify"], bf_k=1, scoring_mode="evalue",
        )
        m1 = rec["arms"]["M1_bayesfalsify"]
        assert m1["code_repaired"] is True
        assert m1["revised"] is False
        assert m1["pred"]["strategy"] == "Conditional Exogeneity"
        assert m1["pred"]["causal_quantity"] == "ATC"
        assert m1["pred"]["controls"] == ["x1"]
        assert m1["pred"]["effect_estimate"] is not None
        assert abs(m1["pred"]["effect_estimate"] - 2.0) < 0.5


def test_cinelli_hazlett_rv_exact_properties():
    from ecav.epistemic_audit import compute_cinelli_hazlett_rv

    # Strong effect: t=10, df=100 -> f=1.0 -> RV_{q=1} = 0.5*(sqrt(5)-1) = 0.61803...
    r_strong = compute_cinelli_hazlett_rv(estimate=2.0, se=0.2, df_resid=100, q=1.0, alpha=0.05)
    assert r_strong["ok"] is True
    assert abs(r_strong["rv_q"] - 0.61803) < 1e-3
    assert 0.0 < r_strong["rv_q_alpha"] < r_strong["rv_q"]

    # Weak non-significant effect: t=1.0, df=100 -> RV_{q=1, alpha=0.05} must be 0.0
    r_weak = compute_cinelli_hazlett_rv(estimate=0.2, se=0.2, df_resid=100, q=1.0, alpha=0.05)
    assert r_weak["ok"] is True
    assert r_weak["rv_q"] > 0.0
    assert r_weak["rv_q_alpha"] == 0.0


def test_dml_plr_and_aipw_recover_true_nonlinear_effect():
    from ecav.epistemic_audit import estimate_dml_plr

    rng = np.random.default_rng(2026)
    n = 400
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    logits = 0.7 * x1 - 0.5 * x2
    p = 1.0 / (1.0 + np.exp(-logits))
    d = rng.binomial(1, p, n).astype(float)
    y = 2.5 * d + 1.2 * x1 + 0.8 * (x2 ** 2) + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"d": d, "y": y, "x1": x1, "x2": x2})

    res = estimate_dml_plr(df, "d", "y", ["x1", "x2"], n_splits=5, seed=42)
    assert res["ok"] is True
    assert abs(res["estimate"] - 2.5) < 0.35
    assert res["se"] is not None and res["se"] > 0
    assert "aipw_estimate" in res and abs(res["aipw_estimate"] - 2.5) < 0.35


def test_rdd_density_manipulation_detects_bunching():
    from ecav.epistemic_audit import check_rdd_density_manipulation

    rng = np.random.default_rng(77)
    # Clean uniform running variable around 0
    df_clean = pd.DataFrame({"rv": rng.uniform(-1.0, 1.0, 600)})
    r_clean = check_rdd_density_manipulation(df_clean, "rv", 0.0)
    assert r_clean["ok"] is True
    assert r_clean["manipulation_suspected"] is False

    # Strongly bunched running variable just above 0
    rv_bunched = np.concatenate([rng.uniform(-1.0, 0.0, 200), rng.uniform(0.0, 0.25, 220), rng.uniform(0.25, 1.0, 180)])
    df_bad = pd.DataFrame({"rv": rv_bunched})
    r_bad = check_rdd_density_manipulation(df_bad, "rv", 0.0)
    assert r_bad["ok"] is True
    assert r_bad["manipulation_suspected"] is True
    assert r_bad["ratio_right_left"] > 1.5






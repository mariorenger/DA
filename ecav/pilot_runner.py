"""End-to-end experiment runner for BayesFalsify vs equal-cost baselines on CRB v3.

Arms (all share identical schema, metadata, and zero-gold CSV profile):
  - B1_pot:          1-sample PoT (reasoning + spec + code) + up to 1 traceback-only repair.
  - B2_pot_sc:       K=3 sampled PoT trajectories (majority spec + median estimate), equal-token baseline.
  - B3_react:        Same 2-turn generate-then-revise loop as BayesFalsify, WITHOUT statistical falsification
                     diagnostics (generic self-critique ablation).
  - M1_bayesfalsify: Semantic Causal Role Decomposition + K-candidate generation -> L_falsify(D | h)
                     scoring -> Posterior Revision conditioned on Causal Diagnostic Certificate when
                     flagged -> select highest-posterior hypothesis.

Saves ALL raw generations, parsed specs, code, and L_falsify certificates to `raw_candidates.jsonl.gz`
so offline ablations and Label-Free F-DPO pair extraction run purely on CPU without re-running GPU.

Usage:
  CPU smoke test:
    python -m ecav.pilot_runner --crb_dir /path/to/crb_v3 --split results/ecav/crb_split.json \
      --subset dev --limit 5 --backend mock --outdir /tmp/ecav_smoke
  Kaggle GPU pilot:
    python -m ecav.pilot_runner --crb_dir /kaggle/working/crb_v3 --split results/ecav/crb_split.json \
      --subset dev --model Qwen/Qwen3-8B --backend hf --load_in_4bit --outdir /kaggle/working/ecav_out
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .cvrp import build_cvrp_messages, parse_cvrp_response, select_controls_cvrp
from .evaluator import evaluate_predictions, paired_cluster_diff
from .falsifier import FalsificationResult, evaluate_hypothesis, execute_estimation_code
from .prompts import (
    build_code_only_repair_messages,
    build_dataset_profile,
    build_generic_reflection_messages,
    build_posterior_revision_messages,
    build_pot_messages,
    build_role_decomposition_messages,
    build_traceback_repair_messages,
)
from .schema import extract_json_object, extract_python_code, normalize_spec, strip_thinking


# =============================================================================
# Pluggable LLM Backends (mock for CPU tests, hf/vllm for Kaggle 2xT4 GPU)
# =============================================================================

class BaseBackend:
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 1200,
        temperature: float = 0.0,
        n: int = 1,
    ) -> List[Tuple[str, int, int]]:
        """Returns list of (text, prompt_tokens, completion_tokens)."""
        raise NotImplementedError


class MockBackend(BaseBackend):
    """Deterministic CPU mock backend that emits realistic good/flawed specs to test the entire pipeline."""

    def __init__(self, crb_dir: Path):
        self.crb_dir = crb_dir

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 1200,
        temperature: float = 0.0,
        n: int = 1,
    ) -> List[Tuple[str, int, int]]:
        last_user = messages[-1]["content"]
        # Extract first 4 column names from CSV DATA PROFILE in first user message
        first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
        cols = []
        for line in first_user.splitlines():
            if line.strip().startswith("- ") and " | " in line:
                cols.append(line.strip()[2:].split(" | ")[0].strip())
        d_col = cols[0] if len(cols) > 0 else "x"
        y_col = cols[1] if len(cols) > 1 else "y"
        c_col = cols[2] if len(cols) > 2 else None

        if "CANDIDATE COVARIATES TO CLASSIFY" in last_user:
            cands = [
                line.strip()[2:].strip()
                for line in last_user.splitlines()
                if line.strip().startswith("- ")
            ]
            probes = []
            for idx_c, col in enumerate(cands[:10]):
                role = "pre_treatment_confounder" if idx_c == 0 else ("post_treatment_mediator" if idx_c == 1 else "instrument_or_irrelevant")
                aff = role == "post_treatment_mediator"
                probes.append({
                    "col": col,
                    "role": role,
                    "affected_by_treatment": aff,
                    "measured_after_treatment": aff,
                    "confidence": 0.9,
                })
            txt = f"```json\n{json.dumps({'variable_role_probes': probes}, indent=2)}\n```"
            ptok = sum(len(m["content"].split()) for m in messages)
            return [(txt, ptok, len(txt.split()))] * n

        is_revision = "CAUSAL DIAGNOSTIC CERTIFICATE" in last_user
        outs = []
        for i in range(n):
            strat = "RCT" if (not is_revision and i == 0) else "Conditional Exogeneity"
            ctrls = [c_col] if (c_col and strat == "Conditional Exogeneity") else []
            spec = {
                "variable_roles": {
                    "pre_treatment_confounders": ctrls,
                    "post_treatment_or_bad_controls": [],
                    "design_variables": [],
                },
                "identification_output": {
                    "strategy": strat,
                    "causal_quantity": "ATE",
                    "treatments": [d_col],
                    "outcomes": [y_col],
                    "controls": ctrls,
                    "is_encouragement_design": None,
                    "instrument": None,
                    "running_variable": None,
                    "cutoff": None,
                    "time_variable": None,
                    "group_variable": None,
                    "effect_estimate": None,
                    "standard_error": None,
                },
            }
            code = (
                "import json, sys, pandas as pd, statsmodels.api as sm\n"
                "df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'data.csv', low_memory=False)\n"
                f"cols = [{d_col!r}, {y_col!r}] + {ctrls!r}\n"
                "sub = df[cols].apply(pd.to_numeric, errors='coerce').dropna()\n"
                f"X = sm.add_constant(sub[[{d_col!r}] + {ctrls!r}], has_constant='add')\n"
                f"m = sm.OLS(sub[{y_col!r}], X).fit(cov_type='HC1')\n"
                f"print(json.dumps({{'effect_estimate': float(m.params[{d_col!r}]), 'standard_error': float(m.bse[{d_col!r}])}}))\n"
            )
            txt = (
                f"Reasoning: using {strat} with treatment `{d_col}` and outcome `{y_col}`.\n"
                f"```json\n{json.dumps(spec, indent=2)}\n```\n"
                f"```python\n{code}```\n"
            )
            ptok = sum(len(m["content"].split()) for m in messages)
            ctok = len(txt.split())
            outs.append((txt, ptok, ctok))
        return outs


class HFBackend(BaseBackend):
    """HuggingFace Transformers backend (4-bit NF4 or fp16, supports Qwen3 thinking toggle and LoRA)."""

    def __init__(
        self,
        model_name: str,
        load_in_4bit: bool = True,
        enable_thinking: bool = False,
        lora_adapter: Optional[str] = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        kw: Dict[str, Any] = {"device_map": {"": 0} if torch.cuda.device_count() == 1 else "auto", "trust_remote_code": True}
        if load_in_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            kw["torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
        if lora_adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, lora_adapter)
        self.model.eval()
        self.enable_thinking = enable_thinking
        self.torch = torch

    def _format_prompt(self, messages: List[Dict[str, str]]) -> str:
        try:
            return self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking
            )
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 1200,
        temperature: float = 0.0,
        n: int = 1,
    ) -> List[Tuple[str, int, int]]:
        prompt = self._format_prompt(messages)
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=5500).to(self.model.device)
        ptok = int(enc["input_ids"].shape[1])
        do_sample = temperature > 1e-5
        target_n = n if do_sample else 1

        def _gen_once(num_seq: int, enc_in=None, max_nt: Optional[int] = None):
            gen_kw: Dict[str, Any] = {
                "max_new_tokens": max_nt if max_nt is not None else max_new_tokens,
                "do_sample": do_sample,
                "num_return_sequences": num_seq,
                "pad_token_id": self.tok.pad_token_id,
            }
            if do_sample:
                gen_kw["temperature"] = temperature
                gen_kw["top_p"] = 0.9
            with self.torch.no_grad():
                return self.model.generate(**(enc_in if enc_in is not None else enc), **gen_kw)

        outs = []
        try:
            try:
                out_ids = _gen_once(target_n)
                for i in range(out_ids.shape[0]):
                    new_ids = out_ids[i, ptok:]
                    outs.append((self.tok.decode(new_ids, skip_special_tokens=True), ptok, int(new_ids.shape[0])))
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    if self.torch.cuda.is_available():
                        self.torch.cuda.empty_cache()
                    if target_n > 1:
                        for _ in range(target_n):
                            out_ids = _gen_once(1)
                            new_ids = out_ids[0, ptok:]
                            outs.append((self.tok.decode(new_ids, skip_special_tokens=True), ptok, int(new_ids.shape[0])))
                    else:
                        # Single-sequence OOM fallback: trim context & generation length once
                        enc_short = self.tok(prompt, return_tensors="pt", truncation=True, max_length=3400).to(self.model.device)
                        ptok_short = int(enc_short["input_ids"].shape[1])
                        out_ids = _gen_once(1, enc_in=enc_short, max_nt=min(max_new_tokens, 900))
                        new_ids = out_ids[0, ptok_short:]
                        outs.append((self.tok.decode(new_ids, skip_special_tokens=True), ptok_short, int(new_ids.shape[0])))
                else:
                    raise
        finally:
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
        return outs


class VLLMBackend(BaseBackend):
    """Fast vLLM backend for Kaggle T4x2."""

    def __init__(self, model_name: str, tensor_parallel_size: int = 1, max_model_len: int = 8192, enable_thinking: bool = False):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            dtype="half",
            max_model_len=max_model_len,
            gpu_memory_utilization=0.88,
            trust_remote_code=True,
        )
        self.SamplingParams = SamplingParams
        self.enable_thinking = enable_thinking

    def _format_prompt(self, messages: List[Dict[str, str]]) -> str:
        try:
            return self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking
            )
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 1200,
        temperature: float = 0.0,
        n: int = 1,
    ) -> List[Tuple[str, int, int]]:
        prompt = self._format_prompt(messages)
        sp = self.SamplingParams(
            n=n if temperature > 1e-5 else 1,
            temperature=temperature if temperature > 1e-5 else 0.0,
            top_p=0.9 if temperature > 1e-5 else 1.0,
            max_tokens=max_new_tokens,
        )
        res = self.llm.generate([prompt], sp, use_tqdm=False)[0]
        ptok = len(res.prompt_token_ids)
        return [(o.text, ptok, len(o.token_ids)) for o in res.outputs]


# =============================================================================
# Candidate Parsing & Arm Runners
# =============================================================================

def parse_candidate(text: str) -> Tuple[Dict[str, Any], Optional[str]]:
    raw_json = extract_json_object(text)
    spec = normalize_spec(raw_json)
    code = extract_python_code(text, raw_json)
    return spec, code


def attach_exec_numbers(spec: Dict[str, Any], eff: Optional[float], se: Optional[float]) -> Dict[str, Any]:
    out = dict(spec)
    if eff is not None and math.isfinite(eff):
        out["effect_estimate"] = float(eff)
    if se is not None and math.isfinite(se) and se > 0:
        out["standard_error"] = float(se)
    return out


def majority_aggregate_sc(cands: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Self-Consistency aggregation: majority vote on strategy/fields, median on executed effect/SE."""
    if not cands:
        return {}
    # Majority vote on (strategy, causal_quantity, tuple(treatments), tuple(outcomes))
    keys = [
        (
            c["spec"].get("strategy"),
            c["spec"].get("causal_quantity"),
            tuple(c["spec"].get("treatments") or []),
            tuple(c["spec"].get("outcomes") or []),
        )
        for c in cands
    ]
    winner_key = collections.Counter(keys).most_common(1)[0][0]
    matching = [c for c, k in zip(cands, keys) if k == winner_key]
    best_spec = dict(matching[0]["spec"])

    effs = [c["exec_effect"] for c in matching if c.get("exec_effect") is not None]
    ses = [c["exec_se"] for c in matching if c.get("exec_se") is not None]
    if not effs:
        effs = [c["exec_effect"] for c in cands if c.get("exec_effect") is not None]
        ses = [c["exec_se"] for c in cands if c.get("exec_se") is not None]
    if effs:
        best_spec["effect_estimate"] = float(np.median(effs))
    if ses:
        best_spec["standard_error"] = float(np.median(ses))
    return best_spec


def run_single_query(
    q_idx: str,
    q_item: Dict[str, Any],
    crb_dir: Path,
    backend: BaseBackend,
    arms: List[str],
    question_field: str = "causal_question",
    sc_k: int = 3,
    bf_k: int = 2,
    max_new_tokens: int = 1200,
    python_exe: Optional[str] = None,
    scoring_mode: str = "evalue",
) -> Dict[str, Any]:
    question = q_item.get(question_field) or q_item["causal_question"]
    metadata = (crb_dir / q_item["metadata_path"]).read_text(encoding="utf-8", errors="replace")
    csv_path = crb_dir / q_item["data_path"]
    df = pd.read_csv(csv_path, low_memory=False)
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]
    profile = build_dataset_profile(csv_path, df=df)

    record: Dict[str, Any] = {
        "index": q_idx,
        "question_field": question_field,
        "arms": {},
        "raw_candidates": [],
    }

    # Pre-build base PoT messages
    pot_msgs = build_pot_messages(question, metadata, profile)
    b1_resp0 = None
    b1_tok0 = (0, 0)

    # --- Arm B1: Standard PoT (+1 traceback-only repair if runtime error) ---
    if "B1_pot" in arms or "B3_react" in arms:
        resp, pt, ct = backend.generate(pot_msgs, max_new_tokens=max_new_tokens, temperature=0.0, n=1)[0]
        b1_resp0, b1_tok0 = resp, (pt, ct)
        spec, code = parse_candidate(resp)
        ex = execute_estimation_code(code or "", csv_path, python_exe=python_exe)
        tok_in, tok_out = pt, ct
        final_spec = attach_exec_numbers(spec, ex.get("effect"), ex.get("se"))
        repaired = False
        if not ex.get("ok") and "B1_pot" in arms:
            tb = ex.get("traceback") or ex.get("reason") or "execution_failed"
            rep_msgs = build_traceback_repair_messages(pot_msgs, resp, tb)
            r2, pt2, ct2 = backend.generate(rep_msgs, max_new_tokens=max_new_tokens, temperature=0.0, n=1)[0]
            tok_in += pt2
            tok_out += ct2
            sp2, cd2 = parse_candidate(r2)
            ex2 = execute_estimation_code(cd2 or "", csv_path, python_exe=python_exe)
            if ex2.get("ok") or sp2.get("strategy"):
                final_spec = attach_exec_numbers(sp2, ex2.get("effect"), ex2.get("se"))
                repaired = True
            record["raw_candidates"].append({"arm": "B1_pot_repair", "text": r2, "spec": sp2, "code": cd2, "exec": ex2})
        record["raw_candidates"].append({"arm": "B1_pot_init", "text": resp, "spec": spec, "code": code, "exec": ex})
        if "B1_pot" in arms:
            record["arms"]["B1_pot"] = {
                "pred": final_spec,
                "prompt_tokens": tok_in,
                "completion_tokens": tok_out,
                "repaired": repaired,
            }

    # --- Arm B2: PoT Self-Consistency (K=sc_k sampled trajectories) ---
    if "B2_pot_sc" in arms:
        gens = backend.generate(pot_msgs, max_new_tokens=max_new_tokens, temperature=0.6, n=sc_k)
        tok_in = sum(g[1] for g in gens)
        tok_out = sum(g[2] for g in gens)
        sc_cands = []
        for idx_g, (txt, _, _) in enumerate(gens):
            sp, cd = parse_candidate(txt)
            ex = execute_estimation_code(cd or "", csv_path, python_exe=python_exe)
            cand_entry = {
                "arm": f"B2_pot_sc_{idx_g}",
                "text": txt,
                "spec": sp,
                "code": cd,
                "exec_effect": ex.get("effect"),
                "exec_se": ex.get("se"),
                "exec_ok": ex.get("ok"),
            }
            sc_cands.append(cand_entry)
            record["raw_candidates"].append(cand_entry)
        agg_spec = majority_aggregate_sc(sc_cands)
        record["arms"]["B2_pot_sc"] = {
            "pred": agg_spec,
            "prompt_tokens": tok_in,
            "completion_tokens": tok_out,
        }

    # --- Arm B3: Generic Reflection / ReAct (2-turn, NO statistical falsification) ---
    if "B3_react" in arms:
        assert b1_resp0 is not None
        sp0, cd0 = parse_candidate(b1_resp0)
        ex0 = execute_estimation_code(cd0 or "", csv_path, python_exe=python_exe)
        exec_sum = (
            f"effect_estimate={ex0.get('effect')}, standard_error={ex0.get('se')}"
            if ex0.get("ok")
            else f"FAILED ({ex0.get('reason')}): {ex0.get('traceback', '')[:200]}"
        )
        ref_msgs = build_generic_reflection_messages(pot_msgs, b1_resp0, exec_sum)
        r_ref, pt_r, ct_r = backend.generate(ref_msgs, max_new_tokens=max_new_tokens, temperature=0.0, n=1)[0]
        sp_r, cd_r = parse_candidate(r_ref)
        ex_r = execute_estimation_code(cd_r or "", csv_path, python_exe=python_exe)
        pred_r = attach_exec_numbers(sp_r if sp_r.get("strategy") else sp0, ex_r.get("effect") or ex0.get("effect"), ex_r.get("se") or ex0.get("se"))
        record["raw_candidates"].append({"arm": "B3_react_rev", "text": r_ref, "spec": sp_r, "code": cd_r, "exec": ex_r})
        record["arms"]["B3_react"] = {
            "pred": pred_r,
            "prompt_tokens": b1_tok0[0] + pt_r,
            "completion_tokens": b1_tok0[1] + ct_r,
        }

    # --- Arm M1 / M2: BayesFalsify (+ optional Extension #1 CVRP stage for M2) ---
    if "M1_bayesfalsify" in arms or "M2_bayesfalsify_cvrp" in arms:
        role_msgs = build_role_decomposition_messages(question, metadata, profile)
        # Generate 1 greedy + (bf_k - 1) diverse proposals
        proposals = backend.generate(role_msgs, max_new_tokens=max_new_tokens, temperature=0.0, n=1)
        if bf_k > 1:
            proposals += backend.generate(role_msgs, max_new_tokens=max_new_tokens, temperature=0.6, n=bf_k - 1)
        tok_in = sum(g[1] for g in proposals)
        tok_out = sum(g[2] for g in proposals)

        scored: List[Tuple[FalsificationResult, str, Dict[str, Any], Optional[str]]] = []
        for idx_p, (txt, _, _) in enumerate(proposals):
            sp, cd = parse_candidate(txt)
            fr = evaluate_hypothesis(
                df, csv_path, sp, cd, python_exe=python_exe,
                placebo_seed=int(q_idx) + 100 + idx_p, scoring_mode=scoring_mode,
            )
            scored.append((fr, txt, sp, cd))
            record["raw_candidates"].append({
                "arm": f"M1_prop_{idx_p}",
                "text": txt,
                "spec": sp,
                "code": cd,
                "log_likelihood": fr.log_likelihood,
                "e_value": fr.e_value,
                "calibrated_ll": fr.calibrated_ll,
                "components": fr.components,
                "flags": fr.flags,
                "ovb_audit": fr.ovb_audit_candidates,
                "exec_effect": fr.exec_effect,
                "exec_se": fr.exec_se,
            })

        # Select highest-posterior initial candidate (identification posterior first, exec tie-breaker second)
        scored.sort(
            key=lambda x: (
                x[0].log_likelihood,
                1 if (x[0].exec_effect is not None and x[0].exec_se is not None) else 0,
                1 if x[0].exec_effect is not None else 0,
            ),
            reverse=True,
        )
        best_fr, best_txt, best_sp, best_cd = scored[0]

        revised = False
        code_repaired = False
        if best_fr.spec_needs_revision():
            # Stage 2A: Spec/Design/Placebo Falsification -> Posterior Revision
            cert = best_fr.to_certificate_text(include_ovb=False)
            rev_msgs = build_posterior_revision_messages(role_msgs, best_txt, cert)
            r_txt, pt_v, ct_v = backend.generate(rev_msgs, max_new_tokens=max_new_tokens, temperature=0.0, n=1)[0]
            tok_in += pt_v
            tok_out += ct_v
            r_sp, r_cd = parse_candidate(r_txt)
            r_fr = evaluate_hypothesis(
                df, csv_path, r_sp, r_cd, python_exe=python_exe,
                placebo_seed=int(q_idx) + 200, scoring_mode=scoring_mode,
            )
            record["raw_candidates"].append({
                "arm": "M1_posterior_rev",
                "text": r_txt,
                "spec": r_sp,
                "code": r_cd,
                "certificate": cert,
                "log_likelihood": r_fr.log_likelihood,
                "e_value": r_fr.e_value,
                "calibrated_ll": r_fr.calibrated_ll,
                "components": r_fr.components,
                "flags": r_fr.flags,
                "spec_flags": r_fr.spec_flags,
                "code_flags": r_fr.code_flags,
                "exec_effect": r_fr.exec_effect,
                "exec_se": r_fr.exec_se,
            })
            # Strict monotonic posterior ascent on identification likelihood (ties broken only by gaining exec)
            better_id = r_fr.log_likelihood > best_fr.log_likelihood + 1e-6
            tie_fixed_exec = (
                abs(r_fr.log_likelihood - best_fr.log_likelihood) <= 1e-6
                and r_fr.exec_effect is not None
                and best_fr.exec_effect is None
            )
            if better_id or tie_fixed_exec:
                best_fr, best_txt, best_sp, best_cd = r_fr, r_txt, r_sp, r_cd
                revised = True
        elif best_fr.code_needs_repair():
            # Stage 2B: Factorized Posterior — spec PASSED empirical falsification, LOCK spec & repair code ONLY
            tb = (
                (best_fr.details.get("refutation", {}).get("exec", {}) or {}).get("traceback")
                or "; ".join(best_fr.code_flags)
                or "execution_failed"
            )
            crep_msgs = build_code_only_repair_messages(role_msgs, best_txt, best_sp, tb)
            r_txt, pt_v, ct_v = backend.generate(crep_msgs, max_new_tokens=max_new_tokens, temperature=0.0, n=1)[0]
            tok_in += pt_v
            tok_out += ct_v
            r_cd = extract_python_code(r_txt, None)
            r_fr = evaluate_hypothesis(
                df, csv_path, best_sp, r_cd, python_exe=python_exe,
                placebo_seed=int(q_idx) + 250, scoring_mode=scoring_mode,
            )
            record["raw_candidates"].append({
                "arm": "M1_code_repair",
                "text": r_txt,
                "spec": best_sp,
                "code": r_cd,
                "log_likelihood": r_fr.log_likelihood,
                "e_value": r_fr.e_value,
                "calibrated_ll": r_fr.calibrated_ll,
                "components": r_fr.components,
                "flags": r_fr.flags,
                "spec_flags": r_fr.spec_flags,
                "code_flags": r_fr.code_flags,
                "exec_effect": r_fr.exec_effect,
                "exec_se": r_fr.exec_se,
            })
            if r_fr.exec_effect is not None and not r_fr.spec_needs_revision():
                best_fr, best_cd = r_fr, r_cd
                code_repaired = True

        if "M1_bayesfalsify" in arms:
            final_m1 = attach_exec_numbers(best_sp, best_fr.exec_effect, best_fr.exec_se)
            record["arms"]["M1_bayesfalsify"] = {
                "pred": final_m1,
                "log_likelihood": best_fr.log_likelihood,
                "e_value": best_fr.e_value,
                "calibrated_ll": best_fr.calibrated_ll,
                "flags_remaining": best_fr.flags,
                "revised": revised,
                "code_repaired": code_repaired,
                "prompt_tokens": tok_in,
                "completion_tokens": tok_out,
            }

        if "M2_bayesfalsify_cvrp" in arms:
            m2_fr, m2_sp = best_fr, dict(best_sp)
            m2_in, m2_out = tok_in, tok_out
            cvrp_vetoed: List[str] = []
            run_cvrp = (
                (m2_sp.get("strategy") == "Conditional Exogeneity" or bool(m2_fr.ovb_audit_candidates))
                and m2_sp.get("strategy") in ("Conditional Exogeneity", "Difference-in-Differences", "Instrumental Variable")
                and m2_sp.get("treatments")
                and m2_sp.get("outcomes")
            )
            if run_cvrp:
                t_cols = list(m2_sp.get("treatments") or [])
                y_cols = list(m2_sp.get("outcomes") or [])
                design_set = set(m2_sp.get("instrument") or [])
                for sf in ("running_variable", "time_variable", "group_variable"):
                    if m2_sp.get(sf):
                        design_set.add(m2_sp[sf])
                excl_base = set(t_cols) | set(y_cols) | design_set
                old_ctrls = [c for c in (m2_sp.get("controls") or []) if c in df.columns and c not in excl_base]
                ovb_cols = [c["col"] for c in (m2_fr.ovb_audit_candidates or []) if c.get("col") in df.columns and c["col"] not in excl_base]
                # Prioritize existing controls + OVB candidates first so truncation never drops probed controls
                cand_cols: List[str] = []
                for c in old_ctrls + ovb_cols + [col for col in df.columns if col not in excl_base]:
                    if c not in cand_cols:
                        cand_cols.append(c)
                if cand_cols and t_cols[0] in df.columns and y_cols[0] in df.columns:
                    cvrp_msgs = build_cvrp_messages(
                        question, metadata, t_cols, y_cols, cand_cols, strategy=m2_sp.get("strategy")
                    )
                    c_txt, pt_c, ct_c = backend.generate(cvrp_msgs, max_new_tokens=max_new_tokens, temperature=0.0, n=1)[0]
                    m2_in += pt_c
                    m2_out += ct_c
                    probes = parse_cvrp_response(c_txt, valid_cols=cand_cols)
                    cvrp_res = select_controls_cvrp(df, t_cols[0], y_cols[0], probes, design_cols=design_set)
                    # Safe Delta-Merge: veto high-confidence bad controls; add high-confidence confounders;
                    # preserve unprobed old_ctrls so partial JSON output never truncates valid covariates.
                    bad_veto_set = {
                        col
                        for col, p in probes.items()
                        if (
                            p.get("role") in ("post_treatment_mediator", "collider_or_selection")
                            or p.get("affected_by_treatment")
                            or p.get("measured_after_treatment")
                        )
                        and float(p.get("confidence", 0.0)) >= 0.7
                    }
                    cvrp_vetoed = sorted(bad_veto_set | set(cvrp_res.get("vetoed") or []))
                    new_ctrls = [c for c in old_ctrls if c not in bad_veto_set]
                    for col, p in probes.items():
                        if (
                            col not in new_ctrls
                            and col not in excl_base
                            and col not in bad_veto_set
                            and p.get("role") == "pre_treatment_confounder"
                            and not p.get("affected_by_treatment")
                            and not p.get("measured_after_treatment")
                            and float(p.get("confidence", 0.0)) >= 0.75
                        ):
                            new_ctrls.append(col)
                    if new_ctrls != old_ctrls:
                        cvrp_sp = dict(m2_sp, controls=new_ctrls)
                        cvrp_fr = evaluate_hypothesis(
                            df, csv_path, cvrp_sp, best_cd, python_exe=python_exe,
                            placebo_seed=int(q_idx) + 300, scoring_mode=scoring_mode,
                        )
                        record["raw_candidates"].append({
                            "arm": "M2_cvrp",
                            "text": c_txt,
                            "spec": cvrp_sp,
                            "code": best_cd,
                            "log_likelihood": cvrp_fr.log_likelihood,
                            "e_value": cvrp_fr.e_value,
                            "calibrated_ll": cvrp_fr.calibrated_ll,
                            "components": cvrp_fr.components,
                            "flags": cvrp_fr.flags,
                            "cvrp_vetoed": cvrp_vetoed,
                            "exec_effect": cvrp_fr.exec_effect,
                            "exec_se": cvrp_fr.exec_se,
                        })
                        if cvrp_fr.log_likelihood >= m2_fr.log_likelihood - 1e-6:
                            m2_fr, m2_sp = cvrp_fr, cvrp_sp

            final_m2 = attach_exec_numbers(m2_sp, m2_fr.exec_effect, m2_fr.exec_se)
            record["arms"]["M2_bayesfalsify_cvrp"] = {
                "pred": final_m2,
                "log_likelihood": m2_fr.log_likelihood,
                "e_value": m2_fr.e_value,
                "calibrated_ll": m2_fr.calibrated_ll,
                "flags_remaining": m2_fr.flags,
                "revised": revised,
                "code_repaired": code_repaired,
                "cvrp_vetoed": cvrp_vetoed,
                "prompt_tokens": m2_in,
                "completion_tokens": m2_out,
            }

    return record


def _finalize_outputs(
    args: argparse.Namespace, q_ids: List[str], done_records: Dict[str, Dict[str, Any]]
) -> None:
    present_ids = [str(q) for q in q_ids if str(q) in done_records]
    raw_gz = args.outdir / "raw_candidates.jsonl.gz"
    with gzip.open(raw_gz, "wt", encoding="utf-8") as gf:
        for q_idx in present_ids:
            gf.write(json.dumps(done_records[q_idx], default=str) + "\n")

    summary: Dict[str, Any] = {
        "model": args.model,
        "backend": args.backend,
        "subset": args.subset,
        "question_field": args.question_field,
        "n_queries": len(present_ids),
        "arms": {},
        "paired_diffs_vs_M1": {},
    }
    eval_by_arm = {}
    for arm in args.arms:
        preds = {q_idx: done_records[q_idx]["arms"].get(arm, {}).get("pred", {}) for q_idx in present_ids}
        ev_res = evaluate_predictions(args.crb_dir, preds, auto_rescale=True)
        eval_by_arm[arm] = ev_res
        ptoks = [done_records[q_idx]["arms"].get(arm, {}).get("prompt_tokens", 0) for q_idx in present_ids]
        ctoks = [done_records[q_idx]["arms"].get(arm, {}).get("completion_tokens", 0) for q_idx in present_ids]
        summary["arms"][arm] = {
            "overall": ev_res["overall"],
            "by_strategy": ev_res["by_strategy"],
            "mean_prompt_tokens": round(float(np.mean(ptoks)), 1) if ptoks else 0.0,
            "mean_completion_tokens": round(float(np.mean(ctoks)), 1) if ctoks else 0.0,
        }

    if "M1_bayesfalsify" in eval_by_arm:
        for base_arm in args.arms:
            if base_arm == "M1_bayesfalsify":
                continue
            summary["paired_diffs_vs_M1"][base_arm] = {
                mk: paired_cluster_diff(
                    eval_by_arm["M1_bayesfalsify"]["per_item"],
                    eval_by_arm[base_arm]["per_item"],
                    mk,
                )
                for mk in ("identification_spec_correct", "strategy_correct", "controls_correct", "within_gold_ci", "null_agree")
            }

    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    for arm in args.arms:
        ov = summary["arms"][arm]["overall"]
        print(
            f"{arm:16s} | FullID={100*ov['identification_spec_correct']['mean']:5.1f}% "
            f"| Strat={100*ov['strategy_correct']['mean']:5.1f}% "
            f"| Ctrl={100*ov['controls_correct']['mean']:5.1f}% "
            f"| InCI={100*ov['within_gold_ci']['mean']:5.1f}% "
            f"| tok_out={summary['arms'][arm]['mean_completion_tokens']:.0f}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crb_dir", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("results/ecav/crb_split.json"))
    ap.add_argument("--subset", choices=["dev", "test_sealed", "all"], default="dev")
    ap.add_argument("--question_field", choices=["causal_question", "vague_question"], default="causal_question")
    ap.add_argument("--arms", nargs="+", default=["B1_pot", "B2_pot_sc", "B3_react", "M1_bayesfalsify"])
    ap.add_argument("--backend", choices=["mock", "hf", "vllm"], default="mock")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--lora_adapter", default=None)
    ap.add_argument("--scoring_mode", choices=["legacy", "evalue"], default="evalue")
    ap.add_argument("--enable_thinking", action="store_true")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--sc_k", type=int, default=3)
    ap.add_argument("--bf_k", type=int, default=2)
    ap.add_argument("--max_new_tokens", type=int, default=1100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--merge_dirs", nargs="*", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    queries = json.load(open(args.crb_dir / "causal_queries.json"))
    split = json.load(open(args.split))
    if args.subset == "dev":
        all_ids = split["dev_ids"]
    elif args.subset == "test_sealed":
        all_ids = split["test_sealed_ids"]
    else:
        all_ids = split["dev_ids"] + split["test_sealed_ids"]
    if args.limit > 0:
        all_ids = all_ids[: args.limit]

    # Merge-only mode (combine Shard 0 + Shard 1 outputs cleanly)
    if args.merge_dirs:
        merged: Dict[str, Dict[str, Any]] = {}
        for md in args.merge_dirs:
            ck = md / "checkpoint.jsonl"
            if ck.exists():
                for line in ck.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rec = json.loads(line)
                        merged[str(rec["index"])] = rec
        print(f"Merged {len(merged)} records from {len(args.merge_dirs)} shards.", flush=True)
        _finalize_outputs(args, all_ids, merged)
        return

    q_ids = [q for idx, q in enumerate(all_ids) if idx % args.num_shards == args.shard_idx]
    print(f"Shard {args.shard_idx}/{args.num_shards}: running {len(q_ids)} queries on {args.model} ({args.backend}, scoring={args.scoring_mode})", flush=True)

    if args.backend == "mock":
        backend: BaseBackend = MockBackend(args.crb_dir)
    elif args.backend == "hf":
        backend = HFBackend(
            args.model,
            load_in_4bit=args.load_in_4bit,
            enable_thinking=args.enable_thinking,
            lora_adapter=args.lora_adapter,
        )
    else:
        backend = VLLMBackend(args.model, tensor_parallel_size=args.tp, enable_thinking=args.enable_thinking)

    ckpt_path = args.outdir / "checkpoint.jsonl"
    done_records: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_records[str(rec["index"])] = rec
        print(f"Resumed {len(done_records)} completed queries from checkpoint.", flush=True)

    t0 = time.time()
    with ckpt_path.open("a", encoding="utf-8") as ck_f:
        for i, q_idx in enumerate(q_ids):
            if str(q_idx) in done_records:
                continue
            try:
                rec = run_single_query(
                    str(q_idx),
                    queries[str(q_idx)],
                    args.crb_dir,
                    backend,
                    arms=args.arms,
                    question_field=args.question_field,
                    sc_k=args.sc_k,
                    bf_k=args.bf_k,
                    max_new_tokens=args.max_new_tokens,
                    python_exe=sys.executable,
                    scoring_mode=args.scoring_mode,
                )
            except Exception as e:
                print(f"[WARN] Query {q_idx} failed: {e}", flush=True)
                rec = {
                    "index": str(q_idx),
                    "question_field": args.question_field,
                    "error": str(e)[:300],
                    "arms": {a: {"pred": {}, "prompt_tokens": 0, "completion_tokens": 0} for a in args.arms},
                    "raw_candidates": [],
                }
            done_records[str(q_idx)] = rec
            ck_f.write(json.dumps(rec, default=str) + "\n")
            ck_f.flush()
            if (i + 1) % 3 == 0 or (i + 1) == len(q_ids):
                print(f"[S{args.shard_idx} {(time.time()-t0)/60:5.1f}m] Completed {i+1}/{len(q_ids)} (q={q_idx})", flush=True)

    _finalize_outputs(args, q_ids, done_records)


if __name__ == "__main__":
    main()

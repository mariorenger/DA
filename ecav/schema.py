"""Structured schemas and robust JSON/code extraction for BayesFalsify on CRB v3."""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

VALID_STRATEGIES = [
    "RCT",
    "Conditional Exogeneity",
    "Instrumental Variable",
    "Regression Discontinuity",
    "Difference-in-Differences",
]

VALID_QUANTITIES = [
    "ATE",
    "ATT",
    "ATC",
    "LATE",
    "CATE",
    "CATT",
    "CLATE",
    "Other/Unclear",
]

STRATEGY_ALIASES = {
    "rct": "RCT",
    "randomized controlled trial": "RCT",
    "randomized experiment": "RCT",
    "conditional exogeneity": "Conditional Exogeneity",
    "selection on observables": "Conditional Exogeneity",
    "regression adjustment": "Conditional Exogeneity",
    "matching": "Conditional Exogeneity",
    "ipw": "Conditional Exogeneity",
    "ols": "Conditional Exogeneity",
    "observational": "Conditional Exogeneity",
    "observational study": "Conditional Exogeneity",
    "observational confounding": "Conditional Exogeneity",
    "observational with confounding": "Conditional Exogeneity",
    "observational with confounding variables": "Conditional Exogeneity",
    "instrumental variable": "Instrumental Variable",
    "instrumental variables": "Instrumental Variable",
    "iv": "Instrumental Variable",
    "2sls": "Instrumental Variable",
    "regression discontinuity": "Regression Discontinuity",
    "regression discontinuity design": "Regression Discontinuity",
    "rd": "Regression Discontinuity",
    "rdd": "Regression Discontinuity",
    "difference-in-differences": "Difference-in-Differences",
    "difference in differences": "Difference-in-Differences",
    "did": "Difference-in-Differences",
    "twfe": "Difference-in-Differences",
}


def strip_thinking(text: str) -> Tuple[str, str]:
    """Separate <think>...</think> reasoning trace from the final response body."""
    m = re.search(r"<think>(.*?)</think>", text, re.S)
    if m:
        think = m.group(1).strip()
        body = (text[: m.start()] + text[m.end() :]).strip()
        return think, body
    if "</think>" in text:
        parts = text.split("</think>", 1)
        return parts[0].replace("<think>", "").strip(), parts[1].strip()
    return "", text.strip()


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Robustly extract the identification JSON object from an LLM response."""
    _, body = strip_thinking(text)
    fenced_candidates: List[str] = []

    # 1. Prefer fenced ```json ... ``` blocks first
    for m in re.finditer(r"```json\s*(\{.*?\})\s*```", body, re.S | re.I):
        fenced_candidates.append(m.group(1))

    # 2. Fallback: strip ```python ... ``` blocks before balanced brace scanning
    body_no_py = re.sub(r"```python\b.*?```", "", body, flags=re.S | re.I)
    fallback_candidates: List[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(body_no_py):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start >= 0:
                    fallback_candidates.append(body_no_py[start : i + 1])
                    start = -1

    def _try_parse(raw: str) -> Optional[Dict[str, Any]]:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except Exception:
            cleaned = re.sub(r",\s*([}\]])", r"\1", raw)
            try:
                obj = json.loads(cleaned)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                return None
        return None

    # Prefer objects containing identification_output or strategy
    for pool in (fenced_candidates, fallback_candidates):
        parsed = [p for raw in reversed(pool) if (p := _try_parse(raw)) is not None]
        for obj in parsed:
            if "identification_output" in obj or "strategy" in obj:
                return obj
        if parsed:
            return parsed[0]
    return None


def extract_python_code(text: str, parsed_json: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Extract executable Python estimation code from JSON payload or fenced code blocks."""
    if isinstance(parsed_json, dict):
        ec = parsed_json.get("estimation_code")
        if isinstance(ec, dict) and isinstance(ec.get("code"), str) and ec["code"].strip():
            return ec["code"].strip()
        if isinstance(ec, str) and ec.strip():
            return ec.strip()
        if isinstance(parsed_json.get("python_code"), str) and parsed_json["python_code"].strip():
            return parsed_json["python_code"].strip()

    _, body = strip_thinking(text)
    blocks = re.findall(r"```python\s*(.*?)\s*```", body, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return None


def _as_str_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, list):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    return []


def _as_opt_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _as_opt_bool(val: Any) -> Optional[bool]:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        v = val.strip().lower()
        if v in ("true", "yes", "1"):
            return True
        if v in ("false", "no", "0"):
            return False
    return None


def normalize_spec(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize LLM identification JSON into CRB v3 OutputSchema fields."""
    if not isinstance(raw, dict):
        return {}
    payload = raw.get("identification_output") if isinstance(raw.get("identification_output"), dict) else raw

    st_raw = str(payload.get("strategy") or "").strip()
    strategy = STRATEGY_ALIASES.get(st_raw.lower(), st_raw)
    if strategy not in VALID_STRATEGIES:
        for k, v in STRATEGY_ALIASES.items():
            if k in st_raw.lower():
                strategy = v
                break

    cq_raw = str(payload.get("causal_quantity") or "").strip().upper()
    causal_quantity = cq_raw if cq_raw in VALID_QUANTITIES else payload.get("causal_quantity")

    # If SemanticRoleSpec provided pre_treatment_confounders and controls is missing, derive controls cleanly
    controls = _as_str_list(payload.get("controls"))
    roles = raw.get("variable_roles") if isinstance(raw.get("variable_roles"), dict) else payload.get("variable_roles")
    if not controls and isinstance(roles, dict):
        controls = _as_str_list(roles.get("pre_treatment_confounders"))

    # Exclude any explicitly classified post-treatment/mediator/collider variables from controls
    if isinstance(roles, dict):
        bad_roles = set(
            _as_str_list(roles.get("post_treatment_or_bad_controls"))
            + _as_str_list(roles.get("mediators_or_colliders"))
        )
        if bad_roles:
            controls = [c for c in controls if c not in bad_roles]

    treatments = _as_str_list(payload.get("treatments"))
    outcomes = _as_str_list(payload.get("outcomes"))
    # Remove accidental inclusion of treatment/outcome inside controls
    controls = [c for c in controls if c not in set(treatments) | set(outcomes)]

    out: Dict[str, Any] = {
        "strategy": strategy if strategy in VALID_STRATEGIES else None,
        "causal_quantity": causal_quantity,
        "treatments": treatments,
        "outcomes": outcomes,
        "controls": controls,
        "is_encouragement_design": _as_opt_bool(payload.get("is_encouragement_design")),
        "instrument": _as_str_list(payload.get("instrument")) or None,
        "running_variable": str(payload["running_variable"]).strip() if payload.get("running_variable") else None,
        "cutoff": _as_opt_float(payload.get("cutoff")),
        "time_variable": str(payload["time_variable"]).strip() if payload.get("time_variable") else None,
        "group_variable": str(payload["group_variable"]).strip() if payload.get("group_variable") else None,
        "effect_estimate": _as_opt_float(payload.get("effect_estimate")),
        "standard_error": _as_opt_float(payload.get("standard_error")),
    }
    if isinstance(roles, dict):
        out["_variable_roles"] = roles
    return out

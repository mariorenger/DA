"""Round 66: tabular causal questions (CauSciBench synthetic part). Registered in REVIEW.md (Round 66).

Arms: B1 pot (program-of-thought with up to two repairs), B3 pot_demo (PoT with the same retrieved annotated items as text and code),
M1 spec (retrieved annotated items, the model emits a JSON specification, hgcd.estengine computes; on failure the B1 result is used and
its tokens are counted). The evaluation frame holds the question, the dataset description and the column names (plus three data rows
for every arm); gold method, variables and effect are joined back for scoring only.

    python -m hgcd.causci --model Qwen/Qwen3-8B --set dev --arms pot spec --outdir out
    smoke without a model: python -m hgcd.causci --oracle --set dev --arms spec --outdir /tmp/cs
"""
from __future__ import annotations

import argparse, hashlib, json, os, re, subprocess, sys, tempfile, time
from typing import List, Optional

import numpy as np
import pandas as pd

from . import estengine as E

META = os.path.join(os.path.dirname(__file__), "..", "data", "causci", "synthetic_input.json")
T0 = time.time()
SPEC_KEYS = ["method", "treatment", "outcome", "controls", "instrument", "running_var", "time_var", "unit_var"]


def _log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def load_items(csv_root: str):
    items = json.load(open(META))
    for x in items:
        x["csv"] = os.path.join(csv_root, x["dataset_path"].split("csv_files/")[1])
        x["group"] = str(x["outcome_var"])
        x["gold_spec"] = dict(method=x["method"], treatment=x["treatment_var"], outcome=x["outcome_var"],
                              controls=[c.strip() for c in str(x.get("control_variables") or "").split(",") if c.strip()],
                              instrument=x.get("instrument_var"), running_var=x.get("running_var"),
                              time_var=x.get("temporal_var"), unit_var=x.get("state_var"))
    return items


def split(items, which):
    dev = lambda g: int(hashlib.md5(g.encode()).hexdigest(), 16) % 3 == 0
    sel = [x for x in items if dev(x["group"]) == (which == "dev")]
    pool = [x for x in items if x["group"] not in {y["group"] for y in sel}]
    assert not {x["group"] for x in sel} & {x["group"] for x in pool}
    return sel, pool


def frame(x) -> str:
    df = pd.read_csv(x["csv"], nrows=3)
    return (f"Question: {x['query']}\nDataset description: {x['dataset_description']}\nColumns: {', '.join(df.columns)}\n"
            f"First rows:\n{df.to_string(index=False)}")


class Retriever:
    def __init__(self, pool):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.pool = pool
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit([p["query"] + " " + p["dataset_description"] for p in pool])
        self.M = self.vec.transform([p["query"] + " " + p["dataset_description"] for p in pool])

    def get(self, x, k=2):
        s = (self.M @ self.vec.transform([x["query"] + " " + x["dataset_description"]]).T).toarray().ravel()
        return [self.pool[i] for i in np.argsort(-s, kind="stable")[:k][::-1]]


INSTR = ("Read the causal question, the dataset description and the columns, and write the formal specification of the analysis as one JSON "
         "object with keys method (one of ols, iv, did, rdd, matching, frontdoor), treatment, outcome, controls (list of column names), "
         "instrument, running_var, time_var, unit_var (null when not used). Output only the JSON.")


def spec_msgs(demos, x):
    m = []
    for d in demos:
        m += [{"role": "user", "content": INSTR + "\n\n" + frame(d)}, {"role": "assistant", "content": json.dumps(d["gold_spec"])}]
    m.append({"role": "user", "content": INSTR + "\n\n" + frame(x)})
    return m


POT = ("Write a Python program that estimates the causal effect asked for in the question. The data are already loaded as a pandas "
       "DataFrame named df (pandas, numpy, statsmodels, scipy and scikit-learn are available). Print only the estimated effect "
       "as a single number on the last line. Output the code in one ```python block.")


def pot_msgs(x, demos=None):
    m = []
    for d in demos or []:
        m += [{"role": "user", "content": POT + "\n\n" + frame(d)},
              {"role": "assistant", "content": f"Specification of the analysis: {json.dumps(d['gold_spec'])}"}]
    m.append({"role": "user", "content": POT + "\n\n" + frame(x)})
    return m


def run_code(code: str, csv: str, timeout=60) -> (Optional[float], str):
    prog = f"import pandas as pd, numpy as np\ndf = pd.read_csv({csv!r})\n" + code
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(prog)
    try:
        r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    finally:
        os.unlink(f.name)
    if r.returncode != 0:
        return None, r.stderr[-600:]
    nums = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", r.stdout.strip().split("\n")[-1] if r.stdout.strip() else "")
    return (float(nums[-1]), "") if nums else (None, "no number printed")


def code_of(t: str) -> str:
    m = re.findall(r"```python\n(.*?)```", t, re.S)
    return m[-1] if m else t


def compute(spec: dict, csv: str) -> Optional[float]:
    """Deterministic estimator for one specification; None when it does not apply."""
    try:
        df = pd.read_csv(csv)
        T, Y = spec["treatment"], spec["outcome"]
        C = [c for c in (spec.get("controls") or []) if c in df.columns and c not in (T, Y)]
        m = spec.get("method")
        if m in ("ols", "matching"):               # matching items follow OLS with controls (CPU ceiling 19/20, propensity matching 11/20)
            return E.ols(df, T, Y, C)
        if m == "iv":
            return E.iv2sls(df, T, Y, C, spec["instrument"])
        if m == "did":
            return E.twfe(df, T, Y, C, spec["unit_var"], spec["time_var"]) if spec.get("unit_var") else E.did(df, T, Y, C, spec["time_var"])
        if m == "rdd":
            return E.rdd(df, T, Y, C, spec["running_var"])
    except Exception:                               # noqa: BLE001
        return None
    return None


def within(est, gold, tol=0.05):
    return est is not None and abs(est - gold) / max(abs(gold), 1e-9) <= tol


def json_of(t: str):
    m = re.search(r"\{.*\}", t, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--outdir", required=True)
    ap.add_argument("--set", default="dev", choices=["dev", "report"])
    ap.add_argument("--arms", nargs="+", default=["pot", "spec"], choices=["pot", "pot_demo", "pot_sc", "spec"])
    ap.add_argument("--csv_root", default=None); ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--oracle", action="store_true", help="smoke: the specification is the gold one (no model)")
    ap.add_argument("--max_len", type=int, default=8192); ap.add_argument("--code_tokens", type=int, default=1500)
    ap.add_argument("--backend", default="vllm")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    root = a.csv_root
    if root is None:
        from huggingface_hub import snapshot_download
        root = os.path.join(snapshot_download("causal-nlp/causcibench", repo_type="dataset", allow_patterns=["csv_files/synthetic_data/*"]), "csv_files")
    items = load_items(root)
    ev, pool = split(items, a.set)
    if a.n:
        ev = ev[:a.n]
    ret = Retriever(pool)
    _log(f"{len(ev)} eval items, {len(pool)} pool items, {len({x['group'] for x in ev})} groups")
    rows = [dict(id=x["id"], method=x["method"], group=x["group"], gold=x["effect"]) for x in ev]
    if not a.oracle:
        from .cladder4 import Gen
        g = Gen(a.model, backend=a.backend, max_len=a.max_len)
    gen = (lambda ps, n: g.generate(ps, n)) if not a.oracle else None

    def pot(arm, with_demos):
        ps = [g.prompt(pot_msgs(x, ret.get(x) if with_demos else None)) for x in ev]
        outs = gen(ps, a.code_tokens)
        for i, (x, o) in enumerate(zip(ev, outs)):
            t, nt = o[0]; val, err = run_code(code_of(t), x["csv"])
            for rep in range(2):
                if val is not None:
                    break
                msgs = pot_msgs(x, ret.get(x) if with_demos else None) + [{"role": "assistant", "content": t},
                        {"role": "user", "content": f"The program failed: {err}\nCorrect it and output the full program again."}]
                t, n2 = gen([g.prompt(msgs)], a.code_tokens)[0][0]; nt += n2
                val, err = run_code(code_of(t), x["csv"])
            rows[i][arm] = val; rows[i]["tok_" + arm] = nt; rows[i][arm + "_raw"] = t

    def pot_sc(m=3, temp=0.7):
        """Self-consistency for program-of-thought: m sampled programs, each run (with up to two repairs when it fails), median of the valid values; tokens are summed."""
        ps = [g.prompt(pot_msgs(x, None)) for x in ev]
        outs = g.generate(ps, a.code_tokens, n=m, temperature=temp)
        for i, (x, o) in enumerate(zip(ev, outs)):
            vals, nt_all = [], 0
            for t, nt in o:
                val, err = run_code(code_of(t), x["csv"]); nt_all += nt
                for rep in range(2):
                    if val is not None:
                        break
                    msgs = pot_msgs(x, None) + [{"role": "assistant", "content": t},
                            {"role": "user", "content": f"The program failed: {err}\nCorrect it and output the full program again."}]
                    t, n2 = g.generate([g.prompt(msgs)], a.code_tokens)[0][0]; nt_all += n2
                    val, err = run_code(code_of(t), x["csv"])
                if val is not None:
                    vals.append(val)
            rows[i]["pot_sc"] = float(np.median(vals)) if vals else None
            rows[i]["tok_pot_sc"] = nt_all; rows[i]["pot_sc_n_valid"] = len(vals)

    if "pot_sc" in a.arms and not a.oracle: pot_sc()
    if "pot" in a.arms and not a.oracle: pot("pot", False)
    if "pot_demo" in a.arms and not a.oracle: pot("pot_demo", True)
    if "spec" in a.arms:
        if a.oracle:
            specs, toks, raws = [x["gold_spec"] for x in ev], [0] * len(ev), [None] * len(ev)
        else:
            outs = gen([g.prompt(spec_msgs(ret.get(x), x)) for x in ev], 600)
            specs, toks = [json_of(o[0][0]) for o in outs], [o[0][1] for o in outs]
            raws = [o[0][0] for o in outs]
        for i, (x, s) in enumerate(zip(ev, specs)):
            e = compute(s, x["csv"]) if isinstance(s, dict) else None
            rows[i]["spec_json"] = json.dumps(s) if s else None
            rows[i]["spec_engine"] = e
            rows[i]["spec_method_ok"] = bool(isinstance(s, dict) and s.get("method") == x["method"])
            rows[i]["spec_tvar_ok"] = bool(isinstance(s, dict) and s.get("treatment") == x["treatment_var"] and s.get("outcome") == x["outcome_var"])
            fb = rows[i].get("pot")
            rows[i]["spec"] = e if e is not None else fb
            rows[i]["tok_spec"] = toks[i] + (rows[i].get("tok_pot", 0) if e is None else 0)
            rows[i]["spec_raw"] = raws[i]
            from .designcheck import verify_all
            s2, ch = verify_all(s, x["csv"]) if isinstance(s, dict) else (s, False)
            e2 = compute(s2, x["csv"]) if isinstance(s2, dict) else None
            rows[i]["spec_v_engine"] = e2; rows[i]["spec_v_changed"] = bool(ch)
            rows[i]["spec_v"] = e2 if e2 is not None else fb
            rows[i]["tok_spec_v"] = toks[i] + (rows[i].get("tok_pot", 0) if e2 is None else 0)
    d = pd.DataFrame(rows)
    for arm in ("pot", "pot_demo", "pot_sc", "spec", "spec_engine", "spec_v", "spec_v_engine"):
        if arm in d: d[arm + "_ok"] = [within(e, g_) for e, g_ in zip(d[arm], d.gold)]
    d.to_csv(f"{a.outdir}/items.csv", index=False)
    summ = {c: float(d[c].mean()) for c in d.columns if c.endswith("_ok")}
    summ.update({c: float(d[c].mean()) for c in d.columns if c.startswith("tok_")})
    if "spec_method_ok" in d: summ["method_acc"] = float(d.spec_method_ok.mean()); summ["tvar_acc"] = float(d.spec_tvar_ok.mean())
    json.dump(summ, open(f"{a.outdir}/stats.json", "w"), indent=1)
    _log(json.dumps(summ))
    print(d.groupby("method")[[c for c in d.columns if c.endswith("_ok") and c not in ("spec_method_ok", "spec_tvar_ok")]].mean().round(3).to_string())


if __name__ == "__main__":
    main()

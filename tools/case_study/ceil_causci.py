"""CauSciBench synthetic part, CPU ceiling (gate): gold specification -> hgcd.estengine -> effect, compared with the gold effect.
Metric: relative error <= 5% (and <= 10%, and same sign). The language model is not involved.
    python3 -I tools/case_study/ceil_causci.py META_JSON CSV_ROOT"""
import sys, json, collections, re
sys.path.insert(0, '/home/user/DA')
import numpy as np, pandas as pd
from hgcd import estengine as E
meta = json.load(open(sys.argv[1])); root = sys.argv[2]
rows = []
for x in meta:
    try:
        df = pd.read_csv(f"{root}/{x['dataset_path'].split('csv_files/')[1]}")
    except Exception as e:
        rows.append(dict(id=x["id"], m=x["method"], err="nodata")); continue
    T, Y = x["treatment_var"], x["outcome_var"]
    C = [c.strip() for c in str(x.get("control_variables") or "").split(",") if c.strip() and c.strip() in df.columns]
    out = {}
    try:
        m = x["method"]
        if m == "ols": out["main"] = E.ols(df, T, Y, C)
        elif m == "iv": out["main"] = E.iv2sls(df, T, Y, C, x["instrument_var"])
        elif m == "did":
            out["main"] = E.twfe(df, T, Y, C, x["state_var"], x["temporal_var"]) if x.get("state_var") else E.did(df, T, Y, C, x["temporal_var"])
        elif m == "rdd": out["main"] = E.rdd(df, T, Y, C, x["running_var"])
        elif m == "matching":
            out["main"] = E.psm_att(df, T, Y, C); out["ipw"] = E.ipw_ate(df, T, Y, C); out["ols"] = E.ols(df, T, Y, C)
        elif m == "frontdoor":
            Ms = [c for c in df.columns if c not in [T, Y] + C]
            out["main"] = E.frontdoor_linear(df, T, Y, C, Ms[0]) if len(Ms) == 1 else float("nan"); out["ols"] = E.ols(df, T, Y, C)
    except Exception as e:
        out["error"] = str(e)[:80]
    g = x["effect"]
    for k, v in out.items():
        if k == "error": rows.append(dict(id=x["id"], m=x["method"], variant="main", err=v)); continue
        rel = abs(v - g) / max(abs(g), 1e-9)
        rows.append(dict(id=x["id"], m=x["method"], variant=k, est=v, gold=g, rel=rel, ok5=rel <= .05, ok10=rel <= .10, sign=np.sign(v) == np.sign(g)))
d = pd.DataFrame(rows)
print(d.groupby(["m", "variant"])[["ok5", "ok10", "sign"]].agg(["mean", "count"]).round(3).to_string())
d.to_csv("/tmp/claude-0/s/820112132341/scratchpad/ceil_causci.csv", index=False)

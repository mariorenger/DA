"""CauSciBench synthetic, floor: trivial answers within 5% of the gold effect. python3 -I tools/case_study/floor_causci.py META_JSON CSV_ROOT"""
import sys, json
import numpy as np, pandas as pd
meta = json.load(open(sys.argv[1])); root = sys.argv[2]
rows = []
for x in meta:
    df = pd.read_csv(f"{root}/{x['dataset_path'].split('csv_files/')[1]}")
    T, Y = x["treatment_var"], x["outcome_var"]
    d = df[[T, Y]].apply(pd.to_numeric, errors="coerce").dropna()
    g = x["effect"]; diff = d[Y][d[T] > d[T].median()].mean() - d[Y][d[T] <= d[T].median()].mean() if d[T].nunique() > 2 else d[Y][d[T] == 1].mean() - d[Y][d[T] == 0].mean()
    rows.append(dict(m=x["method"], zero=abs(0 - g) / abs(g) <= .05, diff=abs(diff - g) / abs(g) <= .05, grp=x["outcome_var"]))
d = pd.DataFrame(rows)
print(d.groupby("m")[["zero", "diff"]].mean().round(3).to_string()); print("all", d[["zero", "diff"]].mean().round(3).to_dict())
print("outcome-var groups:", d.grp.nunique(), "largest", d.grp.value_counts().head(3).to_dict())

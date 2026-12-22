"""Round 108: prompts for the 171 scorable CRB items (47 development, 124 sealed), specification only, no code.

    python3 tools/case_study/r108_prompts.py CRB_DIR SPLIT_JSON OUT.json.gz
Only the question, the metadata text and a column profile of the table enter a prompt; the gold files are not opened here.
"""
import gzip, json, sys
from pathlib import Path

import pandas as pd

SCHEMA = """JSON fields:
- "strategy": one of "RCT", "Conditional Exogeneity", "Instrumental Variable", "Regression Discontinuity", "Difference-in-Differences"
- "causal_quantity": one of "ATE", "ATT", "ATC", "LATE", "CATE", "CATT", "CLATE", "Other/Unclear"
  ATE: average effect over the whole eligible population. ATT: average effect on the treated (standard for difference-in-differences). ATC: average effect on the control group. LATE: effect for compliers of an instrument (standard for instrumental variables and fuzzy regression discontinuity). CATE: average effect for a subgroup or at a covariate value (standard for a sharp regression discontinuity, at the cutoff). CATT: effect on the treated within a subgroup. CLATE: effect for compliers within a subgroup.
- "treatments": list of treatment column names
- "outcomes": list of outcome column names
- "controls": list of pre-treatment covariates to adjust for; exclude the treatment, the outcome, instruments, and any variable affected by the treatment
- "instrument": list of instrument column names, for an instrumental variable design; otherwise null
- "is_encouragement_design": true if the instrument is a randomized binary encouragement, false for another instrument; otherwise null
- "running_variable": column name, and "cutoff": number, for a regression discontinuity; otherwise null
- "time_variable" and "group_variable": column names of the time index and of the unit, for difference-in-differences; otherwise null"""

SYSTEM = "You are an empirical researcher in causal inference. You choose the identification strategy and the role of every variable from the study description and the table."


def profile(df, max_cols=60):
    out = [f"{len(df)} rows, {df.shape[1]} columns. name | distinct values | missing | range or examples"]
    for c in list(df.columns)[:max_cols]:
        s = df[c]
        x = pd.to_numeric(s, errors="coerce")
        d = f"min {x.min():.4g}, median {x.median():.4g}, max {x.max():.4g}" if x.notna().sum() and x.notna().mean() >= 0.8 * s.notna().mean() else "e.g. " + ", ".join(str(v)[:20] for v in s.dropna().unique()[:4])
        out.append(f"{c} | {s.nunique()} | {100 * s.isna().mean():.0f}% | {d}")
    if df.shape[1] > max_cols:
        out.append("other columns: " + ", ".join(list(df.columns)[max_cols:max_cols + 60]))
    return "\n".join(out)


def main():
    crb, split, dst = Path(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
    q, rows = json.load(open(crb / "causal_queries.json")), []
    for part in ("dev", "test_sealed"):
        for k in split[f"{part}_ids"]:
            x = q[str(k)]
            meta = (crb / x["metadata_path"]).read_text(errors="replace").strip()
            p = profile(pd.read_csv(crb / x["data_path"], low_memory=False))
            u = (f"Question:\n{x['causal_question'].strip()}\n\nStudy description:\n{meta[:9000]}\n\nTable data.csv:\n{p[:9000]}\n\n{SCHEMA}\n\n"
                 "First reason in at most 200 words about how the treatment was assigned, which strategy identifies the effect, which quantity it identifies, and which variables are measured before the treatment. "
                 "Then give the specification as one ```json``` block with exactly these fields. Use column names exactly as written in the table.")
            rows.append(dict(id=str(k), part=part, system=SYSTEM, user=u))
    json.dump(rows, gzip.open(dst, "wt"))
    n = [len(r["user"]) for r in rows]
    print(len(rows), "prompts; characters max", max(n), "mean", sum(n) // len(n))


main()

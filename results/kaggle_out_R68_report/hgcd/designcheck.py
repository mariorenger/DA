"""Data-based design diagnostics used as a verifier of an LLM specification (Round 68, CPU).
Only the data, the treatment and the outcome are used; no label, no column name semantics."""
import numpy as np, pandas as pd


def sharp_rdd(df: pd.DataFrame, T: str, Y: str, min_levels: int = 30, tol: float = 0.97):
    """Return (running_var, cutoff, accuracy) of the best numeric column R such that the binary T is a step function of R, else None."""
    t = df[T]
    if t.nunique() != 2:
        return None
    tt = (t == t.max()).values
    best = None
    for c in df.select_dtypes("number").columns:
        if c in (T, Y) or df[c].nunique() < min_levels:
            continue
        r = df[c].values.astype(float); o = np.argsort(r, kind="stable"); ts = tt[o]
        n = len(ts); k1 = np.cumsum(ts)  # treated among the k smallest
        k = np.arange(1, n)  # split after k items: below = first k
        acc_up = (k - k1[k - 1] + (k1[-1] - k1[k - 1])) / n  # T=0 below, T=1 above
        acc_dn = (k1[k - 1] + ((n - k) - (k1[-1] - k1[k - 1]))) / n  # T=1 below, T=0 above
        i = int(np.argmax(np.maximum(acc_up, acc_dn))); a = float(max(acc_up[i], acc_dn[i]))
        if a >= tol and (best is None or a > best[2]):
            best = (c, float(np.sort(r)[i]), a)
    return best


def verify_spec(spec: dict, csv: str):
    """Design verifier: if the data show a sharp discontinuity in the assignment of the stated treatment, the design is a regression
    discontinuity whatever the specification says. Returns (spec, changed)."""
    try:
        df = pd.read_csv(csv).dropna()
        r = sharp_rdd(df, spec["treatment"], spec["outcome"])
    except Exception:  # noqa: BLE001
        return spec, False
    if r is None or (spec.get("method") == "rdd" and spec.get("running_var") == r[0]):
        return spec, False
    return dict(spec, method="rdd", running_var=r[0]), True


def two_period(spec: dict, csv: str):
    """A difference-in-differences specification with a two-valued time variable is a 2x2 design: unit fixed effects are dropped."""
    try:
        df = pd.read_csv(csv, usecols=[spec["time_var"]])
    except Exception:  # noqa: BLE001
        return spec, False
    if spec.get("method") == "did" and spec.get("unit_var") and df[spec["time_var"]].nunique() == 2:
        return dict(spec, unit_var=None), True
    return spec, False


def verify_all(spec: dict, csv: str):
    s, c1 = verify_spec(spec, csv)
    s, c2 = two_period(s, csv)
    return s, c1 or c2

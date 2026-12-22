import numpy as np, pandas as pd
from hgcd.specselect import *

rng = np.random.default_rng(0)
n = 2000


def base(**k):
    return dict(dict(strategy=CE, causal_quantity="ATE", treatments=["d"], outcomes=["y"], controls=["x"], instrument=None, running_variable=None, cutoff=None,
                     time_variable=None, group_variable=None), **k)


def cross():
    x = rng.normal(size=n); d = (x + rng.normal(size=n) > 0).astype(float)
    return pd.DataFrame(dict(x=x, d=d, y=2 * d + x + rng.normal(size=n), noise=rng.normal(size=n)))


def test_checks():
    df = cross()
    assert violations(base(), df) == ([], [])
    assert violations(base(strategy=RCT, controls=[]), df, ["x"])[1] == ["rct_unbalanced"]
    assert violations(base(strategy=RCT, controls=[]), df, ["noise"])[1] == []
    assert violations(base(strategy=IV, instrument=["noise"]), df)[1] == ["iv_weak"]
    assert violations(base(strategy=IV, instrument=["x"], controls=[]), df)[1] == []
    r = rng.uniform(-1, 1, n); q = pd.DataFrame(dict(r=r, d=(r >= 0).astype(float), y=3 * (r >= 0) + r))
    assert violations(base(strategy=RDD, controls=[], running_variable="r", cutoff=0.0), q)[1] == []
    assert violations(base(strategy=RDD, controls=[], running_variable="r", cutoff=0.7), q)[1] == ["rdd_no_jump"]
    assert violations(base(strategy=RDD, controls=[], running_variable="r", cutoff=9.0), q)[1] == ["rdd_cutoff_outside"]
    p = pd.DataFrame([(g, t) for g in range(40) for t in range(6)], columns=["g", "t"]); p["d"] = ((p.g < 20) & (p.t >= 3)).astype(float); p["a"] = (p.g < 20).astype(float)
    p["y"] = 1.5 * p.d + p.g + p.t
    assert violations(base(strategy=DID, controls=[], group_variable="g", time_variable="t"), p)[1] == []
    assert violations(base(strategy=DID, controls=[], treatments=["a"], group_variable="g", time_variable="t"), p)[1] == ["did_absorbed"]
    assert abs(estimate(base(strategy=DID, controls=[], group_variable="g", time_variable="t"), p)[0] - 1.5) < 1e-6
    assert abs(estimate(base(strategy=RDD, controls=[], running_variable="r", cutoff=0.0), q)[0] - 3) < 1e-6


def test_estimates():
    df = cross()
    assert abs(estimate(base(), df)[0] - 2) < 0.15 and raw_difference(base(), df) > 2.5
    u = rng.normal(size=n); z = rng.normal(size=n); d = z + u; f = pd.DataFrame(dict(z=z, d=d, y=2 * d + 3 * u))
    assert abs(estimate(base(strategy=IV, controls=[], instrument=["z"]), f)[0] - 2) < 0.2


def test_select():
    a, b, c = base(), base(controls=["x", "noise"]), base(strategy=RCT, controls=[])
    ok, bad = ([], []), ([], ["w"])
    assert select([c, a, a], how="V") == 1 and select([a, b], how="V") == 0
    assert select([c, a, b, a], how="C") == 1
    assert select([c, a, b], [ok, bad, ok], "D") == 2                                     # inside the voted strategy, the candidate that passes
    assert select([a, a, c], [bad, bad, ok], "D") == 2                                    # every candidate of the voted strategy fails a design check
    assert select([a, a, c], [bad, bad, bad], "D") == 0 and select([], how="V") is None
    assert canon(base(controls=["X", "noise"])) == canon(base(controls=["noise", "x"])) and agreement(a, a) == 1

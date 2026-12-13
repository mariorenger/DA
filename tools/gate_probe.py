"""CPU gate of the probe diagnostic (EVAL_2 section 4.2): the surface GBM (numbers, wording, type, graph) trained on all labelled half-A items, evaluated on the dev set.
If it exceeds 80% on dev the room for a probe is too narrow and no GPU is spent.  python3 tools/gate_probe.py"""
import re, sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from hgcd import cladder4 as c4
from hgcd.cladder import load
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
full = load("full_v1.5_default.csv")
ev, pool = c4.make_sets(full, "dev", None)            # dev (1620 anticommonsense items of half B), pool = all half-A items
def feats(df):
    P = np.array([([float(x) / 100 for x in re.findall(r"(\d+(?:\.\d+)?)%", t)][:10] + [np.nan] * 10)[:10] for t in df.prompt])
    D = np.stack([P[:, i] - P[:, j] for i in range(6) for j in range(i + 1, 6)], 1)
    return np.nan_to_num(np.hstack([P, D]), nan=-1)
q = lambda df: df.prompt.map(lambda t: re.split(r"(?<=[.?!])\s+", t.strip())[-1])
types = sorted(full.query_type.unique()); graphs = sorted(full.graph_id.unique())
cat = lambda df: np.array([[t == k for k in types] + [g == k for k in graphs] for t, g in zip(df.query_type, df.graph_id)], float)
tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3).fit(q(pool))
X = lambda df: hstack([csr_matrix(np.hstack([feats(df), cat(df)])), tf.transform(q(df))]).toarray()
y = (pool.label == "yes").astype(int)
m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0).fit(X(pool), y)
p = m.predict(X(ev)); ok = (p == (ev.label == "yes").astype(int).values)
print(f"surface GBM trained on {len(pool)} half-A items, dev n={len(ev)}: {ok.mean()*100:.1f}%  (gate: probe is run only if this is below 80%)")
print(pd.Series(ok).groupby(ev.query_type.values).mean().round(3).to_dict())

"""Round 71 analysis (registered in REVIEW.md). usage: python3 tools/analyze_r71.py <dir with hidden.npy, meta.csv, logits.csv>
Probe (L2 logistic regression on standardised last-token states) trained on half-A items, evaluated once on dev; compared with the surface GBM,
shuffled-label control, spoken yes/no and M1 stored for dev (results/cladder4/dev_q3-8b_all/merged_items.csv)."""
import sys, re, json
sys.path.insert(0, "/home/user/DA")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
from hgcd.cladder import load
rng = np.random.default_rng(0)
D = sys.argv[1]
H = np.load(f"{D}/hidden.npy").astype(np.float32); meta = pd.read_csv(f"{D}/meta.csv"); lg = pd.read_csv(f"{D}/logits.csv")
assert (meta.id.values == lg.id.values).all()
LAYERS = [12, 16, 20, 24, 28, 32, 36][:H.shape[1]]
y = (meta.label == "yes").astype(int).values
tr = (meta.split == "train").values; dv = (meta.split == "dev").values
print(f"train {tr.sum()} items ({meta[tr].story_id.nunique()} stories), dev {dv.sum()} ({meta[dv].story_id.nunique()} stories)")
spoken = (lg.logit_yes - lg.logit_no).values > 0
print(f"spoken yes/no (logits, direct-answer prompt): train {(spoken[tr] == y[tr]).mean()*100:.1f}%, dev {(spoken[dv] == y[dv]).mean()*100:.1f}%")
# choose layer and C by story-grouped CV inside half A
best = (0, None, None)
gkf = GroupKFold(5); g = meta[tr].story_id.values
for k, l in enumerate(LAYERS):
    X = H[tr][:, k]
    for C in (0.0005, 0.002, 0.01):
        acc = []
        for a, b in gkf.split(X, y[tr], g):
            sc = StandardScaler().fit(X[a]); m = LogisticRegression(C=C, max_iter=300).fit(sc.transform(X[a]), y[tr][a])
            acc.append((m.predict(sc.transform(X[b])) == y[tr][b]).mean())
        print(f"  layer {l} C={C}: CV {np.mean(acc)*100:.1f}")
        if np.mean(acc) > best[0]:
            best = (np.mean(acc), k, C)
cv_acc, k, C = best; print(f"chosen layer {LAYERS[k]}, C={C} (CV {cv_acc*100:.1f})")
sc = StandardScaler().fit(H[tr][:, k]); probe = LogisticRegression(C=C, max_iter=500).fit(sc.transform(H[tr][:, k]), y[tr])
p_dev = probe.predict(sc.transform(H[dv][:, k])); ok_p = (p_dev == y[dv]).astype(float)
print(f"PROBE dev: {ok_p.mean()*100:.2f}%")
# surface GBM on the same half-A items
full = load("full_v1.5_default.csv").set_index("id"); pr = full.loc[meta.id, "prompt"].values; qt = meta.query_type.values; gr = meta.graph_id.values
def feats(texts):
    P = np.array([([float(x) / 100 for x in re.findall(r"(\d+(?:\.\d+)?)%", t)][:10] + [np.nan] * 10)[:10] for t in texts])
    Dd = np.stack([P[:, i] - P[:, j] for i in range(6) for j in range(i + 1, 6)], 1)
    return np.nan_to_num(np.hstack([P, Dd]), nan=-1)
types = sorted(set(qt)); graphs = sorted(set(gr))
cat = np.array([[t == tt for tt in types] + [x == gg for gg in graphs] for t, x in zip(qt, gr)], float)
qs = np.array([re.split(r"(?<=[.?!])\s+", t.strip())[-1] for t in pr])
tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3).fit(qs[tr])
Xs = hstack([csr_matrix(np.hstack([feats(pr), cat])), tf.transform(qs)]).toarray()
gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0).fit(Xs[tr], y[tr])
p_gbm = gbm.predict(Xs[dv]); ok_g = (p_gbm == y[dv]).astype(float)
print(f"SURFACE GBM dev: {ok_g.mean()*100:.2f}%")
m = pd.read_csv("/home/user/DA/results/cladder4/dev_q3-8b_all/merged_items.csv").set_index("id").loc[meta[dv].id]
print(f"stored on dev: B2 {m.plain_think_ok.mean()*100:.2f}, M1 {m.ret1_ok.mean()*100:.2f}, B1 {m.plain_nothink_ok.mean()*100:.2f}")
st = meta[dv].story_id.values; u = np.unique(st); idx = {c: np.where(st == c)[0] for c in u}
def clboot(x, B=3000):
    s = [x[np.concatenate([idx[c] for c in rng.choice(u, len(u))])].mean() for _ in range(B)]
    return x.mean() * 100, np.percentile(s, 2.5) * 100, np.percentile(s, 97.5) * 100
print("H-K1 probe - GBM: %+.2f cluster [%+.2f, %+.2f] (needs >= +5.0, lower bound > 0)" % clboot(ok_p - ok_g))
print("probe - spoken yes/no: %+.2f cluster [%+.2f, %+.2f]" % clboot(ok_p - (spoken[dv] == y[dv]).astype(float)))
print("probe - B2 thinking: %+.2f cluster [%+.2f, %+.2f]" % clboot(ok_p - m.plain_think_ok.values))
print("probe - M1: %+.2f cluster [%+.2f, %+.2f]" % clboot(ok_p - m.ret1_ok.values))
# shuffled-label control, labels permuted within stories of half A, same layer and C
perm = []
gt = meta[tr].story_id.values
for _ in range(100):
    yy = y[tr].copy()
    for c in np.unique(gt):
        w = np.where(gt == c)[0]; yy[w] = yy[rng.permutation(w)]
    pm = LogisticRegression(C=C, max_iter=300).fit(sc.transform(H[tr][:, k]), yy)
    perm.append((pm.predict(sc.transform(H[dv][:, k])) == y[dv]).mean())
perm = np.array(perm)
print(f"H-K3 selectivity: probe {ok_p.mean()*100:.2f} minus mean shuffled {perm.mean()*100:.2f} = {(ok_p.mean()-perm.mean())*100:+.2f} (needs >= +10); permutations reaching the probe: {(perm >= ok_p.mean()).sum()} of 100")
# H-K2: fallback on the items the engine refuses
ref = m.ret1_raw.isna().values
print(f"engine refused {ref.sum()} dev items")
ans = np.where(ref, np.where(p_dev == 1, "yes", "no"), m.ret1.values); m1p = (ans == meta[dv].label.values).astype(float)
ansg = np.where(ref, np.where(p_gbm == 1, "yes", "no"), m.ret1.values); m1g = (ansg == meta[dv].label.values).astype(float)
print(f"M1 with probe fallback {m1p.mean()*100:.2f}, with GBM fallback {m1g.mean()*100:.2f}, with plain CoT {m.ret1_ok.mean()*100:.2f}")
print("H-K2 probe fallback - GBM fallback: %+.2f cluster [%+.2f, %+.2f]" % clboot(m1p - m1g))
dd = m1p - m1g; itm = np.percentile([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(3000)], [2.5, 97.5]) * 100
print(f"  paired item interval [{itm[0]:+.2f}, {itm[1]:+.2f}] (needs >= +1.0, lower bound > 0)")
print("by type  probe:", pd.Series(ok_p).groupby(meta[dv].query_type.values).mean().round(3).to_dict())
print("by type  GBM:  ", pd.Series(ok_g).groupby(meta[dv].query_type.values).mean().round(3).to_dict())
# by layer on dev (descriptive)
print("probe dev accuracy by layer (C chosen):", {LAYERS[j]: round(float((LogisticRegression(C=C, max_iter=300).fit(StandardScaler().fit(H[tr][:, j]).transform(H[tr][:, j]), y[tr]).predict(StandardScaler().fit(H[tr][:, j]).transform(H[dv][:, j])) == y[dv]).mean()), 3) for j in range(len(LAYERS))})

# descriptive variant (registered in the Round 71 amendments): trained on the half-A anticommonsense items only
ac = tr & (meta.question_property == "anticommonsense").values
gk = meta[ac].story_id.values; bestv = (0, None, None)
for k2, l in enumerate(LAYERS):
    X = H[ac][:, k2]
    for C2 in (0.0005, 0.002, 0.01):
        acc = []
        for a, b in GroupKFold(5).split(X, y[ac], gk):
            sc2 = StandardScaler().fit(X[a]); m2 = LogisticRegression(C=C2, max_iter=300).fit(sc2.transform(X[a]), y[ac][a])
            acc.append((m2.predict(sc2.transform(X[b])) == y[ac][b]).mean())
        if np.mean(acc) > bestv[0]:
            bestv = (np.mean(acc), k2, C2)
cvv, kv, Cv = bestv
sc2 = StandardScaler().fit(H[ac][:, kv]); pv = LogisticRegression(C=Cv, max_iter=500).fit(sc2.transform(H[ac][:, kv]), y[ac])
okv = (pv.predict(sc2.transform(H[dv][:, kv])) == y[dv]).astype(float)
_v = clboot(okv - ok_g); print(f"VARIANT trained on {ac.sum()} anticommonsense half-A items: layer {LAYERS[kv]}, C={Cv}, CV {cvv*100:.1f}, dev {okv.mean()*100:.2f}%; minus GBM: {_v[0]:+.2f} cluster [{_v[1]:+.2f}, {_v[2]:+.2f}]")

# exploratory: the same surface classifier WITHOUT the gold query-type and graph annotations (numbers and wording only), the only legitimate form of a fallback at inference
Xs2 = hstack([csr_matrix(feats(pr)), tf.transform(qs)]).toarray()
gbm2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0).fit(Xs2[tr], y[tr])
p2 = gbm2.predict(Xs2[dv]); ok_g2 = (p2 == y[dv]).astype(float)
ans2 = np.where(ref, np.where(p2 == 1, "yes", "no"), m.ret1.values); m1g2 = (ans2 == meta[dv].label.values).astype(float)
print(f"GBM without gold annotations dev: {ok_g2.mean()*100:.2f}%; M1 with this fallback {m1g2.mean()*100:.2f} (plain CoT fallback {m.ret1_ok.mean()*100:.2f}, GBM with annotations {m1g.mean()*100:.2f})")
_v = clboot(m1g2 - m.ret1_ok.values); print(f"M1 with annotation-free GBM fallback minus M1 with plain CoT fallback: {_v[0]:+.2f} cluster [{_v[1]:+.2f}, {_v[2]:+.2f}]")
print("by type, annotation-free GBM:", pd.Series(ok_g2).groupby(meta[dv].query_type.values).mean().round(3).to_dict())

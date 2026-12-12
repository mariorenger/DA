"""Sàn bề mặt của CLadder: bộ phân loại không dùng LLM, chia theo câu chuyện (GroupKFold).
Tái lập phép đo của EVAL_2 (docs/survey/phase2): trên các câu anticommonsense, đặc trưng là các số phần trăm đầu tiên,
hiệu từng cặp, loại câu hỏi, đồ thị và TF-IDF của câu hỏi cuối. Chạy: python3 tools/surface_floor.py"""
import re, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from hgcd import cladder as c
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack, csr_matrix

d = c.load("full_v1.5_default.csv")
d = d[d.question_property == "anticommonsense"].reset_index(drop=True)
y = (d.label == "yes").astype(int).values
g = d.story_id.values
print("n", len(d), "stories", len(set(g)), "yes", y.mean().round(3))

def pcts(t):
    v = [float(x) / 100 for x in re.findall(r"(\d+(?:\.\d+)?)%", t)][:10]
    return v + [np.nan] * (10 - len(v))
P = np.array([pcts(t) for t in d.prompt])
D = np.stack([P[:, i] - P[:, j] for i in range(6) for j in range(i + 1, 6)], 1)
cat = pd.get_dummies(d[["query_type", "graph_id"]]).values.astype(float)
q = d.prompt.map(lambda t: re.split(r"(?<=[.?!])\s+", t.strip())[-1])

def cv(fn):
    acc = np.zeros(len(d)); pred = np.zeros(len(d), int)
    for tr, te in GroupKFold(5).split(d, y, g):
        pred[te] = fn(tr, te)
    return pred

def gbm(tr, te, use_tfidf=True):
    X = [P, D, cat]
    if use_tfidf:
        tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3).fit(q.iloc[tr])
        Xt = np.hstack([np.nan_to_num(np.hstack(X), nan=-1)])
        A = hstack([csr_matrix(Xt[tr]), tf.transform(q.iloc[tr])]).tocsr(); B = hstack([csr_matrix(Xt[te]), tf.transform(q.iloc[te])]).tocsr()
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0).fit(A.toarray(), y[tr])
        return m.predict(B.toarray())
    Xt = np.nan_to_num(np.hstack(X), nan=-1)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0).fit(Xt[tr], y[tr]).predict(Xt[te])

def tfidf_lr(tr, te):
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3).fit(d.prompt.iloc[tr])
    return LogisticRegression(max_iter=2000).fit(tf.transform(d.prompt.iloc[tr]), y[tr]).predict(tf.transform(d.prompt.iloc[te]))

out = {}
for name, fn in [("tfidf_logreg_prompt", tfidf_lr), ("gbm_numbers_type_graph_tfidf_q", gbm), ("gbm_numbers_type_graph_no_tfidf", lambda a, b: gbm(a, b, False))]:
    p = cv(fn); ok = (p == y)
    out[name] = dict(acc=round(ok.mean() * 100, 1), by_type={t: round(ok[(d.query_type == t).values].mean() * 100, 1) for t in sorted(d.query_type.unique())})
    print(name, out[name]["acc"], out[name]["by_type"])
json.dump(out, open("results/surface_floor.json", "w"), indent=1, ensure_ascii=False)

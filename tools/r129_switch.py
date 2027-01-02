"""Baseline of Round 129 without training: the adapter is turned on only when a linear classifier on words takes the question as causal (REVIEW.md; the user's proposal, C.8). Fitted on the causal training questions of `local` (without the yes/no instruction) against every question the same model wrote, mathematics and code included, causal inference left out; no test question is used for fitting. Scores are composed from saved outputs: a question routed to the adapter takes its output after fine-tuning, the others the output before.
usage: python3 tools/r129_switch.py q3|llama talk.jsonl.gz math500.jsonl causal_queries.json      (all runs of the generator, joined by a comma; the last file: CausalReasoningBenchmark, main branch)"""
import gzip, json, sys, types; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import hgcd.alltrace as A, hgcd.selftalk as T, analyze_r126 as R, analyze_r129 as N, score_math500 as M
from r126_gate import ARMS
CAUSAL = __import__("re").compile(r"\b(causal\w*|causation|confound\w*|collider\w*|backdoor|back-door|counterfactual\w*|do-calculus)\b", 2)
if __name__ == "__main__":
    m, f = sys.argv[1:3]; C = [x["prompt"] for x in A.training(types.SimpleNamespace(**ARMS["local"]))]; W = (json.loads(l)["prompt"].split("\n" if "q3_first" in h else "\0")[0].strip() for h in f.split(",") for l in gzip.open(h, "rt")); G = sorted({x for x in W if CAUSAL.search(x) is None and 15 <= len(x) <= 1500})          # the first run of Qwen3-8B goes on with its own reasoning after the first line
    k = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2), LogisticRegression(C=10, max_iter=2000)).fit(C + G, [1] * len(C) + [0] * len(G)); on = lambda Q: k.predict(list(Q)).astype(bool)
    L = [g for g in N.LOCAL[m] if __import__("os").path.exists(g)]; B, D = (M.load(",".join(x))[0] for x in (N.BEFORE[m], L)); P = {x["unique_id"]: x for x in map(json.loads, open(sys.argv[3]))}; I = sorted(set(B) & set(D)); r = on(P[i]["problem"] for i in I); hard = np.array(["robab" in P[i]["problem"] or P[i]["subject"] == "Counting & Probability" for i in I])
    v = np.array([float((D if x else B)[i][0]) for i, x in zip(I, r)]); b = np.array([float(B[i][0]) for i in I]); print(f"{m}: {len(C)} causal and {len(G)} ordinary questions; MATH-500: {int(r.sum())} of {len(I)} taken as causal ({int(r[hard].sum())} of {int(hard.sum())} on probability or counting), {100 * v.mean():.1f}% right, minus before {R.T(N.boot(v - b))}")
    Q = json.load(open(sys.argv[4])); Q = Q if isinstance(Q, list) else list(Q.values()); real = {"CausalReasoningBenchmark": [x["causal_question"] for x in Q], "CauSciBench, question and description": [f"Question: {x['query']}\nDataset description: {x['dataset_description']}" for x in json.load(open("data/causci/synthetic_input.json"))]}
    for n, q in real.items(): print(f"  {n}: {int(on(q).sum())} of {len(q)} taken as causal (share only, the adapter has no score on this set)")
    for n in ("main", "hard"): q = [p[z]["prompt"] for p in R.P if p["set"] == n for z in "ab"]; print(f"  {n}: {int(on(q).sum())} of {len(q)} taken as causal")
    from hgcd.cladder import load; from hgcd.reader import inputs; import random
    t = load("full_v1.5_default.csv"); t["id"] = t["id"].astype(str); t = t.set_index("id"); i = list(inputs()["llama"]); random.Random(115).shuffle(i); q = t.loc[i[440:1100], "prompt"]; print(f"  CLADDER, the 660 test questions: {int(on(q).sum())} of {len(q)} taken as causal")

"""Post hoc, saved outputs of Round 128: why the fine-tuned models miss the deterministic counterfactual questions of CLADDER (120 of 660).
Recomputed = the solution sets X to a value and then works X out from its equation, with another value as the result. Consistent = the equations the model wrote, solved with X set as the model wrote, give the answer of the key. usage: python3 tools/det_cf_errors.py"""
import re, sys; sys.path[:0] = ["tools", "."]
import pandas as pd, master_table as M, stage3_runs as S3
def parse(t):
    L = [l.strip() for l in str(t).split("\n")]; eq = next((l for l in L if l.startswith("Equations:")), ""); ob = next((l for l in L if l.startswith("Observed:")), ""); ask = next((l for l in L if l.startswith("Asked:")), "")
    E = dict(re.findall(r"(\w+) = ([^;.]+)", eq)); O = {k: int(v) for k, v in re.findall(r"(\w+) = ([01])", ob)}; a = re.search(r"with (\w+) set to ([01]), is (\w+) ([01])", ask)
    return E, O, a, L
def value(v, E, O, s, d=0):
    if d > 12: raise ValueError
    if v in s: return s[v]
    if v in E: return int(bool(eval(re.sub(r"\b([A-Z]\w*)\b", lambda m: str(value(m[1], E, O, s, d + 1)), E[v]), {"__builtins__": {}})))
    return O[v]
if __name__ == "__main__":
    for m in ("q3", "llama"):
        for a in ("local", "direct3"):
            for sd in S3.RUNS[a]:
                d = M.load(dict(file=S3.path(m, a, sd, "cl660"), method=a, dataset="cl660")); d = d[d.qtype.str.contains("det")]; R = []
                for r in d.itertuples():
                    E, O, q, L = parse(r.raw)
                    if not q: R.append((r.ok, None, None)); continue
                    x, v = q[1], int(q[2]); i = next(i for i, l in enumerate(L) if l.startswith("Asked:")); re_x = any(re.match(rf"{x} = .*= {1 - v}$", l) for l in L[i + 1:])
                    try: c = ("yes" if value(q[3], E, O, {x: v}) == int(q[4]) else "no") == r.gold
                    except Exception: c = None
                    R.append((r.ok, re_x, c))
                R = pd.DataFrame(R, columns=["ok", "re", "cons"]); w = R[~R.ok]
                print(f"{m:5s} {a:8s} s{sd}: right {R.ok.sum()} of {len(R)} | wrong {len(w)}: X recomputed from its equation {int((w.re == True).sum())}, otherwise own reading gives the wrong answer {int(((w.re != True) & (w.cons == False)).sum())}, not parsed {int(w.re.isna().sum())}, rest {int(((w.re == False) & (w.cons != False)).sum())} | of the recomputed, own reading gives the right answer {int(((w.re == True) & (w.cons == True)).sum())} | recomputed among right answers {int((R[R.ok].re == True).sum())}")
    # second part, needs the questions of CLADDER from the hub: what was written wrongly, against the key's own derivation (operator of the last equation, value asked)
    from hgcd.cladder import load; Q = load("full_v1.5_default.csv"); Q["id"] = Q.id.astype(str); Q = Q.set_index("id")
    op = lambda e: "and" if " and " in e else "or" if " or " in e else "one"
    for m in ("q3", "llama"):
        for a in ("local", "direct3"):
            C, show = [], []
            for sd in S3.RUNS[a]:
                d = M.load(dict(file=S3.path(m, a, sd, "cl660"), method=a, dataset="cl660")); d = d[d.qtype.str.contains("det")]
                for r in d.itertuples():
                    E, O, q, L = parse(r.raw); g = Q.loc[r.key]; ge = [l for l in g.reasoning.split("\n") if l.startswith("Y = ")]; f = re.match(r"Y_\{X=([01])\} = ([01])", g.formal_form)
                    no_eq = "Y" not in E; wrong_op = not no_eq and op(E["Y"]) != op(ge[0]); ask = not q or (q[2], q[4]) != (f[1], f[2])
                    try: cons = ("yes" if value(q[3], E, O, {q[1]: int(q[2])}) == int(q[4]) else "no") == r.gold
                    except Exception: cons = None
                    C.append((r.ok, cons == False, no_eq, wrong_op, ask, sd, op(ge[0]), "none" if no_eq else op(E["Y"]))); show.append((r.key, sd, g.prompt.split("We know that")[-1], g.formal_form, r.raw))
            C = pd.DataFrame(C, columns=["ok", "reading", "no_eq", "wrong_op", "ask", "sd", "key", "own"]); w = C[~C.ok]; x = C[~C.ok & C.reading]
            t = lambda w: f"no equation for Y {w.no_eq.sum()}, and/or exchanged {w.wrong_op.sum()}, asked value differs {w.ask.sum()}, none of the three {(~(w.no_eq | w.wrong_op | w.ask)).sum()}"
            print(f"{m:5s} {a:8s} {len(C)} answers, wrong {len(w)}: {t(w)} | own reading gives the wrong answer {len(x)}: {t(x)} | right {C.ok.sum()}: {t(C[C.ok])}")
            print("      equation of Y in the question is `and`:", (C.key == "and").sum(), "answers, written as `or`", ((C.key == "and") & (C.own == "or")).sum(), "| is `or`:", (C.key == "or").sum(), "answers, written as `and`", ((C.key == "or") & (C.own == "and")).sum())
            if "--show" in sys.argv and (m, a) == ("q3", "local"):
                for i in x[x.sd > 0].sample(10, random_state=0).index: k, sd, p, f, raw = show[i]; print("\n##", k, "seed", sd, "|", p.strip(), "|", f); print("\n".join(l for l in raw.split("\n") if re.match("Equations|Observed|Asked|States|Let", l)))

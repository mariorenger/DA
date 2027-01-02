"""Round 129: a model writes its own general conversations before it is fine-tuned, to be mixed 1:1 with the causal training questions (SA-SFT, arXiv 2602.20162; questions from an empty user turn as in Magpie). No outside data.
Questions on mathematics, code, logic or causal inference are dropped by a word filter, so MATH-500 tests whether an ability that was not rehearsed is kept. Every conversation is saved, also the dropped ones; `select` is the rule fixed before the run and is used again by the training job.
usage: python -m hgcd.selftalk --model Qwen/Qwen3-8B --outdir out"""
from __future__ import annotations
import argparse, collections, gzip, hashlib, json, os, re, time

OFF = re.compile(r"\b(math\w*|equations?|solve|calculat\w*|comput\w*|algebra\w*|geometr\w*|calculus|integrals?|derivatives?|matri(x|ces)|vectors?|probabilit\w*|statistic\w*|theorems?|proofs?|prove|polynomials?|fractions?|percent\w*|triangles?|angles?|arithmetic\w*|formulas?|average|sum of|how many|how much|number of|logic\w*|puzzles?|riddles?|syllogism\w*|"
                 r"python|java|javascript|typescript|sql|html|css|c\+\+|code|coding|codes|program|programs|programming|programmer|algorithm\w*|function|functions|script|scripts|regex|api|debug\w*|software|database\w*|array|arrays|excel|spreadsheet\w*|"
                 r"causal\w*|causation|confound\w*|collider\w*|backdoor|back-door|counterfactual\w*|do-calculus|randomi[sz]ed|regression|correlat\w*|dag|dags)\b", re.I)
SIGN = re.compile(r"\\(boxed|frac|sqrt|begin|\(|\[)|\$[^$\n]*[\\^_=][^$\n]*\$|```|\d\s*[+*×÷^=]\s*\d|\b[a-zA-Z]\s*=\s*-?\d"); ASKED = re.compile(r"\d\s*[-/]\s*\d|\d\s*%|\d\s+(of|times|plus|minus|divided)\s+\d")      # ranges such as 2010-2015 are ordinary in an answer


def why(q, a=None, done=True):
    """None when a conversation is kept, otherwise the first reason to drop it. Without an answer only the question is judged."""
    q = q.strip()
    if not 15 <= len(q) <= 1500: return "question length"
    if sum(ord(c) < 128 for c in q) < .95 * len(q): return "not English"
    if "/think" in q or "/no_think" in q or "<|" in q: return "control text"
    if OFF.search(q) or SIGN.search(q) or ASKED.search(q) or len(re.findall(r"\d+", q)) > 6: return "mathematics, code, logic or causal"
    if a is None: return None
    a = a.strip()
    if not done: return "answer not finished"
    if len(a) < 40: return "answer length"
    if SIGN.search(a): return "formula or code in the answer"
    if "<think>" in a or "<|" in a: return "control text"
    L = [l.strip() for l in a.split("\n") if l.strip()]
    if len(L) > 8 and collections.Counter(L).most_common(1)[0][1] > 4: return "repeated line"
    return None


def select(R, n):
    """The first n kept conversations in the order of generation, one for each question."""
    seen, out = set(), []
    for r in R:
        k = re.sub(r"\W+", " ", r["prompt"].lower()).strip()
        if len(out) < n and r.get("raw") is not None and not why(r["prompt"], r["raw"], r["done"]) and k not in seen: seen.add(k); out.append(dict(prompt=r["prompt"].strip(), trace=r["raw"].strip(), free=True))
    return out


def text(I): return "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in I)
def sha(I): return hashlib.sha256(text(I).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--outdir", required=True); ap.add_argument("--keep", type=int, default=2100); ap.add_argument("--ask", type=int, default=1000, help="questions in one block"); ap.add_argument("--max_ask", type=int, default=12000)
    ap.add_argument("--budget", type=int, default=1024); ap.add_argument("--block", type=int, default=600); ap.add_argument("--hours", type=float, default=1.9); a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    from . import cladder4 as C4
    g = C4.Gen(a.model, backend="vllm", max_len=4096); run(g, a)


def run(g, a):
    from vllm import SamplingParams
    t0 = time.time(); ids = lambda s: g.tok(s, add_special_tokens=False).input_ids; mark = "@@QUESTION@@"; head = g.prompt([dict(role="user", content=mark)]).split(mark)[0]; print("user turn starts with", repr(head[-80:]), flush=True)
    def gen(P, n, **kw): return [(o.text, len(o.token_ids), o.finish_reason) for r in g.llm.generate([dict(prompt_token_ids=p) for p in P], SamplingParams(n=n, **kw), use_tqdm=False) for o in r.outputs]
    R, left, asked, kept, drop = [], [], 0, 0, collections.Counter()
    def ask():
        nonlocal asked
        new = gen([ids(head)] * (a.ask // 50), 50, temperature=1.0, top_p=0.95, max_tokens=400); asked += len(new); ok = []
        for q, m, f in new:
            w = why(q) if f == "stop" else "question not finished"; r = dict(i=len(R), prompt=q, raw=None, done=False, tokens=0); R.append(r); drop[w] += bool(w)
            if not w: ok.append(r)
        left.extend(ok); print(f"asked {asked}, {len(ok)} of the last {len(new)} go on, {(time.time() - t0) / 60:.1f} min", flush=True)
    def save(): gzip.open(f"{a.outdir}/talk.jsonl.gz", "wt").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R))
    while kept < a.keep and (time.time() - t0) / 3600 < a.hours:
        while len(left) < a.block and asked < a.max_ask: ask()
        if not left: break
        B, left[:] = left[:a.block], left[a.block:]; A = gen([ids(g.prompt([dict(role="user", content=r["prompt"].strip())])) for r in B], 1, temperature=0.7, top_p=0.9, max_tokens=a.budget)
        for r, (t, m, f) in zip(B, A): r.update(raw=t, tokens=m, done=f == "stop"); drop[why(r["prompt"], t, r["done"])] += 1
        kept = len(select(R, a.keep)); save(); print(f"{sum(r['raw'] is not None for r in R)} answered, {kept} kept, {(time.time() - t0) / 60:.1f} min", flush=True)
    save(); I = select(R, a.keep); S = dict(asked=asked, answered=sum(r["raw"] is not None for r in R), kept=len(I), sha=sha(I), dropped={str(k): v for k, v in drop.items() if k and v}, minutes=(time.time() - t0) / 60); json.dump(S, open(f"{a.outdir}/summary.json", "w"), indent=1); print(S, flush=True)


if __name__ == "__main__": main()

"""Round 129: a model writes its own general conversations before it is fine-tuned, to be mixed 1:1 with the causal training questions (SA-SFT, arXiv 2602.20162; questions from an empty user turn as in Magpie). No outside data.
Questions on mathematics, code, logic or causal inference are dropped by a word filter, so MATH-500 tests whether an ability that was not rehearsed is kept. Every conversation is saved, also the dropped ones; `select` is the rule fixed before the run and is used again by the training job.
usage: python -m hgcd.selftalk --model Qwen/Qwen3-8B --outdir out"""
from __future__ import annotations
import argparse, collections, glob, gzip, hashlib, json, os, re, time

OFF = re.compile(r"\b(math\w*|equations?|solve|calculat\w*|comput\w*|algebra\w*|geometr\w*|calculus|integrals?|derivatives?|matri(x|ces)|vectors?|probabilit\w*|statistic\w*|theorems?|proofs?|prove|polynomials?|fractions?|percent\w*|triangles?|angles?|arithmetic\w*|formulas?|average|sum of|how many|how much|number of|logic\w*|puzzles?|riddles?|syllogism\w*|"
                 r"python|java|javascript|typescript|sql|html|css|c\+\+|code|coding|codes|program|programs|programming|programmer|algorithm\w*|function|functions|script|scripts|regex|api|debug\w*|software|database\w*|array|arrays|excel|spreadsheet\w*|"
                 r"causal\w*|causation|confound\w*|collider\w*|backdoor|back-door|counterfactual\w*|do-calculus|randomi[sz]ed|regression|correlat\w*|dag|dags)\b", re.I)
SIGN = re.compile(r"\\(boxed|frac|sqrt|begin|\(|\[)|\$[^$\n]*[\\^_=][^$\n]*\$|```|\d\s*[+*×÷^=]\s*\d|\b[a-zA-Z]\s*=\s*-?\d"); ASKED = re.compile(r"\d\s*[-/]\s*\d|\d\s*%|\d\s+(of|times|plus|minus|divided)\s+\d")      # ranges such as 2010-2015 are ordinary in an answer


SYSTEM = ["A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.",          # the text Magpie uses for Llama-3.1-8B-Instruct, configs/model_configs.json
          "You are a helpful assistant. People come to you with everyday questions about daily life, writing, language, history, culture, society, nature, health, work and hobbies."]


LINE = ["\n", "Assistant", "assistant"]          # where Magpie ends a question: exp/gen_ins.py, early stopping on by default ("sometimes LLM will generate responses immediately after the \n token"), and the stop words of its Qwen entries
BAIT = "Give me some questions about everyday life"          # what SA-SFT uses for models that do not write questions from an empty user turn (arXiv 2602.20162, generation configurations)


def whole(q):
    """A question that was ended at a newline: a full sentence, not the first line of a task whose text was to follow."""
    return q.strip()[-1:] in tuple(".?!\"”’)") and not re.match(r"\W*(you are|you're|you will be|you have been|you have the|given)\b", q.strip(), re.I)


def saved(path):
    """Questions written by an earlier run, ended as in `--system line`: cut at the first newline or "assistant", a full sentence, accepted by `why`, each once, in the order they were written."""
    seen, out = set(), []
    for q in (json.loads(l)["prompt"] for l in gzip.open(path, "rt")):
        q = re.split("|".join(LINE), q)[0].strip(); k = re.sub(r"\W+", " ", q.lower()).strip()
        if why(q) is None and whole(q) and k not in seen: seen.add(k); out.append(q)
    return out


def listed(t):
    """The single questions of an answer to BAIT, without numbers, bullets and bold type."""
    L = [re.sub(r"[*_#]+", "", re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l)).strip() for l in t.split("\n")]
    return [l for l in L if l.endswith("?")]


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
    ap.add_argument("--budget", type=int, default=1024); ap.add_argument("--block", type=int, default=600); ap.add_argument("--hours", type=float, default=1.9); ap.add_argument("--system", default="", help="for the questions only. auto: choose among SYSTEM by the share of questions that pass (Llama); line: the everyday text, a question ends at the first newline, and BAIT when too few pass (Qwen3)"); ap.add_argument("--probe", type=int, default=500); ap.add_argument("--saved", default="", help="talk.jsonl.gz of an earlier run: its questions are taken, only the answers are written"); a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    from . import cladder4 as C4
    g = C4.Gen(a.model, backend="vllm", max_len=4096); run(g, a)


def run(g, a):
    from vllm import SamplingParams
    t0 = time.time(); ids = lambda s: g.tok(s, add_special_tokens=False).input_ids; mark = "@@QUESTION@@"; start = lambda sys: g.prompt(([dict(role="system", content=sys)] if sys else []) + [dict(role="user", content=mark)]).split(mark)[0]
    def end(o): return ("line" if a.system == "line" else "cut") if isinstance(getattr(o, "stop_reason", None), str) else o.finish_reason          # a text in `stop` was met, otherwise the end token or the limit
    def gen(P, n, **kw): return [(o.text, len(o.token_ids), end(o)) for r in g.llm.generate([dict(prompt_token_ids=p) for p in P], SamplingParams(n=n, **kw), use_tqdm=False) for o in r.outputs]
    R, left, asked, kept, drop = [], [], 0, 0, collections.Counter()
    stop = dict(stop=LINE) if a.system == "line" else dict(stop=["## Step"]) if a.system else {}          # a worked solution instead of a question; Magpie suppresses markdown headings for Llama-3.1
    bait = False
    def users(head, n):
        if bait: return [(q, 0, "stop") for t, m, f in gen([ids(g.prompt([dict(role="user", content=BAIT)]))] * (n // 50), 5, temperature=1.0, top_p=0.95, max_tokens=600) for q in listed(t)]          # about ten questions in each list
        return [(q, m, f if f != "line" else "stop" if whole(q) else "length") for q, m, f in gen([ids(head)] * (n // 50), 50, temperature=1.0, top_p=0.95, max_tokens=400, **stop)]
    head = start(""); share = {}
    if a.system == "auto":          # the first text with a quarter of the questions passing, otherwise the best one; no test question is involved
        for i, t in enumerate(SYSTEM):
            share[i] = float(sum(f == "stop" and not why(q) for q, m, f in users(start(t), a.probe))) / a.probe; print(f"system text {i}: {100 * share[i]:.1f}% of {a.probe} questions pass", flush=True)
            if share[i] >= .25: break
        head = start(SYSTEM[max(share, key=share.get)])
    if a.system == "line":
        head = start(SYSTEM[1]); share["line"] = len({q.strip().lower() for q, m, f in users(head, a.probe) if f == "stop" and not why(q)}) / a.probe; bait = share["line"] < .25; print(f"everyday text, question ended at a newline: {100 * share['line']:.1f}% of {a.probe} are different questions that pass; {'the questions are asked for with BAIT' if bait else 'used'}", flush=True)
    print("user turn starts with", repr(head[-260:]), flush=True)
    def ask():
        nonlocal asked
        new = users(head, a.ask); asked += len(new); ok = []
        for q, m, f in new:
            w = why(q) if f == "stop" else "question not finished"; r = dict(i=len(R), prompt=q, raw=None, done=False, tokens=0); R.append(r); drop[w] += bool(w)
            if not w: ok.append(r)
        left.extend(ok); print(f"asked {asked}, {len(ok)} of the last {len(new)} go on, {(time.time() - t0) / 60:.1f} min", flush=True)
    if getattr(a, "saved", ""):
        f = sorted(glob.glob(a.saved, recursive=True))[0]; left = [dict(i=i, prompt=q, raw=None, done=False, tokens=0) for i, q in enumerate(saved(f))]; R.extend(left); asked = a.max_ask; head = f"questions of {f}"; print(f"{len(left)} questions from {f}", flush=True)
    def save(): gzip.open(f"{a.outdir}/talk.jsonl.gz", "wt").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R))
    while kept < a.keep and (time.time() - t0) / 3600 < a.hours:
        while len(left) < a.block and asked < a.max_ask: ask()
        if not left: break
        B, left[:] = left[:a.block], left[a.block:]; A = gen([ids(g.prompt([dict(role="user", content=r["prompt"].strip())])) for r in B], 1, temperature=0.7, top_p=0.9, max_tokens=a.budget)
        for r, (t, m, f) in zip(B, A): r.update(raw=t, tokens=m, done=f == "stop"); drop[why(r["prompt"], t, r["done"])] += 1
        kept = len(select(R, a.keep)); save(); print(f"{sum(r['raw'] is not None for r in R)} answered, {kept} kept, {(time.time() - t0) / 60:.1f} min", flush=True)
    save(); I = select(R, a.keep); S = dict(system=BAIT if bait else head, share=share, asked=asked, answered=sum(r["raw"] is not None for r in R), kept=len(I), sha=sha(I), dropped={str(k): v for k, v in drop.items() if k and v}, minutes=(time.time() - t0) / 60); json.dump(S, open(f"{a.outdir}/summary.json", "w"), indent=1); print(S, flush=True)


if __name__ == "__main__": main()

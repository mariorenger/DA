"""Round 61: retrieved solved demonstrations, LLM translation and a general causal engine on CLadder v1.5 items WITH the
question sentence (full_v1.5_default.csv; the test-*.csv files of the hub lack the question, see REVIEW.md, 2026-12-05).

Design: docs/survey/phase2/EVAL_1.md section 5 (pre-registered in REVIEW.md, Round 61).
  data      anticommonsense items of full_v1.5_default.csv; story split over all 47 story_ids (numpy default_rng(0) shuffle of
            the sorted ids, first half = half A). Report set R: every anticommonsense item of half A. Demonstration pool P:
            every item, any question_property, of the stories outside half A. Pilot: 150 anticommonsense items of half B,
            demonstrations from the half-B stories that hold no pilot item.
  leakage   the evaluation frame handed to every prompt builder and to the engine holds only id, prompt and story_id
            (assert); gold columns are joined back only for scoring. The demonstration yes_if comes from the demonstration's
            own label. Retrieval uses the masked question skeleton of the evaluation prompt only.
  arms      B1 plain_nothink (CoT, forced answer); B2 plain_think (thinking, forced answer); B3 think_cap (thinking cut at a
            token cap set from the method's cost, forced answer) or think_sc (majority over m thinking samples); B4
            demo_text (the same four retrieved demonstrations solved by their gold reasoning text, no engine); M1 ret1 (one
            greedy translation, engine); M2 retK (K sampled translations, majority over engine-answered ones); M2-OOD
            retK_ood (as M2, demonstrations from other graphs only); fallback of M1, M2, M2-OOD is the B1 answer, and B1
            tokens are added to their cost. ceiling: gold JSON through the engine (no model).

    python -m hgcd.cladder4 --model Qwen/Qwen3-8B --set pilot --arms plain_think ret1 retK --outdir out
    smoke (code check only): python -m hgcd.cladder4 --model Qwen/Qwen2.5-0.5B-Instruct --set pilot --n 4 --backend hf \
        --arms plain_nothink ret1 retK demo_text --K 2 --nothink_tokens 32 --trans_tokens 64 --outdir /tmp/c4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from typing import List, Optional

import numpy as np
import pandas as pd

from .cladder import QTYPES, extract_json, load, parse_yes, threshold
from .cladder3 import INSTR3, NONNUM, demo_json3, engine3

T0 = time.time()
EVAL_COLS = ["id", "prompt", "story_id"]


def _log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


# ----------------------------------------------------------------------------- data, split, retrieval

def split_q(s: str):
    parts = re.split(r"(?<=[.!?])\s+", s.strip())
    return " ".join(parts[:-1]), parts[-1]


STOP = set("the a of is to if we when than it more less for people who would does will be by and or not in on that this there "
           "case method use correct overall likely chance larger smaller increase decrease affect positively negatively through "
           "effect observing see person did do had have has how understand what whether then".split())


def skeleton(prompt: str) -> str:
    """The question sentence with every content word that also occurs in the story replaced by V."""
    ctx, q = split_q(prompt)
    vocab = {w.lower() for w in re.findall(r"[A-Za-z]+", ctx)}
    return " ".join("V" if (w.lower() in vocab and w.lower() not in STOP) else w for w in re.findall(r"[A-Za-z]+|\S", q))


def make_sets(full: pd.DataFrame, which: str, n: Optional[int], seed: int = 0):
    """Returns (eval frame with gold, demonstration pool). which: report | pilot."""
    st = sorted(full.story_id.unique())
    rng = np.random.default_rng(0)
    rng.shuffle(st)
    A = set(st[:len(st) // 2])
    anti = full[full.question_property == "anticommonsense"]
    if which == "report":
        ev, pool = anti[anti.story_id.isin(A)], full[~full.story_id.isin(A)]
    elif which == "confirm":                  # Round 69: every half-A item that is not anticommonsense (never evaluated), pool as in the report set
        ev, pool = full[full.story_id.isin(A) & (full.question_property != "anticommonsense")], full[~full.story_id.isin(A)]
    elif which == "dev":                      # cross-fitting: the other half is the evaluation set, half A the demonstration pool
        b = anti[~anti.story_id.isin(A)]
        bst = sorted(b.story_id.unique())
        np.random.default_rng(1).shuffle(bst)
        ps, k = [], 0
        for st_ in bst:                       # the pilot stories (the same rule as the pilot) are excluded
            ps.append(st_)
            k += (b.story_id == st_).sum()
            if k >= 150:
                break
        ev, pool = b[~b.story_id.isin(ps)], full[full.story_id.isin(A)]
    else:
        b = anti[~anti.story_id.isin(A)]
        bst = sorted(b.story_id.unique())
        np.random.default_rng(1).shuffle(bst)
        ps, k = [], 0
        for s in bst:                                   # smallest set of half-B stories holding 150 anticommonsense items
            ps.append(s)
            k += (b.story_id == s).sum()
            if k >= 150:
                break
        ev = b[b.story_id.isin(ps)].sample(n=150, random_state=0)
        pool = full[~full.story_id.isin(A) & ~full.story_id.isin(ps)]
    if n:
        ev = ev.sample(n=min(n, len(ev)), random_state=seed)
    ev = ev.sort_values("id").reset_index(drop=True)
    assert all("?" in q for q in ev.prompt)
    assert not set(ev.story_id) & set(pool.story_id)
    return ev, pool.reset_index(drop=True)


class Retriever:
    def __init__(self, pool: pd.DataFrame, full: pd.DataFrame):
        from sklearn.feature_extraction.text import TfidfVectorizer
        js = [demo_json4(r, full) for r in pool.itertuples()]
        keep = [i for i, j in enumerate(js) if j is not None]
        self.pool = pool.iloc[keep].reset_index(drop=True)
        self.js = [js[i] for i in keep]
        self.sk = [skeleton(p) for p in self.pool.prompt]
        self.vec = TfidfVectorizer(ngram_range=(1, 3)).fit(self.sk)
        self.M = self.vec.transform(self.sk)

    def get(self, prompt: str, k: int = 4, exclude_graph: Optional[str] = None):
        s = (self.M @ self.vec.transform([skeleton(prompt)]).T).toarray().ravel()
        if exclude_graph is not None:
            s = np.where(self.pool.graph_id.values == exclude_graph, -1.0, s)
        idx = np.argsort(-s, kind="stable")[:k]
        return [(self.pool.prompt[i], self.js[i], self.pool.reasoning[i], self.pool.label[i]) for i in idx[::-1]]  # best last


# ----------------------------------------------------------------------------- generation backends

class Gen:
    """generate(prompts, max_new, n, temperature) -> list (per prompt) of list (per sample) of (text, n_tokens)."""

    def __init__(self, model, backend="auto", device_map="auto", load_in_4bit=False, max_len=8192, bs=4):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.bs = bs
        self.kind = None
        if backend in ("auto", "vllm"):
            # the report kernels that "stalled" had in fact run on the transformers backend, about ten times slower, after
            # vLLM failed to initialise ("Engine core initialization failed", or no vllm module): initialise with retries on
            # fresh ports, and with --backend vllm fail at once instead of falling back silently
            import gc
            import random as _random
            last = None
            for attempt in range(3):
                try:
                    os.environ["VLLM_PORT"] = str(_random.randint(20000, 45000))
                    os.environ["MASTER_PORT"] = str(_random.randint(46000, 60000))
                    from vllm import LLM
                    import torch
                    # memory settings by attempt: at 0.90 the CUDA-graph capture sometimes runs out of memory on a T4 (the same
                    # vLLM 0.34.0 worked on two report shards and failed on others); lower use first, then no graphs
                    util, eager = ((0.86, False), (0.82, True), (0.76, True))[attempt]
                    kw = dict(model=model, dtype="half", tensor_parallel_size=max(1, torch.cuda.device_count()),
                              max_model_len=max_len, gpu_memory_utilization=util, enforce_eager=eager, seed=0)
                    if load_in_4bit:
                        kw.update(quantization="bitsandbytes")
                    self.llm = LLM(**kw)
                    self.kind = "vllm"
                    break
                except Exception as e:                              # noqa: BLE001
                    last = e
                    _log(f"vllm init attempt {attempt + 1} failed ({type(e).__name__}: {str(e)[:200]})")
                    if isinstance(e, ModuleNotFoundError):
                        break
                    gc.collect()
                    time.sleep(60 * (attempt + 1))
            if self.kind is None:
                if backend == "vllm":
                    _log("vllm required and unavailable: exiting")
                    raise SystemExit(4)
                _log(f"vllm unavailable ({type(last).__name__}); using transformers")
        if self.kind is None:
            from .lm import LM
            self.lm = LM(model, device_map=device_map, load_in_4bit=load_in_4bit)
            self.kind = "hf"
        _log(f"backend {self.kind}")

    def thinking_native(self) -> bool:
        return "enable_thinking" in (getattr(self.tok, "chat_template", None) or "")

    def prompt(self, messages, thinking=False) -> str:
        kw = {"enable_thinking": bool(thinking)} if self.thinking_native() else {}
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)

    def ntok(self, s: str) -> int:
        return len(self.tok(s, add_special_tokens=False).input_ids)

    def generate(self, prompts: List[str], max_new: int, n: int = 1, temperature: float = 0.0, seed: int = 0):
        if not prompts:
            return []
        if self.kind == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(n=n, temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                                max_tokens=max_new, seed=seed)
            # watchdog: a vLLM call that does not return (three report kernels stalled for hours inside a generate call, one of them
            # with an engine that never needed more than 0.04 s) saves what exists and ends the process, so that the kernel
            # finishes with its partial output instead of being cancelled at the 12-hour limit
            import concurrent.futures as cf
            ex = cf.ThreadPoolExecutor(max_workers=1)
            fut = ex.submit(self.llm.generate, prompts, sp, use_tqdm=False)
            try:
                outs = fut.result(timeout=GEN_TIMEOUT_S)
            except cf.TimeoutError:
                _log(f"WATCHDOG: a generate call of {len(prompts)} prompts exceeded {GEN_TIMEOUT_S} s; saving and exiting")
                if HANG_HOOK["fn"] is not None:
                    try:
                        HANG_HOOK["fn"]()
                    except Exception as e:                                  # noqa: BLE001
                        _log(f"save on hang failed: {e}")
                os._exit(3)
            ex.shutdown(wait=False)
            return [[(c.text, len(c.token_ids)) for c in o.outputs] for o in outs]
        res = []
        for s in range(0, len(prompts), self.bs):
            chunk = prompts[s:s + self.bs]
            if n == 1 and temperature == 0:
                tx = self.lm.generate(chunk, max_new_tokens=max_new, batch_size=self.bs, stop="<|im_end|>")
                res += [[(t, self.ntok(t))] for t in tx]
            else:
                tx = self.lm.generate(chunk, max_new_tokens=max_new, do_sample=True, temperature=temperature, n=n,
                                      batch_size=self.bs, stop="<|im_end|>")
                res += [[(t, self.ntok(t)) for t in tx[i * n:(i + 1) * n]] for i in range(len(chunk))]
        return res


# ----------------------------------------------------------------------------- arms

ANS = "\nThink step by step, then end with Answer: yes or Answer: no."


def after_think(t: str) -> str:
    return t.split("</think>")[-1]


def answer_of(t: str, thinking: bool) -> Optional[str]:
    if thinking and "</think>" not in t:
        return None
    return parse_yes(after_think(t) if thinking else t)


def reasoned(g: Gen, prompts, max_new, thinking, n=1, temperature=0.0):
    """Reasoned answers with a forced final answer where none parses (closing an open thinking block first)."""
    outs = g.generate(prompts, max_new, n=n, temperature=temperature)
    flat = [(i, k) for i in range(len(prompts)) for k in range(len(outs[i]))]
    miss = [(i, k) for i, k in flat if answer_of(outs[i][k][0], thinking and g.thinking_native()) is None]
    if miss:
        fp = []
        for i, k in miss:
            t = outs[i][k][0]
            close = "\n</think>\n\n" if (thinking and g.thinking_native() and "</think>" not in t) else "\n\n"
            fp.append(prompts[i] + t.rstrip() + close + "Answer:")
        fo = g.generate(fp, 4)
        for (i, k), o in zip(miss, fo):
            t, nt = outs[i][k]
            close = "\n</think>\n\n" if (thinking and g.thinking_native() and "</think>" not in t) else "\n\n"
            outs[i][k] = (t + close + "Answer:" + o[0][0], nt + o[0][1])
    ans = [[parse_yes(after_think(t)) for t, _ in o] for o in outs]
    toks = [sum(nt for _, nt in o) for o in outs]
    return ans, toks, len(miss), [o[0][0][-300:] for o in outs]


ARM_COLS = ("plain_nothink", "plain_think", "think_cap", "think_sc", "demo_text", "ret1", "retK", "retK_ood", "ret1_ood", "ret1_hint", "ret_d0", "ret_d1", "ret_d2")


def with_sentinel(d: pd.DataFrame) -> pd.DataFrame:
    """An arm that ran but produced no parsable answer is written as "unparsed" (counted wrong); a missing value in an arm
    column then always means the arm did not run on that id (tools/analyze_r61.py drops only those)."""
    d = d.copy()
    for k in ARM_COLS:
        if k in d:
            d[k] = d[k].where(d[k].notna(), "unparsed")
    return d


def maj(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    c = Counter(xs).most_common()
    return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else xs[0]   # tie: the first sample's answer


def retrieved_type(demos) -> str:
    """Query type of the retrieved demonstrations by majority (ties: the most similar one, listed last); uses no label of the
    evaluation item."""
    qs = [d[1]["query"] for d in demos]
    c = Counter(qs).most_common()
    return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else qs[-1]


def translate_msgs(demos, q, hint: bool = False):
    msgs = []
    h = lambda t: f"\nThe query type is {t}." if hint else ""
    for dq, dj, _, _ in demos:
        msgs += [{"role": "user", "content": INSTR3 + "\n\n" + dq + h(dj["query"])}, {"role": "assistant", "content": json.dumps(dj)}]
    msgs.append({"role": "user", "content": INSTR3 + "\n\n" + q + (h(retrieved_type(demos)) if hint else "")})
    return msgs


def text_msgs(demos, q):
    msgs = []
    for dq, _, reas, lab in demos:
        msgs += [{"role": "user", "content": dq + ANS},
                 {"role": "assistant", "content": str(reas).strip() + f"\nAnswer: {lab}"}]
    msgs.append({"role": "user", "content": q + ANS})
    return msgs


def demo_json4(r, full) -> Optional[dict]:
    """demo_json3 plus collider_bias (no probabilities: the asked quantity is the causal effect of X on Y, zero when the
    graph has no directed path; yes_if follows the demonstration's own label)."""
    if r.query_type == "collider_bias":
        lines = [l.strip() for l in str(r.reasoning).strip().split("\n") if l.strip()]
        names = dict(re.findall(r"([A-Z][0-9]*)\s*=\s*([^;]+?)(?:;|\.$|$)", lines[0]))
        edges = [e.split("->") for e in lines[1].split(",") if "->" in e]
        m = re.search(r"\),\s*([A-Z][0-9]*)\s*=", str(r.formal_form))
        return dict(variables=names, edges=edges, unobserved=[], query="collider_bias", treatment="X", outcome="Y",
                    condition=m.group(1) if m else None, probabilities=[], threshold=0.0,
                    yes_if="less" if r.label == "yes" else "greater")
    return demo_json3(r, full)


def engine4(j: dict) -> Optional[str]:
    """engine3 plus two general rules for the selection-on-a-common-effect questions:
    collider_bias: the effect of X on Y is 0 when the graph has no directed path from X to Y;
    exp_away: P(Y | X=1, C=1) - P(Y | C=1), with P(Y | C=1) = sum_x P(X=x) P(Y | X=x, C=1) when P(X | C) is not stated
    (the estimand as CLadder defines it)."""
    import networkx as nx
    from .cladder import to_table
    from .causalengine import Oracle
    q = j.get("query")
    if q in ("collider_bias", "exp_away"):
        try:
            edges = [tuple(map(str, e)) for e in j["edges"] if len(e) == 2]
            X, Y = str(j.get("treatment", "X")), str(j.get("outcome", "Y"))
            dag = nx.DiGraph(edges)
            dag.add_nodes_from([X, Y])
            if q == "collider_bias":
                v = 0.0 if not nx.has_path(dag, X, Y) else None
            else:
                c = j.get("condition")
                if c is None:
                    return None
                orc = Oracle(dag, list(dag.nodes), to_table(j.get("probabilities")))
                a = orc.p({Y: 1}, {X: 1, c: 1})
                b = orc.p({Y: 1}, {c: 1})
                if b is None:
                    px, y1, y0 = orc.p({X: 1}, {}), a, orc.p({Y: 1}, {X: 0, c: 1})
                    b = None if None in (px, y1, y0) else px * y1 + (1 - px) * y0
                v = None if a is None or b is None else a - b
        except Exception:                                           # noqa: BLE001
            return None
        if v is None:
            return None
        big = v > float(j.get("threshold", 0.0))
        return "yes" if big == (j.get("yes_if", "greater") == "greater") else "no"
    return engine3(j)


GEN_TIMEOUT_S = 3600
HANG_HOOK = {"fn": None}
ENGINE_STATS = {"calls": 0, "timeouts": 0, "max_s": 0.0, "convention": 0}
ENGINE_MODE = {"v": 4}                      # 4: registered engine; 5: plus the flagged convention layer of hgcd/engine5.py
ENGINE_TIMEOUT_S = 20


class _EngineTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _EngineTimeout()


def run_engine(j: Optional[dict]) -> Optional[str]:
    """Engine call with a wall-clock limit: an identification that does not finish in ENGINE_TIMEOUT_S seconds is an abstention
    (the earlier report kernels stalled for hours on one translated graph without any output). Counts are kept in ENGINE_STATS."""
    import signal
    ENGINE_STATS["calls"] += 1
    t0 = time.time()
    try:
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, ENGINE_TIMEOUT_S)
        try:
            return _run_engine(j)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    except _EngineTimeout:
        ENGINE_STATS["timeouts"] += 1
        _log(f"engine timeout after {ENGINE_TIMEOUT_S}s on {json.dumps(j)[:300] if isinstance(j, dict) else j}")
        return None
    finally:
        ENGINE_STATS["max_s"] = max(ENGINE_STATS["max_s"], time.time() - t0)


def _run_engine(j: Optional[dict]) -> Optional[str]:
    """Label-free acceptance: valid JSON, a known query type, a direction for numeric types, an engine answer."""
    if not isinstance(j, dict):
        return None
    q = j.get("query")
    if q not in QTYPES:
        return None
    j = dict(j)
    if q not in NONNUM:
        if j.get("yes_if") not in ("greater", "less"):
            return None
        j["threshold"] = threshold(q)
    a = engine4(j)
    if a is None and ENGINE_MODE["v"] == 5:
        from .engine5 import convention_answer
        a = convention_answer(j)
        ENGINE_STATS["convention"] += a is not None
    return a


def pipeline(g: Gen, ret: Retriever, ev: pd.DataFrame, K: int, temp: float, max_new: int, ood_graph=None, hint: bool = False, nd: int = 4):
    prompts = [g.prompt(translate_msgs(ret.get(q, nd, None if ood_graph is None else ood_graph[i]), q, hint))
               for i, q in enumerate(ev.prompt)]
    outs = g.generate(prompts, max_new, n=K, temperature=temp if K > 1 else 0.0)
    eng, toks, info = [], [], []
    for o in outs:
        js = [extract_json(t) for t, _ in o]
        es = [run_engine(j) for j in js]
        eng.append(maj(es))
        toks.append(sum(nt for _, nt in o))
        q0 = (js[0] or {}).get("query") if isinstance(js[0], dict) else None
        info.append(dict(n_json=sum(isinstance(j, dict) for j in js), n_eng=sum(e is not None for e in es), q0=q0,
                         votes=dict(Counter(e for e in es if e)), j0=json.dumps(js[0])[:1500] if js[0] else None))
    return eng, toks, info


def boot(a, b, B=10000, seed=0, clusters=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rs = np.random.RandomState(seed)
    if clusters is None:
        idx = rs.randint(0, len(a), (B, len(a)))
        diff = (a[idx] - b[idx]).mean(1)
    else:
        cl = pd.Series(clusters)
        groups = [np.where(cl.values == c)[0] for c in cl.unique()]
        diff = []
        for _ in range(B):
            pick = np.concatenate([groups[i] for i in rs.randint(0, len(groups), len(groups))])
            diff.append((a[pick] - b[pick]).mean())
        diff = np.array(diff)
    return float((a - b).mean()), float(np.quantile(diff, .025)), float(np.quantile(diff, .975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--set", default="pilot", choices=["pilot", "report", "dev", "confirm"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--engine", type=int, choices=[4, 5], default=4, help="5 adds the flagged convention layer (exploratory, not the registered engine)")
    ap.add_argument("--arms", nargs="+", default=["plain_nothink", "plain_think", "ret1", "retK"],
                    choices=["plain_nothink", "plain_think", "think_cap", "think_sc", "demo_text", "ret1", "retK", "retK_ood", "ret1_ood", "ret1_hint", "ret_d0", "ret_d1", "ret_d2"])
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=14336)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--nothink_tokens", type=int, default=1500)
    ap.add_argument("--think_tokens", type=int, default=12288)
    ap.add_argument("--cap_tokens", type=int, default=1000)
    ap.add_argument("--sc_m", type=int, default=2)
    ap.add_argument("--gen_timeout_min", type=float, default=60, help="a vLLM generate call longer than this ends the run after a save")
    ap.add_argument("--chunk", type=int, default=60, help="items per generate call of the thinking arm (saved after each)")
    ap.add_argument("--think_hours", type=float, default=9.0, help="stop starting thinking chunks after this many hours")
    ap.add_argument("--trans_tokens", type=int, default=700)
    a = ap.parse_args()
    ENGINE_MODE["v"] = a.engine
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)

    full = load("full_v1.5_default.csv")
    gold, pool = make_sets(full, a.set, a.n)
    gold = gold.iloc[a.shard::a.n_shards].reset_index(drop=True)
    ev = gold[EVAL_COLS].copy()                                   # the only frame the model side sees
    assert list(ev.columns) == EVAL_COLS
    ood_graph = list(gold.graph_id) if ("retK_ood" in a.arms or "ret1_ood" in a.arms) else None   # used only to EXCLUDE demonstrations
    ret = Retriever(pool, full)
    _log(f"{a.set}: {len(ev)} items, {ev.story_id.nunique()} stories; pool {len(ret.pool)} demonstrations")
    g = Gen(a.model, a.backend, a.device_map, a.load_in_4bit, a.max_len, a.bs)
    res, stats = {}, {}

    def save():
        d = gold[["id", "story_id", "graph_id", "query_type", "rung", "label"]].copy()
        for k, v in res.items():
            d[k] = v
        with_sentinel(d).to_csv(f"{a.outdir}/items.csv", index=False)
        json.dump(stats, open(f"{a.outdir}/stats.json", "w"), indent=1, default=str)
    global GEN_TIMEOUT_S
    GEN_TIMEOUT_S = int(a.gen_timeout_min * 60)
    HANG_HOOK["fn"] = save

    if any(x in a.arms for x in ("plain_nothink", "ret1", "retK", "retK_ood", "ret1_ood", "ret1_hint", "ret_d0", "ret_d1", "ret_d2")):
        ans, tk, nf, raw = reasoned(g, [g.prompt([{"role": "user", "content": q + ANS}]) for q in ev.prompt],
                                    a.nothink_tokens, thinking=False)
        res.update(plain_nothink=[x[0] for x in ans], tok_plain_nothink=tk)
        stats["plain_nothink_forced"] = nf
        _log(f"B1 plain non-thinking done, forced {nf}")
        save()
    if "think_cap" in a.arms:
        ans, tk, nf, _ = reasoned(g, [g.prompt([{"role": "user", "content": q + ANS}], thinking=True) for q in ev.prompt],
                                  a.cap_tokens, thinking=True)
        res.update(think_cap=[x[0] for x in ans], tok_think_cap=tk)
        stats["think_cap_forced"] = nf
        _log(f"B3 thinking capped at {a.cap_tokens} done, forced {nf}")
        save()
    if "think_sc" in a.arms:
        ans, tk, nf, _ = reasoned(g, [g.prompt([{"role": "user", "content": q + ANS}], thinking=True) for q in ev.prompt],
                                  a.think_tokens, thinking=True, n=a.sc_m, temperature=0.6)
        res.update(think_sc=[maj(x) for x in ans], tok_think_sc=tk)
        stats["think_sc_forced"] = nf
        _log(f"B3 thinking self-consistency m={a.sc_m} done")
        save()
    if "demo_text" in a.arms:
        ans, tk, nf, _ = reasoned(g, [g.prompt(text_msgs(ret.get(q, 4), q)) for q in ev.prompt], a.nothink_tokens, thinking=False)
        res.update(demo_text=[x[0] for x in ans], tok_demo_text=tk)
        stats["demo_text_forced"] = nf
        _log(f"B4 demonstrations as text chains done, forced {nf}")
        save()
    for arm, K, og in (("ret1", 1, None), ("ret1_hint", 1, None), ("ret1_ood", 1, ood_graph), ("retK", a.K, None), ("retK_ood", a.K, ood_graph),
                       ("ret_d0", 1, None), ("ret_d1", 1, None), ("ret_d2", 1, None)):
        if arm not in a.arms:
            continue
        eng, tk, info = pipeline(g, ret, ev, K, a.temp, a.trans_tokens, og, hint=(arm == "ret1_hint"),
                                 nd=int(arm[-1]) if arm.startswith("ret_d") else 4)
        fin = [e if e is not None else p for e, p in zip(eng, res["plain_nothink"])]
        res.update({arm: fin, arm + "_raw": eng, "tok_" + arm: [x + y for x, y in zip(tk, res["tok_plain_nothink"])],
                    arm + "_info": [json.dumps(x) for x in info]})
        stats[arm + "_engine_timeouts"] = ENGINE_STATS["timeouts"]
        stats[arm + "_engine_max_s"] = round(ENGINE_STATS["max_s"], 2)
        stats[arm + "_answered"] = float(np.mean([e is not None for e in eng]))
        stats[arm + "_json_ok"] = float(np.mean([x["n_json"] > 0 for x in info]))
        stats[arm + "_qtype_ok"] = float(np.mean([x["q0"] == t for x, t in zip(info, gold.query_type)]))
        _log(f"{arm} done: engine answered {100 * stats[arm + '_answered']:.1f}%")
        save()

    if "plain_think" in a.arms:
        # the longest arm runs in chunks and is saved after every chunk, so that a stalled or cancelled kernel keeps what it
        # finished; "notrun" marks an item not reached yet (tools/analyze_r61.py reads it as a missing arm, not as a wrong answer)
        pps = [g.prompt([{"role": "user", "content": q + ANS}], thinking=True) for q in ev.prompt]
        n = len(pps)
        pa, ptok, praw = ["notrun"] * n, [0] * n, [""] * n
        stats["plain_think_forced"] = 0
        t_start = time.time()
        for st in range(0, n, a.chunk):
            if (time.time() - t_start) / 3600 > a.think_hours:
                _log(f"B2 stopped at {st} of {n} items: think_hours reached")
                break
            ans, tk, nf, raw = reasoned(g, pps[st:st + a.chunk], a.think_tokens, thinking=True)
            for j in range(len(ans)):
                pa[st + j], ptok[st + j], praw[st + j] = ans[j][0], tk[j], raw[j]
            stats["plain_think_forced"] += nf
            res.update(plain_think=list(pa), tok_plain_think=list(ptok), raw_plain_think=list(praw))
            _log(f"B2 chunk {st // a.chunk + 1} of {-(-n // a.chunk)} done, {st + len(ans)} items")
            save()
        _log(f"B2 plain thinking (last arm, longest) done, forced {stats['plain_think_forced']}")

    # scoring (gold joined back only here)
    gj = [demo_json4(r, full) for r in gold.itertuples()]
    ge = [engine4(dict(j, threshold=threshold(r.query_type))) if j else None for j, r in zip(gj, gold.itertuples())]
    res["gold_engine"] = ge
    summ = dict(n=len(gold), stories=int(gold.story_id.nunique()), backend=g.kind, stats=stats,
                ceiling_answered=float(np.mean([x is not None for x in ge])),
                ceiling_acc_when_answered=float(np.mean([x == l for x, l in zip(ge, gold.label) if x is not None])) if any(ge) else None)
    arms = [k for k in ARM_COLS if k in res]
    for k in arms:
        res[k] = [None if x == "notrun" else x for x in res[k]]               # an arm cut by think_hours counts the missing items as no answer
        ok = np.array([x == l for x, l in zip(res[k], gold.label)], float)
        summ["acc_" + k] = float(ok.mean())
        summ["parsed_" + k] = float(np.mean([x is not None for x in res[k]]))
        summ["tok_" + k] = float(np.mean(res["tok_" + k]))
        res[k + "_ok"] = ok
    for k in ("ret1", "retK", "retK_ood", "ret1_ood", "ret1_hint", "ret_d0", "ret_d1", "ret_d2"):
        if k in res:
            ans = [i for i, e in enumerate(res[k + "_raw"]) if e is not None]
            summ[k + "_acc_when_answered"] = float(np.mean([res[k + "_raw"][i] == gold.label[i] for i in ans])) if ans else None
    for m in ("ret1", "ret1_hint", "retK", "retK_ood", "ret1_ood", "ret_d0", "ret_d1", "ret_d2"):
        for b in ("plain_think", "think_cap", "think_sc", "demo_text", "plain_nothink", "ret1"):
            if m in res and b in res and m != b:
                summ[f"{m}-{b}"] = boot(res[m + "_ok"], res[b + "_ok"])
                summ[f"{m}-{b}_story"] = boot(res[m + "_ok"], res[b + "_ok"], B=2000, clusters=list(gold.story_id))
    d = gold[["id", "story_id", "graph_id", "query_type", "rung", "label"]].copy()
    for k, v in res.items():
        d[k] = v
    with_sentinel(d).to_csv(f"{a.outdir}/items.csv", index=False)
    summ["by_type"] = d.groupby("query_type")[[k + "_ok" for k in arms]].mean().round(3).to_dict()
    summ["by_rung"] = d.groupby("rung")[[k + "_ok" for k in arms]].mean().round(3).to_dict()
    json.dump(summ, open(f"{a.outdir}/summary.json", "w"), indent=1, default=str)
    _log(json.dumps({k: v for k, v in summ.items() if k not in ("by_type", "by_rung")}, default=str)[:3000])
    _log("done")


if __name__ == "__main__":
    main()

"""P1: compiled causal memory. The graph the model reads (or writes itself) is compiled by a small pretrained relation encoder into one soft token per ordered
pair of variables, prepended to the LLM input BEFORE it answers. No engine is called at inference: the engine only labels the encoder's pretraining data on CPU.

  python proposals5/p1_prefix_memory.py --selftest                       CPU, tiny random Qwen3 and Llama, under one minute
  python proposals5/p1_prefix_memory.py --gate --ckpt F.pt --steps 1200  CPU gate for the encoder (repeat to continue from F.pt); --layers 0 is the control
  python proposals5/p1_prefix_memory.py --run --model Qwen/Qwen3-8B --load_in_4bit --enc F.pt --mem graph --outdir out     GPU pilot (not run here)
"""
from __future__ import annotations

import argparse, json, math, os, random, re, sys, time
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Gate thresholds, fixed before the first gate run (balanced accuracy of "is {Z} or the empty set a valid back-door set" decoded from the frozen pair states).
GATE_IND = 0.95      # new graphs of 4 to 6 variables
GATE_OOD = 0.85      # graphs of 7 to 10 variables, never used in training
GATE_MARGIN = 0.10   # OOD gain over the same decoder with no message passing (--layers 0)


# ---------------------------------------------------------------- labels for pretraining (CPU, never used at inference)

def _closure(ch: List[List[int]], s: int) -> set:
    seen, st = set(), [s]
    while st:
        for u in ch[st.pop()]:
            if u not in seen:
                seen.add(u); st.append(u)
    return seen


def bd_valid(n: int, edges: Sequence[Tuple[int, int]], x: int, y: int, z: Optional[int]) -> bool:
    """Back-door criterion for adjustment set {z} (or empty): z is not a descendant of x, and y is not reachable from x in the graph without the arrows out of x."""
    ch = [[] for _ in range(n)]; pa = [[] for _ in range(n)]
    for a, b in edges:
        ch[a].append(b); pa[b].append(a)
    if z is not None and z in _closure(ch, x):
        return False
    for c in ch[x]:
        pa[c] = [p for p in pa[c] if p != x]
    ch[x] = []
    anc = set() if z is None else _closure(pa, z) | {z}
    todo, seen = [(x, "up")], set()
    while todo:
        v, d = todo.pop()
        if (v, d) in seen:
            continue
        seen.add((v, d))
        if v == y:
            return False
        if d == "up" and v != z:
            todo += [(p, "up") for p in pa[v]] + [(c, "down") for c in ch[v]]
        elif d == "down":
            if v != z:
                todo += [(c, "down") for c in ch[v]]
            if v in anc:
                todo += [(p, "up") for p in pa[v]]
    return True


def sample_graph(rng: random.Random, n: int, max_extra: int = 4) -> List[Tuple[int, int]]:
    o = list(range(n)); rng.shuffle(o)
    cand = [(o[i], o[j]) for i in range(n) for j in range(i + 1, n)]
    m = rng.randint(n - 2, min(len(cand), n + max_extra))
    return rng.sample(cand, m)


def make_batch(rng: random.Random, n: int, B: int, q: int = 24):
    """Adjacency [B,n,n], queries [B,q,3] (x, y, z with z = n meaning the empty set), labels [B,q] balanced as far as each graph allows, ancestor matrix."""
    A = torch.zeros(B, n, n); Q = torch.zeros(B, q, 3, dtype=torch.long); L = torch.zeros(B, q); anc = torch.zeros(B, n, n)
    for b in range(B):
        E = sample_graph(rng, n)
        for i, j in E:
            A[b, i, j] = 1
        ch = [[j for i, j in E if i == v] for v in range(n)]
        for v in range(n):
            for u in _closure(ch, v):
                anc[b, v, u] = 1
        pool = {True: [], False: []}
        for _ in range(5 * q):
            x, y = rng.sample(range(n), 2)
            z = rng.choice([v for v in range(n) if v not in (x, y)] + [None])
            pool[bd_valid(n, E, x, y, z)].append((x, y, n if z is None else z))
        for k in range(q):
            lab = k % 2 == 0
            if not pool[lab]:
                lab = not lab
            Q[b, k] = torch.tensor(rng.choice(pool[lab])); L[b, k] = float(lab)
    return A, Q, L, anc


# ---------------------------------------------------------------- relation encoder

def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class PairEncoder(nn.Module):
    """One state per ordered pair (i, j), updated by max-aggregation over intermediate nodes k with shared weights. Iterations grow with the number of nodes,
    parameters do not. Input is a soft adjacency matrix in [0,1], so uncertain edges read from text can be passed as probabilities."""

    def __init__(self, d: int = 32, layers: Optional[int] = None):
        super().__init__()
        self.d, self.layers = d, layers          # layers None: n iterations; 0: no message passing (control)
        self.init = _mlp(3, d, d)
        self.edge = nn.Linear(2, d)
        self.m1 = _mlp(2 * d, d, d)
        self.m2 = _mlp(2 * d, d, d)
        self.upd = _mlp(4 * d, 2 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, A: torch.Tensor) -> torch.Tensor:
        B, n, _ = A.shape
        both = torch.stack([A, A.transpose(1, 2)], -1)
        P0 = self.init(torch.cat([both, torch.eye(n, device=A.device).expand(B, n, n).unsqueeze(-1)], -1))
        E = self.edge(both)
        P = P0
        for _ in range(n if self.layers is None else self.layers):
            # m1[i,j] = max_k f(P[i,k], E[k,j]) ; m2[i,j] = max_k g(E[i,k], P[k,j])
            m1 = self.m1(torch.cat([P.unsqueeze(3).expand(-1, -1, -1, n, -1), E.unsqueeze(1).expand(-1, n, -1, -1, -1)], -1)).amax(2)
            m2 = self.m2(torch.cat([E.unsqueeze(3).expand(-1, -1, -1, n, -1), P.unsqueeze(1).expand(-1, n, -1, -1, -1)], -1)).amax(2)
            P = self.norm(P + self.upd(torch.cat([P, m1, m2, P0], -1)))
        return P


class RelationHeads(nn.Module):
    """Pretraining and gate only; discarded afterwards. The LLM never sees these outputs."""

    def __init__(self, d: int = 32):
        super().__init__()
        self.anc = nn.Linear(d, 1)
        self.none = nn.Parameter(torch.zeros(d))
        self.q = _mlp(6 * d, 4 * d, 1)

    def forward(self, P, Q):
        B, n, _, d = P.shape
        x, y, z = Q[..., 0], Q[..., 1], Q[..., 2]
        b = torch.arange(B, device=P.device).unsqueeze(1).expand_as(x)
        empty = z == n
        zz = torch.where(empty, x, z)
        parts = [P[b, x, y], P[b, y, x]]
        for a, c in ((x, zz), (zz, x), (zz, y), (y, zz)):
            parts.append(torch.where(empty.unsqueeze(-1), self.none, P[b, a, c]))
        return self.q(torch.cat(parts, -1)).squeeze(-1), self.anc(P).squeeze(-1)


def bal_acc(logit, lab) -> float:
    p = logit > 0
    pos, neg = lab > 0.5, lab < 0.5
    return float((p[pos].float().mean() + (~p[neg]).float().mean()) / 2)


def pair_eval(enc, heads):
    """Encoder plus head ALONE (no LLM) on the development pairs of Round 110, gold structure: E4a 0..149 and 200 larger pairs (generator seed 1; the sealed set
    is not read). This is the baseline the full system has to beat, not a result of the method."""
    from hgcd import localtrace as LT
    from hgcd.pairs import get_e4a

    def one(prompt):
        s = LT.spec_of(prompt); k = [a for a, _ in s["names"]]; n = len(k)
        A = torch.zeros(1, n, n)
        for a, b in s["edges"]:
            A[0, k.index(a), k.index(b)] = 1
        Q = torch.tensor([[[k.index("X"), k.index("Y"), n if z is None else k.index(z)] for z in s["z"]]])
        v1, v2 = (heads(enc(A), Q)[0][0] > 0).tolist()
        return LT._verdict(v1, v2, s["z"])[1]

    res = {}
    for name, P in (("e4a_0_149", get_e4a()[:150]), ("big_200", LT.big_pairs(200, 1)), ("big_r110dev_60", LT.big_pairs(60, 9001))):
        ok = [(one(x["prompt_a"]) == x["label_a"], one(x["prompt_b"]) == x["label_b"]) for x in P]
        r = dict(pair=round(sum(a and b for a, b in ok) / len(ok), 4), acc=round(sum(a + b for a, b in ok) / 2 / len(ok), 4))
        if name.startswith("big"):
            hard = [a and b for (a, b), x in zip(ok, P) if max(x["paths"]) >= 3]
            r.update(pair_3plus_paths=round(sum(hard) / len(hard), 4), n_3plus=len(hard))
        res[name] = r
    return res


def gate(args):
    torch.set_num_threads(1)
    enc, heads = PairEncoder(args.d, args.layers), RelationHeads(args.d)
    opt = torch.optim.Adam(list(enc.parameters()) + list(heads.parameters()), lr=args.lr)
    done = 0
    if args.ckpt and os.path.exists(args.ckpt):
        s = torch.load(args.ckpt, weights_only=False)
        enc.load_state_dict(s["enc"]); heads.load_state_dict(s["heads"]); opt.load_state_dict(s["opt"]); done = s["step"]
    if args.probe:                  # load an encoder, freeze it, train fresh heads: how much of the answer do its pair states already contain
        enc.load_state_dict(torch.load(args.probe, weights_only=False)["enc"]); enc.requires_grad_(False)
    rng = random.Random(100 + done); t0 = time.time(); step = 0
    while step < args.steps and time.time() - t0 < args.seconds:
        A, Q, L, anc = make_batch(rng, rng.choice((4, 5, 6)), args.bs)
        lq, la = heads(enc(A), Q)
        loss = F.binary_cross_entropy_with_logits(la, anc)          # --target closure: ancestor relation only, no back-door label
        if args.target == "backdoor" or args.probe:
            loss = loss + F.binary_cross_entropy_with_logits(lq, L)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(heads.parameters()), 5.0); opt.step(); step += 1
    done += step
    if args.ckpt:
        torch.save(dict(enc=enc.state_dict(), heads=heads.state_dict(), opt=opt.state_dict(), step=done, d=args.d, layers=args.layers), args.ckpt)
    out = dict(steps=done, loss=round(float(loss), 4) if step else None, layers=args.layers, params_encoder=sum(p.numel() for p in enc.parameters()))
    if args.eval:
        with torch.no_grad():
            ev = random.Random(999)          # graphs of the evaluation stream are drawn independently of the training stream
            for n in (4, 6, 7, 8, 10):
                lq_, lab_, an_ = [], [], []
                for _ in range(4):
                    A, Q, L, anc = make_batch(ev, n, 64)
                    lq, la = heads(enc(A), Q); lq_.append(lq); lab_.append(L); an_.append(((la > 0) == (anc > 0.5)).float().mean())
                out[f"n{n}"] = dict(backdoor_bal_acc=round(bal_acc(torch.cat(lq_), torch.cat(lab_)), 4), ancestor_acc=round(float(sum(an_) / len(an_)), 4))
            out["encoder_alone_pairs"] = pair_eval(enc, heads)
    print(json.dumps(out))


# ---------------------------------------------------------------- the prefix in front of the LLM

class MemoryProjector(nn.Module):
    """token(i,j) = proj(P[i,j]) + e(sym_i) + R(e(sym_j)), e = the frozen input embedding of the symbol the model itself uses for the variable (binding by name)."""

    def __init__(self, d: int, hidden: int, rank: int = 64):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, rank), nn.GELU(), nn.Linear(rank, hidden))
        self.role = nn.Sequential(nn.Linear(hidden, rank, bias=False), nn.Linear(rank, hidden, bias=False))
        self.log_scale = nn.Parameter(torch.tensor(-3.0))

    def forward(self, P, sym):               # P [n,n,d], sym [n,H]
        n = sym.shape[0]
        i, j = torch.nonzero(~torch.eye(n, dtype=torch.bool), as_tuple=True)
        return sym[i] + self.role(sym[j]) + self.log_scale.exp() * self.proj(P[i, j])


class CausalMemoryLM(nn.Module):
    """base: a HuggingFace causal LM (Qwen3ForCausalLM, LlamaForCausalLM). Nothing inside the base is patched: the memory enters through inputs_embeds, so with
    graphs=None the module is exactly the base model. mode graph: the given graph; const: same number of tokens, empty graph (no information, same parameters);
    off: no prefix."""

    def __init__(self, base, encoder: PairEncoder, mode: str = "graph"):
        super().__init__()
        self.base, self.enc, self.mode = base, encoder.eval().requires_grad_(False), mode
        emb = base.get_input_embeddings()
        self.projector = MemoryProjector(encoder.d, emb.weight.shape[1])
        self.projector.to(emb.weight.device)
        self.enc.to(emb.weight.device)

    def memory(self, graph) -> torch.Tensor:
        """graph = (soft adjacency [n,n], list of n lists of token ids, one list per variable symbol)."""
        A, syms = graph
        emb = self.base.get_input_embeddings()
        dev = emb.weight.device
        A = A.to(dev).float()
        if self.mode == "const":
            A = torch.zeros_like(A)
        P = self.enc(A[None])[0]
        e = torch.stack([emb(torch.tensor(s, device=dev)).detach().float().mean(0) for s in syms])
        return self.projector(P.float(), e)

    def assemble(self, input_ids, attention_mask, graphs, side: str = "right"):
        emb = self.base.get_input_embeddings()
        rows = []
        for b in range(input_ids.shape[0]):
            text = emb(input_ids[b][attention_mask[b].bool()])
            m = text[:0] if graphs[b] is None else self.memory(graphs[b]).to(text.dtype)    # None: nothing could be read, no prefix
            rows.append((torch.cat([m, text]), m.shape[0]))
        T = max(r.shape[0] for r, _ in rows)
        E = rows[0][0].new_zeros(len(rows), T, rows[0][0].shape[1])
        M = attention_mask.new_zeros(len(rows), T)
        for b, (r, _) in enumerate(rows):
            sl = slice(0, r.shape[0]) if side == "right" else slice(T - r.shape[0], T)
            E[b, sl] = r; M[b, sl] = 1
        return E, M, [k for _, k in rows]

    def forward(self, input_ids, attention_mask=None, labels=None, graphs=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if graphs is None or self.mode == "off":
            return self.base(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
        E, M, k = self.assemble(input_ids, attention_mask, graphs)
        lab = None
        if labels is not None:
            lab = input_ids.new_full(M.shape, -100)                              # memory positions are never targets
            for b in range(len(k)):
                real = labels[b][attention_mask[b].bool()]
                lab[b, k[b]:k[b] + real.shape[0]] = real
        pos = (M.cumsum(-1) - 1).clamp(min=0)
        return self.base(inputs_embeds=E, attention_mask=M, position_ids=pos, labels=lab, use_cache=False)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, graphs=None, **kw):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if graphs is None or self.mode == "off":
            return self.base.generate(input_ids=input_ids, attention_mask=attention_mask, **kw)[:, input_ids.shape[1]:]
        E, M, _ = self.assemble(input_ids, attention_mask, graphs, side="left")
        return self.base.generate(inputs_embeds=E, attention_mask=M, **kw)      # new tokens only


# ---------------------------------------------------------------- reading the graph the model wrote (no gold, no engine)

def parse_written_graph(text: str):
    """From the first two lines of the model's own derivation: 'Let X = a; V1 = b; ...; Y = c.' and 'V1->X,X->Y'. Returns (adjacency, symbols) or None."""
    L = [x.strip() for x in str(text).strip().split("\n") if x.strip()]
    if len(L) < 3 or not L[0].startswith("Let "):                  # a third line proves the edge line was not cut by the token budget
        return None
    syms = list(dict.fromkeys(re.findall(r"\b(X|Y|V\d+) = ", L[0])))
    E = re.findall(r"\b(X|Y|V\d+)->(X|Y|V\d+)\b", L[1])
    if "X" not in syms or "Y" not in syms or not E or any(a not in syms or b not in syms for a, b in E):
        return None
    A = torch.zeros(len(syms), len(syms))
    for a, b in E:
        A[syms.index(a), syms.index(b)] = 1
    return A, syms


@torch.no_grad()
def edge_probs(model, tok, context: str, names: Sequence[str]) -> torch.Tensor:
    """For a text without an explicit graph: P(edge i->j) from the yes/no logits of the model, one question per ordered pair. Experimental, not gated."""
    y, no = tok.encode(" yes", add_special_tokens=False)[-1], tok.encode(" no", add_special_tokens=False)[-1]
    n = len(names); A = torch.zeros(n, n)
    for i in range(n):
        for j in range(n):
            if i != j:
                q = f"{context}\nQuestion: does {names[i]} directly cause {names[j]}? Answer yes or no.\nAnswer:"
                ids = torch.tensor([tok.encode(q)], device=next(model.parameters()).device)
                lg = model(input_ids=ids, use_cache=False).logits[0, -1]
                A[i, j] = torch.softmax(lg[[y, no]].float(), 0)[0]
    return A


# ---------------------------------------------------------------- selftest

def _tiny(kind: str):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
    kw = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
              pad_token_id=0, bos_token_id=None, eos_token_id=None, attention_dropout=0.0)
    torch.manual_seed(0)
    if kind == "qwen3":
        return Qwen3ForCausalLM(Qwen3Config(head_dim=16, **kw)).eval()
    return LlamaForCausalLM(LlamaConfig(**kw)).eval()


def _G(edges, n):
    A = torch.zeros(n, n)
    for i, j in edges:
        A[i, j] = 1
    return A


MEM_DROPOUT = 0.4       # share of training examples without a prefix, so that the first pass (no prefix) is a trained configuration


def selftest_lora():
    """The wrapping used by run(): LoRA on the tiny model, gradients reach LoRA and projector, a batch that mixes a missing graph with a graph works."""
    from peft import LoraConfig, get_peft_model
    base = get_peft_model(_tiny("llama"), LoraConfig(r=2, lora_alpha=4, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m = CausalMemoryLM(base, PairEncoder(16))
    m.train(); m.enc.eval()
    ids = torch.randint(20, 100, (2, 8), generator=torch.Generator().manual_seed(5))
    g = (_G([(0, 1)], 3), [[5], [6], [7]])
    for graphs in ([None, g], [None, None]):
        m.zero_grad()
        m(ids, labels=ids.clone(), graphs=graphs).loss.backward()
        lo = sum(float(p.grad.abs().sum()) for n, p in m.base.named_parameters() if "lora_" in n and p.grad is not None)
        assert lo > 0 and all(p.grad is None for n, p in m.base.named_parameters() if "lora_" not in n)
    m.zero_grad(); m(ids, labels=ids.clone(), graphs=[None, g]).loss.backward()
    assert sum(float(p.grad.abs().sum()) for p in m.projector.parameters()) > 0
    m.eval(); m.base.gradient_checkpointing_disable()
    out = m.generate(ids, graphs=[None, g], max_new_tokens=4, do_sample=False, pad_token_id=0)
    assert out.shape == (2, 4)
    print("[7] LoRA-wrapped model: gradient reaches LoRA and projector, mixed batch [no graph, graph] trains and generates")


def selftest():
    torch.set_num_threads(1); t0 = time.time()
    # 0. labels of the pretraining stream equal the repository's back-door rule (the rule is used on CPU for labels only)
    from hgcd.causalengine2 import backdoor_valid
    rng = random.Random(1); m = 0
    for _ in range(300):
        n = rng.randint(3, 9); E = sample_graph(rng, n); x, y = rng.sample(range(n), 2)
        z = rng.choice([v for v in range(n) if v not in (x, y)] + [None])
        g = [(f"n{a}", f"n{b}") for a, b in E]
        assert bd_valid(n, E, x, y, z) == backdoor_valid(g, f"n{x}", f"n{y}", [] if z is None else [f"n{z}"]); m += 1
    print(f"[0] fast back-door labels equal hgcd.causalengine2.backdoor_valid on {m} random cases")
    torch.manual_seed(0)
    enc = PairEncoder(16)
    syms = [[5], [6], [7, 8], [9]]
    edges = [(0, 3), (1, 0), (1, 3)]
    ids = torch.randint(20, 120, (1, 12), generator=torch.Generator().manual_seed(3))
    for kind in ("qwen3", "llama"):
        base = _tiny(kind)
        ref = base(input_ids=ids).logits.clone()
        m = CausalMemoryLM(base, enc).eval()
        with torch.no_grad():
            off = m(ids).logits
            f = lambda E, s=syms: m(ids, graphs=[(_G(E, 4), s)]).logits[:, -ids.shape[1]:]
            on, cut, rev = f(edges), f(edges[1:]), f([(3, 0)] + edges[1:])
        d = lambda a, b: float((a - b).abs().max())
        assert d(off, ref) == 0.0
        assert d(on, ref) > 1e-4 and d(on, cut) > 1e-6 and d(on, rev) > 1e-6
        print(f"[1] {kind}: module off equals base (max diff {d(off, ref):.1e}); memory on {d(on, ref):.2e}; delete one edge {d(on, cut):.2e}; reverse one edge {d(on, rev):.2e}")
        # permutation of the variables (graph and names together) permutes the memory tokens and nothing else
        perm = [2, 0, 3, 1]
        A = _G(edges, 4)
        with torch.no_grad():
            t1 = m.memory((A, syms)); t2 = m.memory((A[perm][:, perm], [syms[p] for p in perm]))
        key = lambda t: t[torch.argsort(t[:, 0])]
        assert t1.shape == (12, 64) and float((key(t1) - key(t2)).abs().max()) < 1e-4
        print(f"[2] {kind}: renumbering variables permutes the {t1.shape[0]} memory tokens (max diff {float((key(t1) - key(t2)).abs().max()):.1e})")
        with torch.no_grad():
            big = m.memory((_G([(i, i + 1) for i in range(9)], 10), [[5 + i] for i in range(10)]))
        assert big.shape == (90, 64) and torch.isfinite(big).all()
        # cached greedy generation equals recomputation from scratch, and left padding in a batch does not change a row
        g = [(A, syms)]
        out = m.generate(ids, graphs=g, max_new_tokens=5, do_sample=False, pad_token_id=0)
        seq = ids.clone()
        with torch.no_grad():
            for _ in range(5):
                seq = torch.cat([seq, m(seq, graphs=g).logits[:, -1].argmax(-1, keepdim=True)], 1)
        assert torch.equal(out, seq[:, ids.shape[1]:])
        two = torch.cat([ids, ids])
        out2 = m.generate(two, graphs=[g[0], (_G([(0, 1)], 3), syms[:3])], max_new_tokens=5, do_sample=False, pad_token_id=0)
        assert torch.equal(out2[0], out[0])
        print(f"[3] {kind}: n=10 gives 90 tokens; cached generate equals full recomputation; batched left padding leaves row 0 unchanged")
        # gradients, with gradient checkpointing as used on a T4
        for p in base.parameters():
            p.requires_grad_(False)
        base.gradient_checkpointing_enable(); base.train(); m.train(); m.enc.eval()
        lab = ids.clone(); lab[:, :6] = -100
        loss = m(ids, labels=lab, graphs=g).loss
        loss.backward()
        gp = sum(float(p.grad.abs().sum()) for p in m.projector.parameters() if p.grad is not None)
        assert gp > 0 and all(p.grad is None for p in base.parameters()) and all(p.grad is None for p in m.enc.parameters())
        print(f"[4] {kind}: gradient checkpointing on, loss {float(loss):.3f}, projector grad sum {gp:.2e}, frozen base and encoder have no gradient")
    # [5] the core claim in miniature: the answer depends on a fact that exists ONLY in the memory (identical text), is it readable by a frozen LLM?
    torch.manual_seed(0); rng = random.Random(0)
    base = _tiny("qwen3")
    for p in base.parameters():
        p.requires_grad_(False)
    m = CausalMemoryLM(base, PairEncoder(16))
    text = torch.tensor([[30, 31, 32, 33]]); YES, NO = 40, 41

    def batch(k):
        gs, lab = [], []
        for i in range(k):
            y = i % 2
            E = [(0, 1)] if y else [(1, 0)]          # arrow direction between the first two variables
            E += rng.sample([(2, 0), (2, 1), (0, 2), (1, 2)], 1)
            gs.append((_G(E, 3), [[5], [6], [7]])); lab.append(y)
        return gs, torch.tensor(lab)

    opt = torch.optim.Adam(m.projector.parameters(), lr=1e-2)

    def logits(gs):
        x = text.repeat(len(gs), 1)
        return m(x, graphs=gs).logits[:, -1][:, [NO, YES]]

    for step in range(120):
        gs, y = batch(8)
        loss = F.cross_entropy(logits(gs), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step > 20 and float(loss) < 0.02:
            break
    with torch.no_grad():
        gs, y = batch(64)
        acc = float((logits(gs).argmax(-1) == y).float().mean())
        swap = [gs[i ^ 1] for i in range(len(gs))]      # every question receives a memory of the opposite class
        acc_swap = float((logits(swap).argmax(-1) == y).float().mean())
    assert acc >= 0.9 and acc_swap <= 0.1
    print(f"[5] frozen tiny LLM, identical text, graph only in memory: accuracy {acc:.3f}, with the memory of the other class {acc_swap:.3f} ({step + 1} steps)")
    # [6] the graph is read back from the model's own two lines, no gold structure
    A, s = parse_written_graph("Let X = rain; V1 = mud; Y = slip.\nX->V1,V1->Y\nMethod 1")
    assert s == ["X", "V1", "Y"] and A.sum() == 2 and A[0, 1] == 1 and A[1, 2] == 1 and parse_written_graph("no graph here") is None
    assert parse_written_graph("Let X = rain; V1 = mud; Y = slip.\nX->V1,V1") is None        # edge line cut off: rejected, not silently shortened
    print("[6] written-graph parser ok, a cut edge line is rejected")
    selftest_lora()
    print(f"selftest passed in {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- GPU pilot (not run in this round)

def run(a):
    """QLoRA r16 plus projector on the Round 110 local derivations; test is two-pass: the model writes names and edges, the memory is compiled from those lines."""
    import numpy as np
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from hgcd import localtrace as LT
    from hgcd.cladder import parse_yes
    from hgcd.cladder4 import ANS
    from hgcd.pairs import get_e4a
    random.seed(a.seed); torch.manual_seed(a.seed); os.makedirs(a.outdir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16) if a.load_in_4bit else None
    base = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=q, torch_dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa")
    if q:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    base = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    s = torch.load(a.enc, weights_only=False)
    enc = PairEncoder(s["d"], s["layers"]); enc.load_state_dict(s["enc"])
    m = CausalMemoryLM(base, enc, a.mem)
    sid = lambda syms: [tok.encode(x, add_special_tokens=False) for x in syms]
    chat = lambda p: tok.apply_chat_template([{"role": "user", "content": p + ANS}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    data = []
    for it in LT.train_items(a.n_train, 100, True, "local"):
        g = parse_written_graph(it["trace"])                      # training: the graph in the target equals the graph in the memory
        pre = tok.encode(chat(it["prompt"]), add_special_tokens=False)
        tgt = tok.encode(f"{it['trace']}\nAnswer: {it['label']}", add_special_tokens=False) + [tok.eos_token_id]
        data.append((pre + tgt, [-100] * len(pre) + tgt, (g[0], sid(g[1]))))
    random.shuffle(data)
    params = [p for p in m.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()                                                      # as hgcd/distill.py: fp32 trainable weights, fp16 compute, GradScaler
    opt = torch.optim.AdamW([dict(params=[p for p in m.base.parameters() if p.requires_grad], lr=1e-4), dict(params=list(m.projector.parameters()), lr=1e-3)])
    n_steps = -(-len(data) // 8)
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, t / n_steps))))
    scaler = torch.amp.GradScaler("cuda")
    drop = random.Random(1000 + a.seed)
    m.train(); m.enc.eval(); t0 = time.time()
    for k, (x, y, g) in enumerate(data):
        ids = torch.tensor([x], device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            loss = m(ids, labels=torch.tensor([y], device="cuda"), graphs=[None if drop.random() < MEM_DROPOUT else g]).loss
        scaler.scale(loss / 8).backward()
        if (k + 1) % 8 == 0 or k + 1 == len(data):
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
        if k % 200 == 0:
            print(f"step {k} loss {float(loss):.4f} min {(time.time() - t0) / 60:.1f}", flush=True)
        if time.time() - t0 > a.train_hours * 3600:
            break
    torch.save(m.projector.state_dict(), f"{a.outdir}/projector.pt"); m.base.save_pretrained(f"{a.outdir}/lora")
    m.eval(); m.base.gradient_checkpointing_disable()

    tok.padding_side = "left"

    def answer(prompts, budget, swapped_graphs=None, bs=16):
        raws = []
        for s0 in range(0, len(prompts), bs):
            enc_ = tok([chat(p) for p in prompts[s0:s0 + bs]], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                # pass 1: the model writes names and edges with no memory
                head = m.base.generate(input_ids=enc_.input_ids, attention_mask=enc_.attention_mask, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id)
                gs = []
                for row in head[:, enc_.input_ids.shape[1]:]:
                    g = parse_written_graph(tok.decode(row, skip_special_tokens=True))
                    gs.append(None if g is None else (g[0], sid(g[1])))
                if swapped_graphs is not None:
                    gs = swapped_graphs[s0:s0 + bs]
                # pass 2: the memory is compiled from pass 1 and the answer is generated again from the start
                out = m.generate(enc_.input_ids, enc_.attention_mask, graphs=gs, max_new_tokens=budget, do_sample=False, pad_token_id=tok.pad_token_id)
            raws += tok.batch_decode(out, skip_special_tokens=True)
        return raws

    sets = (("e4a", get_e4a()[: a.e4a_n]), ("big", LT.big_pairs(60, 9001)))          # the two development sets of Round 110
    summary = {}
    for (set_name, P), swapped in [(v, w) for v in sets for w in (False, True)]:
        if swapped and a.mem == "off":
            continue
        name = f"{set_name}_{'swapped' if swapped else 'own'}_graph"
        qs = [(x, k_) for x in P for k_ in "ab"]
        other = None
        if swapped:                                                   # memory of the partner question, text unchanged
            other = []
            for x, k_ in qs:
                g = parse_written_graph(LT.derive(LT.spec_of(x["prompt_" + ("b" if k_ == "a" else "a")]), "local")[0])
                other.append((g[0], sid(g[1])))
        raws = answer([x["prompt_" + k_] for x, k_ in qs], 700 if set_name == "e4a" else 1100, other)          # budgets of Round 110
        rows = [dict(id=x["id"] + k_, gold=x["label_" + k_], ok=bool(parse_yes(raw) == x["label_" + k_]), error=LT.first_error(raw, x["prompt_" + k_], "local"), raw=raw)
                for (x, k_), raw in zip(qs, raws)]
        ok = [rows[i]["ok"] and rows[i + 1]["ok"] for i in range(0, len(rows), 2)]
        summary[name] = dict(pairs=len(ok), pair=float(np.mean(ok)), acc=float(np.mean([r_["ok"] for r_ in rows])))
        import gzip
        with gzip.open(f"{a.outdir}/items_{name}.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(r_) + "\n" for r_ in rows)
        json.dump(summary, open(f"{a.outdir}/summary.json", "w"), indent=1); print(name, summary[name], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--gate", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--ckpt"); ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--seconds", type=float, default=50); ap.add_argument("--eval", action="store_true")
    ap.add_argument("--target", choices=("backdoor", "closure"), default="backdoor"); ap.add_argument("--probe")
    ap.add_argument("--d", type=int, default=32); ap.add_argument("--layers", type=int, default=None); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--model"); ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--enc"); ap.add_argument("--mem", choices=("graph", "const", "off"), default="graph")
    ap.add_argument("--outdir"); ap.add_argument("--n_train", type=int, default=1600); ap.add_argument("--train_hours", type=float, default=1.2); ap.add_argument("--e4a_n", type=int, default=150); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.gate:
        gate(a)
    elif a.run:
        run(a)
    else:
        ap.print_help()

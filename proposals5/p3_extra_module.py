"""P3: variable-slot memory. A learned recurrent message-passing module inside a causal LM.

Data flow (no symbolic engine at inference): the model writes "Let ...", the edge line and "Adjust: 1=V2; 2=none";
  read  : hidden states of layer L_r at the symbol mentions of those three lines -> one slot per variable, a soft adjacency, the X/Y/Z roles
  core  : T rounds of shared-weight message passing on that soft adjacency (one run per method), max aggregation
  write : zero-gated cross-attention from later tokens to the final node states, in the write layers.
The back-door rule appears only in `teacher`, which makes TRAINING labels; no module code calls it at inference.

  python proposals5/p3_extra_module.py --selftest
  python proposals5/p3_extra_module.py --gate            (CPU gate of the core alone, gold adjacency, no LLM)
      longer training in short chunks: --gate --ckpt F (repeat), then --gate --ckpt F --final (decays the rate and evaluates)
  python proposals5/p3_extra_module.py --pilot --model Qwen/Qwen3-8B --load_in_4bit --arm full --core gate.pt --outdir out   (GPU, not run yet)
"""
from __future__ import annotations

import argparse, bisect, json, math, os, random, re, sys, time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# gate thresholds, fixed in this file BEFORE the first gate run
GATE_E4A_PAIR, GATE_BIG_PAIR = 0.95, 0.90


# ---------------------------------------------------------------- teacher (training labels only)
def teacher(order, edges, z, T):
    """Synchronous (round by round) reachability labels for one method. order: symbols; edges: (a,b); z: symbol or None.
    Returns hints[t][node] = [reached going up, reached going down, ancestor-or-self of Z, descendant of X] for t = 1..T, and valid."""
    pa = {v: [a for a, b in edges if b == v] for v in order}; ch = {v: [b for a, b in edges if a == v] for v in order}
    R = {(p, "up") for p in pa["X"]}; anc = {z} if z else set(); desc = set(); hints = []
    for _ in range(T):
        new = set()
        for v, d in R:
            if d == "up" and v != z:
                new |= {(u, "up") for u in pa[v]} | {(u, "down") for u in ch[v]}
            if d == "down":
                if v != z: new |= {(u, "down") for u in ch[v]}
                if v in anc: new |= {(u, "up") for u in pa[v]}
        R = R | {(u, q) for u, q in new if u != "X"}
        anc = anc | {p for v in anc for p in pa[v]}
        desc = desc | set(ch["X"]) | {c for v in desc for c in ch[v]}
        hints.append([[float((v, "up") in R), float((v, "down") in R), float(v in anc), float(v in desc)] for v in order])
    valid = not (("Y", "up") in R or ("Y", "down") in R) and (z is None or z not in desc)
    return hints, valid


def n_rounds(n):
    return 2 * n + 2


def valid_labels(order, edges, zs):
    """Verdict label per method: always from the converged teacher, also for the T=0 ablation."""
    return [float(teacher(order, edges, z, n_rounds(len(order)))[1]) for z in zs]


def partner_edges(own, partner):
    """Memory-swap measurement: the partner question's edges in THIS question's symbols, matched by variable name (spec_of numbers V1, V2 by order
    of appearance, so symbols of the two questions need not agree). None if the variable sets differ."""
    mine = {name: sym for sym, name in own["names"]}; theirs = dict(partner["names"])
    if set(mine) != set(theirs.values()): return None
    return {(mine[theirs[a]], mine[theirs[b]]) for a, b in partner["edges"]}


# ---------------------------------------------------------------- core
class Core(nn.Module):
    """Permutation-equivariant recurrent message passing. All behaviour is in the weights."""

    def __init__(self, d):
        super().__init__()
        self.enc = nn.Linear(d + 3, d)                     # slot content + soft roles (is X, is Y, is Z)
        self.msg_f = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())   # parent -> child
        self.msg_b = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())   # child -> parent
        self.upd = nn.GRUCell(3 * d, d)
        self.norm = nn.LayerNorm(d)
        self.hint = nn.Linear(d, 4)
        self.none_z = nn.Parameter(torch.zeros(d))
        self.valid = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, content, roles, A, T):
        """content (B,n,d), roles (B,n,3), A (B,n,n) with A[u,v] = strength of u->v. Returns states (B,n,d), hint logits per round, valid logits (B,)."""
        h0 = self.enc(torch.cat([content, roles], -1)); s = h0; B, n, d = s.shape; hints = []
        for _ in range(T):
            su = s.unsqueeze(2).expand(B, n, n, d); sv = s.unsqueeze(1).expand(B, n, n, d)
            f = (A.unsqueeze(-1) * self.msg_f(torch.cat([su, sv], -1))).amax(1)     # into v: max over parents u
            b = (A.unsqueeze(-1) * self.msg_b(torch.cat([sv, su], -1))).amax(2)     # into u: max over children v
            s = self.norm(self.upd(torch.cat([f, b, h0], -1).reshape(B * n, -1), s.reshape(B * n, d)).reshape(B, n, d))
            hints.append(self.hint(s))
        sy = (roles[..., 1:2] * s).sum(1); z = roles[..., 2:3]
        sz = (z * s).sum(1) + (1 - z.sum(1)).clamp(min=0) * self.none_z
        return s, hints, self.valid(torch.cat([sy, sz, s.amax(1)], -1)).squeeze(-1)


# ---------------------------------------------------------------- reading the model's own lines
def locate(pieces):
    """pieces: decoded strings of the response tokens so far. None until the three header lines are complete; False if malformed."""
    text = "".join(pieces)
    if text.count("\n") < 3: return None
    L = text.split("\n"); ends = []; c = 0
    for p in pieces:
        c += len(p); ends.append(c)
    tok_at = lambda ch: bisect.bisect_right(ends, ch)
    o1 = len(L[0]) + 1; o2 = o1 + len(L[1]) + 1; b = tok_at(o2 + len(L[2]))      # token that holds the third newline
    syms = re.findall(r"(\w+) = ", L[0])
    if not L[0].startswith("Let ") or not L[2].startswith("Adjust:") or len(syms) != len(set(syms)) or not {"X", "Y"} <= set(syms): return False
    let = {s: [] for s in syms}; edge = {s: [] for s in syms}
    for m in re.finditer(r"(\w+) = ", L[0]):
        let[m.group(1)].append(tok_at(m.end(1) - 1))
    for m in re.finditer(r"[A-Za-z]\w*", L[1]):
        if m.group(0) in edge: edge[m.group(0)].append(tok_at(o1 + m.end() - 1))
    z = [tok_at(o2 + m.end() - 1) for m in re.finditer(r"[12]=\w+", L[2])]
    if len(z) != 2: return False
    return dict(b=b, syms=syms, let=let, edge=edge, z=z)


# ---------------------------------------------------------------- the module attached to the LM
class Write(nn.Module):
    def __init__(self, D, d, heads=4):
        super().__init__()
        self.ln = nn.LayerNorm(D); self.q = nn.Linear(D, d, bias=False); self.kv = nn.Linear(d, 2 * d, bias=False)
        self.o = nn.Linear(d, D, bias=False); self.gate = nn.Parameter(torch.zeros(())); self.h = heads

    def forward(self, x, mem):                              # x (t,D), mem (m,d)
        q = self.q(self.ln(x)); k, v = self.kv(mem).chunk(2, -1)
        sp = lambda t: t.view(t.shape[0], self.h, -1).transpose(0, 1)
        out = F.scaled_dot_product_attention(sp(q)[None], sp(k)[None], sp(v)[None])[0]
        return torch.tanh(self.gate) * self.o(out.transpose(0, 1).reshape(x.shape[0], -1))


class VarSlotReasoner(nn.Module):
    def __init__(self, D, d=128, read_layer=16, write_layers=(22, 28), rounds=None, adj_mode="learned"):
        super().__init__()
        assert min(write_layers) > read_layer
        self.d, self.read_layer, self.write_layers, self.rounds, self.adj_mode = d, read_layer, tuple(write_layers), rounds, adj_mode
        self.ln = nn.LayerNorm(D); self.proj = nn.Linear(D, d); self.tgt = nn.Linear(D, d); self.zq = nn.Linear(D, d)
        self.src = nn.Linear(d, d); self.edge = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.role = nn.Linear(d, 2); self.none = nn.Parameter(torch.zeros(d))
        self.core = Core(d); self.mem = nn.Linear(2 * d + 2, d)
        self.write = nn.ModuleList([Write(D, d) for _ in self.write_layers])
        self.handles = []; self.pieces = None; self.prompt_len = None; self.rows = []; self.seen = 0
        self.adj_override = None; self.mem_override = None            # measurement hooks: row -> tensor

    # ---- memory from the hidden states of one response prefix
    def compute(self, h, info, row):
        n = len(info["syms"]); d = self.d; h = self.ln(h)
        P = self.proj(h)
        content = torch.stack([P[info["let"][s] + info["edge"][s]].mean(0) for s in info["syms"]])
        src = self.src(content); none_edge = h.new_full((n,), -20.0); cols = []
        for v, s in enumerate(info["syms"]):
            if not info["edge"][s]:
                cols.append(none_edge); continue
            t = self.tgt(h[info["edge"][s]])[:, None, :].expand(-1, n, d); u = src[None].expand(t.shape[0], n, d)
            cols.append(self.edge(torch.cat([t, u, t * u], -1)).squeeze(-1).amax(0))     # the target mention has seen "u->"
        elog = torch.stack(cols, 1)                                                      # (u, v)
        eye = torch.eye(n, device=h.device, dtype=torch.bool)
        A = torch.sigmoid(elog).masked_fill(eye, 0.0)
        xy = self.role(content)
        zlog = self.zq(h[info["z"]]) @ torch.cat([content, self.none[None]]).T / math.sqrt(d)    # (2, n+1)
        zp = zlog.softmax(-1)[:, :n]
        if self.adj_override is not None and row in self.adj_override:
            o = self.adj_override[row]                    # a matrix, or a set of (symbol, symbol) edges
            A = o.to(A) if torch.is_tensor(o) else A.new_tensor([[float((u, v) in o) for v in info["syms"]] for u in info["syms"]])
        elif self.adj_mode == "shuffled":
            p = torch.tensor(random.Random(self.rows[row]["seed"]).sample(range(n), n), device=h.device); A = A[p][:, p]
        elif self.adj_mode == "none": A = torch.zeros_like(A)
        roles = torch.cat([torch.sigmoid(xy).expand(2, n, 2), zp[..., None]], -1)
        T = n_rounds(n) if self.rounds is None else self.rounds
        s, hints, valid = self.core(torch.zeros_like(content).expand(2, n, d), roles, A.expand(2, n, n), T)   # as pretrained
        k = torch.eye(2, device=h.device)[:, None].expand(2, n, 2)
        mem = self.mem(torch.cat([s, content.expand(2, n, d), k], -1)).reshape(2 * n, d)
        aux = dict(syms=info["syms"], edge_logit=elog, xy_logit=xy, z_logit=zlog, hints=hints, valid_logit=valid)
        return mem, aux

    # ---- hooks
    def attach(self, model, pieces):
        """model: HF Qwen3ForCausalLM / LlamaForCausalLM (or a PEFT wrapper of one). pieces: token id -> string."""
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        inner = base.model; self.pieces = pieces
        ref = inner.layers[self.read_layer]; dev = next(ref.parameters()).device
        self.to(dev)
        for w, l in zip(self.write, self.write_layers):
            w.to(next(inner.layers[l].parameters()).device)
        self.handles = [inner.register_forward_pre_hook(self._pre, with_kwargs=True),
                        ref.register_forward_hook(self._read)]
        self.handles += [inner.layers[l].register_forward_hook(self._make_write(i)) for i, l in enumerate(self.write_layers)]
        return self

    def detach_hooks(self):
        for h in self.handles: h.remove()
        self.handles = []

    def _pre(self, module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None); mask = kwargs.get("attention_mask")
        B, T = ids.shape
        if T > 1 or len(self.rows) != B:                    # full forward or first generation step
            self.rows = []
            for i in range(B):
                valid = [t for t in range(T) if mask is None or mask.dim() != 2 or int(mask[i, mask.shape[1] - T + t])]
                seq = [int(ids[i, t]) for t in valid]
                pl = self.prompt_len[i] if self.prompt_len is not None else len(seq)
                self.seen += 1                                  # fixed per row for this forward, so a checkpoint recompute repeats it
                self.rows.append(dict(ids=seq, pl=pl, pos=valid, start=0, h=None, mem=None, aux=None, b=None, dead=False, cached=False, seed=self.seen))
        else:
            for i, r in enumerate(self.rows):
                r["start"] = len(r["ids"]); r["pos"] = [0]; r["ids"].append(int(ids[i, 0])); r["cached"] = True

    def _read(self, module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        for i, r in enumerate(self.rows):
            if r["cached"] and (r["mem"] is not None or r["dead"]): continue
            take = [p for k, p in enumerate(r["pos"]) if r["start"] + k >= r["pl"]]
            if not take: continue
            new = h[i, take].float()
            # assignment (not append) on a full forward, so that a gradient-checkpointing recompute gives the same state
            r["h"] = torch.cat([r["h"], new]) if r["cached"] and r["h"] is not None else new
            resp = r["ids"][r["pl"]:]
            text = [self.pieces(t) for t in resp]
            k = next((j for j in range(len(text)) if "".join(text[: j + 1]).count("\n") >= 3), None)
            if k is None: continue
            info = locate(text[: k + 1])                                               # tokens up to the boundary only
            if not info:
                r["dead"] = True; continue
            with torch.autocast(h.device.type, enabled=False):
                mem, aux = self.compute(r["h"][: info["b"] + 1], info, i)
            if self.mem_override is not None and i in self.mem_override: mem = self.mem_override[i].to(mem)
            r["mem"], r["aux"], r["b"] = mem, aux, info["b"]

    def _make_write(self, wi):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            todo = []
            for i, r in enumerate(self.rows):
                if r["mem"] is None: continue
                pos = [p for k, p in enumerate(r["pos"]) if r["start"] + k >= r["pl"] + r["b"]]     # positions that may see the memory
                if pos: todo.append((i, pos))
            if not todo: return output
            delta = torch.zeros_like(h)
            with torch.autocast(h.device.type, enabled=False):
                for i, pos in todo:
                    delta[i, pos] = self.write[wi](h[i, pos].float(), self.rows[i]["mem"].to(h.device)).to(h.dtype)
            new = h + delta
            return (new,) + output[1:] if isinstance(output, tuple) else new
        return hook

    # ---- auxiliary loss
    def aux_loss(self, golds, lam_edge=1.0, lam_hint=1.0, lam_z=0.5):
        tot = None; bce = F.binary_cross_entropy_with_logits
        for r, g in zip(self.rows, golds):
            if r["aux"] is None: continue
            a = r["aux"]; order = a["syms"]; n = len(order); dev = a["edge_logit"].device
            Ag = torch.tensor([[float((u, v) in g["edges"]) for v in order] for u in order], device=dev)
            off = ~torch.eye(n, dtype=torch.bool, device=dev)
            l = lam_edge * bce(a["edge_logit"][off], Ag[off], pos_weight=torch.tensor(3.0, device=dev))
            l = l + bce(a["xy_logit"], torch.tensor([[float(s == "X"), float(s == "Y")] for s in order], device=dev))
            l = l + lam_z * F.cross_entropy(a["z_logit"], torch.tensor([order.index(z) if z else n for z in g["z"]], device=dev))
            T = len(a["hints"]); lab = [teacher(order, g["edges"], z, T) for z in g["z"]]
            val = valid_labels(order, g["edges"], g["z"])
            if T:
                H = torch.tensor([x[0] for x in lab], device=dev)                       # (2,T,n,4)
                l = l + lam_hint * bce(torch.stack(a["hints"], 1), H)
            l = l + bce(a["valid_logit"], torch.tensor(val, device=dev))
            tot = l if tot is None else tot + l
        return tot


def trace_with_adjust(prompt):
    """Training target: the Round 110 `line` derivation with one more header line naming the adjustment sets."""
    from hgcd import localtrace as LT
    s = LT.spec_of(prompt); t, ans = LT.derive(s, "line"); L = t.split("\n")
    L.insert(2, "Adjust: " + "; ".join(f"{k}={z or 'none'}" for k, z in enumerate(s["z"], 1)))
    gold = dict(edges=set(map(tuple, s["edges"])), z=s["z"])
    return "\n".join(L) + f"\nAnswer: {ans}", gold


# ---------------------------------------------------------------- CPU gate: can the core learn the closure and keep it on larger graphs?
def _batch(graphs):
    """graphs: list of (order, edges, z) with equal n."""
    n = len(graphs[0][0]); T = n_rounds(n)
    A = torch.tensor([[[float((u, v) in e) for v in o] for u in o] for o, e, z in graphs])
    roles = torch.tensor([[[float(v == "X"), float(v == "Y"), float(v == z)] for v in o] for o, e, z in graphs])
    lab = [teacher(o, e, z, T) for o, e, z in graphs]
    return A, roles, torch.tensor([x[0] for x in lab]).transpose(0, 1), torch.tensor([float(x[1]) for x in lab]), T


def _any_dag(rng, n):
    """synth.random_graph without its "Y never causes X" filter (amendment 1: edge swaps do produce such graphs)."""
    import networkx as nx
    o = ["X", "Y"] + [f"V{i}" for i in range(1, n - 1)]; perm = o[:]; rng.shuffle(perm)
    g = nx.DiGraph(); g.add_nodes_from(o); g.add_edges_from((a, b) for i, a in enumerate(perm) for b in perm[i + 1:] if rng.random() < 0.5)
    return g if nx.is_weakly_connected(g) and g.number_of_edges() <= 6 else None


def gate(a):
    from hgcd import synth, localtrace as LT
    from hgcd.pairs import get_e4a
    torch.manual_seed(a.seed); rng = random.Random(a.seed); d = a.gate_d; core = Core(d)
    opt = torch.optim.AdamW(core.parameters(), lr=a.gate_lr)
    pool = {4: [], 5: [], 6: []}
    while min(map(len, pool.values())) < 700:
        n = rng.choice([4, 5, 6]); g = synth.random_graph(rng, n) if a.no_yx else _any_dag(rng, n)
        if g is None or len(pool[n]) >= 700 or synth.is_cladder_like(g): continue     # CLADDER graphs (E4a) stay unseen
        o = ["X", "Y"] + [f"V{i}" for i in range(1, n - 1)]
        for z in [None] + o[2:]:
            pool[n].append((o, set(g.edges), z))
    flat = {n: _batch(v) for n, v in pool.items()}
    t0 = time.time(); step = 0; done = 0
    if a.ckpt and os.path.exists(a.ckpt):
        ck = torch.load(a.ckpt); core.load_state_dict(ck["core"]); opt.load_state_dict(ck["opt"]); done = ck["steps"]; rng.seed(done); torch.manual_seed(done)
    while time.time() - t0 < a.gate_seconds:
        n = rng.choice([4, 5, 6]); A, R, H, V, T = flat[n]
        i = torch.randint(0, A.shape[0], (32,))
        _, hints, valid = core(torch.zeros(32, n, d), R[i], A[i], T)
        loss = F.binary_cross_entropy_with_logits(torch.stack(hints), H[:, i]) + F.binary_cross_entropy_with_logits(valid, V[i])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0); opt.step(); step += 1
        for pg in opt.param_groups: pg["lr"] = a.gate_lr * (max(0.1, 1 - (time.time() - t0) / a.gate_seconds) if not a.ckpt or a.final else 1.0)
    done += step
    if a.ckpt:
        torch.save(dict(core=core.state_dict(), opt=opt.state_dict(), steps=done), a.ckpt)
        if not a.final:
            print("saved", a.ckpt, "total steps", done, "last loss", float(loss)); return
    core.eval()

    @torch.no_grad()
    def answer(spec):
        o = [k for k, _ in spec["names"]]
        A, R, _, V, T = _batch([(o, set(map(tuple, spec["edges"])), z) for z in spec["z"]])
        v = (core(torch.zeros(2, len(o), d), R, A, T)[2] > 0).tolist()
        return LT._verdict(v[0], v[1], spec["z"])[1], sum(x == bool(y) for x, y in zip(v, V.tolist()))

    def ev(P):
        ok, mv = [], 0
        for x in P:
            r = []
            for k in "ab":
                p, m = answer(LT.spec_of(x["prompt_" + k])); r.append(p == x["label_" + k]); mv += m
            ok.append(all(r))
        return dict(pairs=len(P), pair_acc=round(sum(ok) / len(P), 4), method_validity_acc=round(mv / (4 * len(P)), 4))
    res = dict(steps=done, last_chunk_seconds=round(time.time() - t0, 1), params=sum(p.numel() for p in core.parameters()), seed=a.seed,
               amendment1_train_has_Y_causes_X=not a.no_yx,
               eval_set="confirm: E4a 150-499, big seed 777" if a.confirm else "dev: E4a 0-149, big seed 4242",
               e4a_dev=ev(get_e4a()[150:500] if a.confirm else get_e4a()[:150]), big_7_10=ev(LT.big_pairs(200, 777) if a.confirm else LT.big_pairs(150, 4242)))
    res["pass"] = res["e4a_dev"]["pair_acc"] >= GATE_E4A_PAIR and res["big_7_10"]["pair_acc"] >= GATE_BIG_PAIR
    res["thresholds"] = dict(e4a_pair=GATE_E4A_PAIR, big_pair=GATE_BIG_PAIR)
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- GPU pilot (real models; not run by the selftest)
def pilot(a):
    from peft import LoraConfig, get_peft_model
    from hgcd import localtrace as LT
    from hgcd.cladder4 import ANS
    from hgcd.lm import LM
    from hgcd.pairs import get_e4a
    from hgcd.selftrain import LORA_TARGETS, _tok
    lm = LM(a.model, device_map="auto", load_in_4bit=a.load_in_4bit); tok = lm.tok; model = lm.model
    model.config.use_cache = False; model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    for p in pm.parameters():
        if p.requires_grad: p.data = p.data.float()
    nl = model.config.num_hidden_layers; torch.manual_seed(a.seed)
    R = VarSlotReasoner(model.config.hidden_size, a.gate_d, nl // 2, (nl * 5 // 8, nl * 3 // 4), rounds=0 if a.arm == "t0" else None,
                        adj_mode={"noedge": "none", "shuffled": "shuffled"}.get(a.arm, "learned"))
    assert a.arm == "frozencore" or a.core, "give --core (the core is pretrained on CPU first)"
    if a.arm != "frozencore": R.core.load_state_dict(torch.load(a.core, map_location="cpu")["core"])
    cache = {}
    R.attach(pm, lambda t: cache.setdefault(t, tok.decode([t])))
    if a.arm == "frozencore": R.core.requires_grad_(False)
    if a.arm in ("nomodule", "nowrite"):                        # gates stay at 0: the LM never sees the memory
        for w in R.write: w.gate.requires_grad_(False)
    if a.arm == "nomodule": a.lam = 0.0                          # and no auxiliary gradient reaches the LoRA
    lora = [p for p in pm.parameters() if p.requires_grad]; mod = [p for p in R.parameters() if p.requires_grad]
    core_p = {id(p) for p in R.core.parameters()}
    opt = torch.optim.AdamW([dict(params=lora, lr=1e-4), dict(params=[p for p in mod if id(p) not in core_p], lr=5e-4),
                             dict(params=[p for p in mod if id(p) in core_p], lr=2e-5)], weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    items = LT.train_items(a.n_train, 100, True, "line"); random.Random(a.seed).shuffle(items); pm.train()
    n_steps = len(items) // a.accum; warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, t / n_steps))))
    for k, it in enumerate(items):
        target, gold = trace_with_adjust(it["prompt"])
        pt = lm.prompt([{"role": "user", "content": it["prompt"] + ANS}])
        ids, lab = _tok(tok, pt, target, a.max_len); R.prompt_len = [len(tok(pt, add_special_tokens=False).input_ids)]
        ids = torch.tensor([ids], device=lm.device); lab = torch.tensor([lab], device=lm.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            h = pm.get_base_model().model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
            sel = lab[0, 1:] != -100
            logits = pm.get_base_model().lm_head(h[0, :-1][sel])
        loss = F.cross_entropy(logits.float(), lab[0, 1:][sel]); aux = R.aux_loss([gold])
        if aux is not None: loss = loss + a.lam * aux.to(loss.device)
        scaler.scale(loss / a.accum).backward()
        if (k + 1) % a.accum == 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(lora + mod, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            if (k + 1) % (10 * a.accum) == 0: print(k + 1, float(loss), flush=True)
    os.makedirs(a.outdir, exist_ok=True); pm.save_pretrained(f"{a.outdir}/adapter"); torch.save(R.state_dict(), f"{a.outdir}/module.pt")
    pm.eval(); R.prompt_len = None; pm.config.use_cache = True; out = {}
    for name, P in (("e4a", get_e4a()[:150]), ("big", LT.big_pairs(60, 9001))):
        qs = [x["prompt_a"] for x in P] + [x["prompt_b"] for x in P]; gl = [x["label_a"] for x in P] + [x["label_b"] for x in P]; n = len(P)

        def run(override):          # override: question index -> edge set the core uses instead of the adjacency the module read
            raw, mod_ans, edge_ok = [], [], []
            for s in range(0, len(qs), a.bs):
                chunk = qs[s:s + a.bs]
                enc = tok([lm.prompt([{"role": "user", "content": q + ANS}]) for q in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
                R.rows = []; R.adj_override = {i: override[s + i] for i in range(len(chunk)) if override.get(s + i) is not None}
                g = pm.generate(**enc, max_new_tokens=500, do_sample=False, pad_token_id=tok.pad_token_id)
                raw += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
                for q, r in zip(chunk, R.rows):
                    if r["aux"] is None: mod_ans.append(None); edge_ok.append(False); continue
                    x = r["aux"]; o = x["syms"]; z = [o[i] if i < len(o) else None for i in x["z_logit"].argmax(-1).tolist()]
                    v = (x["valid_logit"] > 0).tolist(); mod_ans.append(LT._verdict(v[0], v[1], z)[1])      # module alone, no LM
                    gd = trace_with_adjust(q)[1]; P_ = (x["edge_logit"] > 0).cpu()                            # first GPU gate: edge reading
                    edge_ok.append(all(bool(P_[i, j]) == ((u, w) in gd["edges"]) for i, u in enumerate(o) for j, w in enumerate(o) if i != j))
            ans = [(re.findall(r"Answer:\s*(yes|no)", r) or [None])[-1] for r in raw]
            return raw, ans, mod_ans, edge_ok
        raw, ans, mod_ans, edge_ok = run({})
        sw = {i: partner_edges(LT.spec_of(qs[i]), LT.spec_of(qs[(i + n) % (2 * n)])) for i in range(2 * n)}
        sw = {i: e for i, e in sw.items() if e is not None}
        swapped = run(sw)[1]                                                      # partner's edges in the core, text unchanged
        ok = [p == y for p, y in zip(ans, gl)]
        out[name] = dict(acc=sum(ok) / len(ok), pair=sum(ok[i] and ok[n + i] for i in range(n)) / n, edge_read_exact=sum(edge_ok) / len(edge_ok),
                         module_alone_acc=sum(m == y for m, y in zip(mod_ans, gl)) / len(gl), lm_equals_module=sum(m == y for m, y in zip(mod_ans, ans)) / len(gl),
                         swap_n=len(sw), swap_follows_partner=sum(swapped[i] == gl[(i + n) % (2 * n)] for i in sw) / max(1, len(sw)))
        json.dump(dict(prompts=qs, gold=gl, raw=raw, module=mod_ans, swapped=swapped), open(f"{a.outdir}/raw_{name}.json", "w")); json.dump(out, open(f"{a.outdir}/summary.json", "w")); print(name, out[name], flush=True)


# ---------------------------------------------------------------- selftest
TEXT = {
    "g1": ("Question one?", "Let X = a; V1 = b; Y = c.\nV1->X,V1->Y,X->Y\nAdjust: 1=V1; 2=none\nBack-door paths\nAnswer: yes"),
    "g2": ("A much longer question number two?", "Let X = a; V1 = b; V2 = d; Y = c.\nV1->X,V2->V1,V2->Y\nAdjust: 1=none; 2=V2\nBack\nAnswer: no"),
}


def selftest():
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
    from hgcd import synth
    from hgcd.causalengine2 import backdoor_valid
    torch.manual_seed(0); t0 = time.time()
    # A. the training teacher equals the back-door rule
    rng = random.Random(3); n_ok = 0
    while n_ok < 1500:
        n = rng.randint(4, 10); o = ["X", "Y"] + [f"V{i}" for i in range(1, n - 1)]; perm = o[:]; rng.shuffle(perm)
        cand = [(x, y) for i, x in enumerate(perm) for y in perm[i + 1:]]
        e = set(rng.sample(cand, rng.randint(2, min(len(cand), n + 4)))); z = rng.choice([None] + o[2:])
        if ("Y", "X") in e: continue
        _, v = teacher(o, e, z, n_rounds(n))
        assert v == backdoor_valid(sorted(e), "X", "Y", {z} if z else set()), (e, z, v); n_ok += 1
    print(f"[A] teacher final labels = backdoor_valid on {n_ok} random graph/set cases (4 to 10 variables)")
    from hgcd import localtrace as LT
    from hgcd.pairs import get_e4a, label_of
    # A2. aux_loss of the T=0 arm uses the converged verdict labels
    Z = VarSlotReasoner(64, 16, 0, (1,), rounds=0); o = ["X", "V1", "Y"]; e = {("X", "V1"), ("V1", "Y"), ("Y", "X")}
    info = dict(b=5, syms=o, let={v: [i] for i, v in enumerate(o)}, edge={v: [3] for v in o}, z=[4, 4])
    _, aux = Z.compute(torch.randn(6, 64), info, 0); Z.rows = [dict(aux=aux)]
    want = [float(backdoor_valid(sorted(e), "X", "Y", s)) for s in (set(), {"V1"})]
    assert valid_labels(o, e, [None, "V1"]) == want and not aux["hints"]
    seen = []; real = F.binary_cross_entropy_with_logits
    F.binary_cross_entropy_with_logits = lambda x, y, **k: (seen.append(y.tolist()), real(x, y, **k))[1]
    Z.aux_loss([dict(edges=e, z=[None, "V1"])]); F.binary_cross_entropy_with_logits = real
    assert seen[-1] == want, (seen[-1], want)
    print(f"[A2] with rounds=0 the verdict labels given to the loss are still backdoor_valid: {want}")
    # A3. the memory-swap edge mapping, by variable name, on real E4a pairs
    used = skipped = 0
    for x in get_e4a()[:150]:
        for k, m in (("a", "b"), ("b", "a")):
            own, other = LT.spec_of(x["prompt_" + k]), LT.spec_of(x["prompt_" + m]); es = partner_edges(own, other)
            if es is None:
                skipped += 1; continue
            assert label_of(sorted(es), "X", "Y", *own["z"]) == x["label_" + m]; used += 1
    print(f"[A3] swapped edges give the partner's gold label on {used} E4a questions; {skipped} skipped (different variable sets)")
    # B. core: k-hop locality and permutation equivariance
    core = Core(16); n = 6; A = torch.zeros(1, n, n)
    for i in range(n - 1): A[0, i, i + 1] = 1
    c = torch.randn(1, n, 16); r = torch.zeros(1, n, 3); c2 = c.clone(); c2[0, 0] += 1
    for k in range(1, n):
        for T in range(0, n):
            diff = (core(c, r, A, T)[0][0, k] - core(c2, r, A, T)[0][0, k]).abs().max().item()
            assert (diff == 0) if T < k else (diff > 0), (k, T, diff)
    print("[B1] a change at node 0 reaches node k of a chain exactly from round k on")
    A = (torch.rand(1, n, n) > 0.6).float(); r = torch.rand(1, n, 3); p = torch.randperm(n)
    s1, _, v1 = core(c, r, A, 8); s2, _, v2 = core(c[:, p], r[:, p], A[:, p][:, :, p], 8)
    assert torch.allclose(s1[:, p], s2, atol=1e-5) and torch.allclose(v1, v2, atol=1e-5)
    print("[B2] relabelling the variables permutes the node states and leaves the verdict unchanged")

    enc = lambda s: [ord(ch) for ch in s]; piece = lambda t: "" if t == 0 else chr(t)
    for name, C, M in (("Qwen3", Qwen3Config, Qwen3ForCausalLM), ("Llama", LlamaConfig, LlamaForCausalLM)):
        torch.manual_seed(1)
        cfg = C(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4, head_dim=16,
                max_position_embeddings=512, pad_token_id=0, attn_implementation="eager")
        model = M(cfg).eval()
        for q in model.parameters(): q.requires_grad_(False)
        P, Rsp = TEXT["g1"]; ids = torch.tensor([enc(P + Rsp)]); pl = len(P); b = pl + [i for i, ch in enumerate(Rsp) if ch == "\n"][2]
        with torch.no_grad(): base = model(ids).logits
        R = VarSlotReasoner(64, 32, 0, (1, 2)).attach(model, piece).eval(); R.prompt_len = [pl]
        with torch.no_grad(): z = model(ids).logits
        assert torch.equal(z, base) and R.rows[0]["mem"] is not None
        print(f"[{name} 1] gates at 0: logits identical to the base model (memory computed, {R.rows[0]['mem'].shape[0]} slots x methods)")
        with torch.no_grad():
            for w in R.write: w.gate.fill_(1.0)
            on = model(ids).logits
        assert torch.equal(on[:, :b], base[:, :b]) and (on[:, b:] - base[:, b:]).abs().max() > 1e-4
        ids2 = ids.clone(); ids2[0, -3] = ord("q")
        with torch.no_grad(): on2 = model(ids2).logits
        assert torch.equal(on2[:, :-3], on[:, :-3])
        print(f"[{name} 2] gates open: unchanged before the boundary token, changed from it on; editing a later token leaves earlier logits")
        # 3. edge flip with identical text and slot content
        nV = 3; A0 = torch.zeros(nV, nV); A0[1, 0] = A0[1, 2] = A0[0, 2] = 1; A1 = A0.clone(); A1[1, 2] = 0
        with torch.no_grad():
            R.adj_override = {0: A0}; l0 = model(ids).logits; m0 = R.rows[0]["mem"]
            R.adj_override = {0: A1}; l1 = model(ids).logits; m1 = R.rows[0]["mem"]
            R.adj_override = {0: {("V1", "X"), ("V1", "Y"), ("X", "Y")}}; model(ids); assert torch.equal(R.rows[0]["mem"], m0)   # edge-set form
            R.rounds = 0; R.adj_override = {0: A0}; model(ids); q0 = R.rows[0]["mem"]; R.adj_override = {0: A1}; model(ids); q1 = R.rows[0]["mem"]
            R.rounds = None; R.adj_override = None
        assert (m0 - m1).abs().max() > 1e-5 and (l0 - l1)[:, b:].abs().max() > 1e-6 and torch.equal(q0, q1)
        print(f"[{name} 3] flipping one edge (same tokens): memory diff {(m0-m1).abs().max().item():.3f}, logit diff {(l0-l1).abs().max().item():.4f}; with T=0 the flip has no effect")
        # 4. cached decoding with a left-padded batch of two graphs = full forward
        rows = [(enc(TEXT[k][0]), enc(TEXT[k][1])) for k in ("g1", "g2")]
        L = min(len(x[1]) for x in rows); W = max(len(x[0]) for x in rows)
        pr = torch.tensor([[0] * (W - len(p)) + p for p, _ in rows]); resp = torch.tensor([r[:L] for _, r in rows])
        mask = torch.cat([(pr != 0).long(), torch.ones(2, L, dtype=torch.long)], 1); full_ids = torch.cat([pr, resp], 1)
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        with torch.no_grad():
            R.prompt_len = [len(p) for p, _ in rows]
            full = model(full_ids, attention_mask=mask, position_ids=pos).logits
            fm = [r["mem"] for r in R.rows]
            R.prompt_len = None; R.rows = []
            out = model(pr, attention_mask=mask[:, :W], position_ids=pos[:, :W], use_cache=True); past = out.past_key_values; got = [out.logits[:, -1]]
            for t in range(L):
                out = model(resp[:, t:t + 1], attention_mask=mask[:, :W + t + 1], position_ids=pos[:, W + t:W + t + 1], past_key_values=past, use_cache=True)
                past = out.past_key_values; got.append(out.logits[:, -1])
        got = torch.stack(got, 1); err = (got - full[:, W - 1:]).abs().max().item()
        assert err < 1e-4 and all(r["mem"] is not None for r in R.rows) and all(torch.allclose(r["mem"], m, atol=1e-5) for r, m in zip(R.rows, fm))
        print(f"[{name} 4] token-by-token cached decoding equals the full forward for a left-padded batch (max logit gap {err:.1e})")
        # 4b. the real model.generate path (greedy, response tokens forced) builds the same memory and the same logits
        from transformers import LogitsProcessor, LogitsProcessorList

        class Force(LogitsProcessor):
            def __init__(s): s.t = 0
            def __call__(s, input_ids, scores):
                out = torch.full_like(scores, float("-inf")); out[torch.arange(2), resp[:, s.t]] = 0; s.t += 1; return out
        with torch.no_grad():
            R.rows = []
            g = model.generate(pr, attention_mask=mask[:, :W], max_new_tokens=L, do_sample=False, output_logits=True, return_dict_in_generate=True,
                               logits_processor=LogitsProcessorList([Force()]), pad_token_id=0, eos_token_id=127)
        gen = torch.stack(g.logits, 1)
        err = (gen - full[:, W - 1:W - 1 + gen.shape[1]]).abs().max().item()
        assert gen.shape[1] == L and err < 1e-4, (gen.shape, err)
        print(f"[{name} 4b] model.generate with the hooks equals the full forward (max logit gap {err:.1e})")
        # 5. gradients, with and without gradient checkpointing
        gold = [dict(edges={("V1", "X"), ("V1", "Y"), ("X", "Y")}, z=["V1", None])]; R.prompt_len = [pl]

        def grads(ckpt, gate_v, use_aux):
            with torch.no_grad():
                for w in R.write: w.gate.fill_(gate_v)
            R.zero_grad(set_to_none=True)
            if ckpt:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads(); model.train()
            else:
                model.gradient_checkpointing_disable(); model.eval()
            out = model(ids, use_cache=False).logits
            loss = F.cross_entropy(out[0, b:-1], ids[0, b + 1:])
            if use_aux: loss = loss + R.aux_loss(gold)
            loss.backward()
            return {n: (p.grad.clone() if p.grad is not None else None) for n, p in R.named_parameters()}
        g0 = grads(False, 0.0, False)
        assert g0["write.0.gate"].abs() > 0 and g0["write.0.o.weight"].abs().sum() == 0
        g1 = grads(False, 0.5, False)
        for key in ("proj.weight", "tgt.weight", "src.weight", "edge.0.weight", "core.msg_f.0.weight", "core.msg_b.0.weight", "core.upd.weight_ih", "mem.weight", "write.0.q.weight", "write.1.o.weight", "zq.weight"):
            assert g1[key] is not None and g1[key].abs().sum() > 0, key
        assert all(p.grad is None for p in model.parameters())
        print(f"[{name} 5] at gate 0 only the gates get an LM gradient; with open gates the LM loss reaches reader, core and writer; frozen LM gets none")
        a1 = grads(False, 0.5, True); a2 = grads(True, 0.5, True)
        gap = max((a1[k] - a2[k]).abs().max().item() for k in a1 if a1[k] is not None)
        assert gap < 1e-5 and a1["core.hint.weight"].abs().sum() > 0
        print(f"[{name} 6] with the hint/edge loss, gradients under gradient checkpointing equal those without it (max gap {gap:.1e})")
        model.gradient_checkpointing_disable(); model.eval(); R.detach_hooks()
        with torch.no_grad(): assert torch.equal(model(ids).logits, base)
        print(f"[{name} 7] hooks removed: the base model is bit-identical")
    R = VarSlotReasoner(4096, 48, 18, (22, 27))
    print("added parameters for hidden 4096, d 48, two write layers:", sum(p.numel() for p in R.parameters()), "of which core:", sum(p.numel() for p in R.core.parameters()))
    print(f"SELFTEST PASSED in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--gate", action="store_true"); ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--gate_seconds", type=float, default=45); ap.add_argument("--gate_d", type=int, default=48); ap.add_argument("--gate_lr", type=float, default=4e-3)
    ap.add_argument("--ckpt", default=None); ap.add_argument("--final", action="store_true")
    ap.add_argument("--no_yx", action="store_true"); ap.add_argument("--confirm", action="store_true"); ap.add_argument("--core", default=None, help="pretrained core: a --gate --ckpt file")
    ap.add_argument("--model"); ap.add_argument("--outdir", default="out_p3"); ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", choices=["full", "nomodule", "nowrite", "noedge", "shuffled", "t0", "frozencore"], default="full")
    ap.add_argument("--n_train", type=int, default=1600); ap.add_argument("--accum", type=int, default=8); ap.add_argument("--max_len", type=int, default=1400)
    ap.add_argument("--lam", type=float, default=0.5); ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    if a.selftest: selftest()
    elif a.gate: gate(a)
    elif a.pilot: pilot(a)
    else: ap.print_help()

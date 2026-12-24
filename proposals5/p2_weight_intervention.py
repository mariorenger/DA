"""P2: Read-head delta (RHD). Change weights ONLY in the attention heads that carry the written edge line into the later derivation lines.

Pipeline (no engine, no given graph at inference; the model writes the edge line itself):
  stage 1  Round 110 `local` adapter (hgcd.distill.train on hgcd.localtrace.train_items). Reused, not retrained.
  locate   attribution patching per head at the o_proj input: same prompt, the WRITTEN edge line has one edge reversed, metric = margin
           logp(next token under the written graph) - logp(next token under the other graph) at the first token where the two derivations differ.
  stage 2  freeze everything; add a zero-initialised low-rank side path on the q_proj output rows and o_proj input columns of the selected
           heads only; loss = CE(clean derivation) + lambda * CE(derivation of the swapped edge line, tokens after that line).
  k_proj and v_proj are NOT touched: under GQA one key/value head is shared by several query heads.

  python p2_weight_intervention.py --selftest
  python -m proposals5.p2_weight_intervention --model Qwen/Qwen3-8B --load_in_4bit --adapter R110/adapter --arm sel_swap --outdir out
  arms: sel_swap (method), rand_swap (random heads, same layers), sel_plain (selected heads, no swap loss), full_swap (stage-1 LoRA, swap loss)
"""
from __future__ import annotations

import argparse, gzip, json, math, os, random, sys, time
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

Head = Tuple[int, int]
ANSWER_SUFFIX = None   # set from hgcd.cladder4.ANS in the real run


# ------------------------------------------------------------------ model access (Qwen3 and Llama share these names)
def attn_modules(model):
    """{layer index: {'q_proj': module, 'o_proj': module}}; works on a plain HF model and on a peft wrapper."""
    out = {}
    for name, m in model.named_modules():
        p = name.split(".")
        if len(p) >= 4 and p[-2] == "self_attn" and p[-1] in ("q_proj", "o_proj") and p[-4] == "layers":
            out.setdefault(int(p[-3]), {})[p[-1]] = m
    assert out and all(len(v) == 2 for v in out.values()), "self_attn.q_proj / o_proj not found"
    return dict(sorted(out.items()))


def head_shape(model):
    c = model.config
    return c.num_attention_heads, getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads


# ------------------------------------------------------------------ the added parameters
class HeadDelta(torch.nn.Module):
    """Low-rank side path for the selected heads. Works beside NF4 weights (nothing is written into them). B starts at zero."""

    def __init__(self, model, heads: Sequence[Head], rank: int = 8, seed: int = 0):
        super().__init__()
        self.n_heads, self.hd = head_shape(model)
        hidden = model.config.hidden_size
        self.heads = sorted(set(heads)); self.by_layer = {}
        for l, h in self.heads:
            self.by_layer.setdefault(l, []).append(h)
        self.enabled = True
        self.p = torch.nn.ParameterDict()
        g = torch.Generator().manual_seed(seed)
        mods = attn_modules(model); dev = next(model.parameters()).device
        self.hooks = []
        for l, hs in self.by_layer.items():
            k = len(hs)
            for key, shape, zero in (("qa", (k, rank, hidden), False), ("qb", (k, self.hd, rank), True),
                                     ("oa", (k, rank, self.hd), False), ("ob", (k, hidden, rank), True)):
                t = torch.zeros(shape) if zero else torch.randn(shape, generator=g) / math.sqrt(shape[-1])
                self.p[f"{key}{l}"] = torch.nn.Parameter(t.to(dev))
            self.hooks.append(mods[l]["q_proj"].register_forward_hook(self._q_hook(l, hs)))
            self.hooks.append(mods[l]["o_proj"].register_forward_hook(self._o_hook(l, hs)))

    def _q_hook(self, l, hs):
        def hook(mod, inp, out):
            if not self.enabled:
                return out
            x = inp[0].float()                                                 # (B, T, hidden)
            d = torch.einsum("khr,krD,btD->btkh", self.p[f"qb{l}"], self.p[f"qa{l}"], x)
            full = out.float().clone().view(*out.shape[:-1], self.n_heads, self.hd)
            full[..., hs, :] = full[..., hs, :] + d
            return full.reshape(out.shape).to(out.dtype)
        return hook

    def _o_hook(self, l, hs):
        def hook(mod, inp, out):
            if not self.enabled:
                return out
            z = inp[0].float().view(*inp[0].shape[:-1], self.n_heads, self.hd)[..., hs, :]
            d = torch.einsum("kDr,krh,btkh->btD", self.p[f"ob{l}"], self.p[f"oa{l}"], z)
            return (out.float() + d).to(out.dtype)
        return hook

    def n_params(self):
        return sum(p.numel() for p in self.p.values())

    def remove(self):
        for h in self.hooks:
            h.remove()


def random_heads_matched(heads: Sequence[Head], n_heads: int, seed: int = 0) -> List[Head]:
    """Same number of heads in every layer as `heads`, drawn from the other heads (with replacement of the pool only if a layer is full)."""
    rng = random.Random(seed); by = {}
    for l, h in heads:
        by.setdefault(l, set()).add(h)
    out = []
    for l, s in by.items():
        pool = [h for h in range(n_heads) if h not in s]
        pool += [h for h in range(n_heads) if h in s][: max(0, len(s) - len(pool))]
        out += [(l, h) for h in rng.sample(pool, len(s))]
    return sorted(out)


# ------------------------------------------------------------------ localisation
def _margin(model, ids, y_clean, y_corr):
    logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
    lp = F.log_softmax(logits, -1)
    return lp[y_clean] - lp[y_corr]


def _capture(model, store, grad=False, patch=None):
    """pre-hooks on every o_proj: record its input (the concatenated head outputs); `patch`={(l,h): tensor} overwrites head slices."""
    n, hd = head_shape(model); hooks = []
    for l, m in attn_modules(model).items():
        def pre(mod, inp, l=l):
            z = inp[0]
            if patch:
                hs = [h for (a, h) in patch if a == l]
                if hs:
                    z = z.clone()
                    for h in hs:
                        z[:, -1, h * hd:(h + 1) * hd] = patch[(l, h)]           # last position only
            if grad and z.requires_grad:
                z.retain_grad()
            store[l] = z
            return (z,) + tuple(inp[1:])
        hooks.append(m["o_proj"].register_forward_pre_hook(pre))
    return hooks


def attribution_scores(model, pairs, scale: float = 1024.0) -> torch.Tensor:
    """pairs: [(clean_ids, corr_ids, y_clean, y_corr)]. score[l,h] ~ margin(clean) - margin(clean with the output of head (l,h) AT THE LAST
    POSITION taken from the corrupted run). This finds the heads that read the state directly at the prediction token, not heads that
    relay it at earlier positions. `scale` keeps fp16 gradients away from underflow and is divided out again."""
    n, hd = head_shape(model); mods = attn_modules(model); dev = next(model.parameters()).device
    S = torch.zeros(max(mods) + 1, n)
    model.eval()
    for clean, corr, y, yc in pairs:
        zc = {}; hooks = _capture(model, zc)
        with torch.no_grad():
            model(input_ids=torch.tensor([corr], device=dev), use_cache=False)
        for h in hooks:
            h.remove()
        z = {}; hooks = _capture(model, z, grad=True)
        emb = model.get_input_embeddings()(torch.tensor([clean], device=dev)).detach().requires_grad_(True)
        logits = model(inputs_embeds=emb, use_cache=False).logits[0, -1].float()
        lp = F.log_softmax(logits, -1)
        keys = sorted(z)
        grads = torch.autograd.grad(scale * (lp[y] - lp[yc]), [z[l] for l in keys])
        for h in hooks:
            h.remove()
        for l, g in zip(keys, grads):
            d = ((z[l][:, -1].detach().float() - zc[l][:, -1].float()) * (g[:, -1].float() / scale))[0].view(n, hd)
            S[l] += d.sum(-1).cpu()
    assert torch.isfinite(S).all() and S.abs().sum() > 0, "attribution scores are zero or not finite (gradient underflow?)"
    return S / max(1, len(pairs))


@torch.no_grad()
def exact_patch(model, pair, head: Head) -> float:
    clean, corr, y, yc = pair; n, hd = head_shape(model); dev = next(model.parameters()).device; l, h = head
    zc = {}; hooks = _capture(model, zc); model(input_ids=torch.tensor([corr], device=dev), use_cache=False)
    for x in hooks:
        x.remove()
    base = _margin(model, torch.tensor([clean], device=dev), y, yc)
    hooks = _capture(model, {}, patch={head: zc[l][:, -1, h * hd:(h + 1) * hd]})
    m = _margin(model, torch.tensor([clean], device=dev), y, yc)
    for x in hooks:
        x.remove()
    return float(base - m)


def select_heads(S: torch.Tensor, k: int) -> List[Head]:
    idx = torch.argsort(S.flatten(), descending=True)[:k].tolist()
    return sorted((i // S.shape[1], i % S.shape[1]) for i in idx)


# ------------------------------------------------------------------ data: a derivation and the derivation of the graph with one edge changed
def swap_item(prompt: str, rng: random.Random, kind: str = "reverse") -> Optional[dict]:
    import networkx as nx
    from hgcd import localtrace as LT
    s = LT.spec_of(prompt); E = list(s["edges"]); nodes = [k for k, _ in s["names"]]
    cand = []
    for i, (a, b) in enumerate(E):
        if kind in ("reverse", "any") and (b, a) not in E:
            cand.append(("reverse", E[:i] + [(b, a)] + E[i + 1:]))   # same position in the line
        if kind in ("remove", "any"):
            cand.append(("remove", E[:i] + E[i + 1:]))
    if kind in ("add", "any"):
        cand += [("add", sorted(E + [(u, v)])) for u in nodes for v in nodes if u != v and (u, v) not in E and (v, u) not in E]
    rng.shuffle(cand)
    t, ans = LT.derive(s, "local"); L = t.split("\n")
    for op, E2 in cand:
        g = nx.DiGraph(E2)
        if not E2 or not nx.is_directed_acyclic_graph(g):
            continue
        t2, ans2 = LT.derive(dict(s, edges=E2), "local"); L2 = t2.split("\n")
        L2[1] = ",".join(f"{a}->{b}" for a, b in E2)            # keep the order of E2 as written
        if L[2:] != L2[2:]:
            return dict(op=op, prompt=prompt, let=L[0], edges=L[1], edges2=L2[1], body="\n".join(L[2:] + [f"Answer: {ans}"]),
                        body2="\n".join(L2[2:] + [f"Answer: {ans2}"]))
    return None


def encode(enc, prompt_text: str, it: dict, eos: int, cut: int = 0) -> Optional[dict]:
    """enc: str -> list of ids. The written STATE is the edge line plus the first `cut` lines of the derivation (0: edges only, so the first
    difference is in the Parents table; 3: edges, Parents, Children, Descendants, so the first difference is in a method or search line).
    e1/e2 = the two states, b1/b2 = what follows. None when nothing after the state differs."""
    L1, L2 = it["body"].split("\n"), it["body2"].split("\n")
    if L1[cut:] == L2[cut:]:
        return None
    head = enc(prompt_text + it["let"] + "\n")
    e1 = enc("\n".join([it["edges"]] + L1[:cut]) + "\n"); e2 = enc("\n".join([it["edges2"]] + L2[:cut]) + "\n")
    r1, r2 = "\n".join(L1[cut:]), "\n".join(L2[cut:])
    b1 = enc(r1) + [eos]; b2 = enc(r2) + [eos]
    d = next((i for i in range(min(len(b1), len(b2))) if b1[i] != b2[i]), None)
    return None if d is None else dict(head=head, e1=e1, e2=e2, b1=b1, b2=b2, d=d, kind=_line_kind(r1, r2))


def _line_kind(b1: str, b2: str) -> str:
    for x, y in zip(b1.split("\n"), b2.split("\n")):
        if x != y:
            return next((n for p, n in (("Parents", "table"), ("Children", "table"), ("Descendants", "descendants"), ("Method", "method"), ("Go up", "search")) if x.startswith(p)), "search")
    return "none"


def patch_pair(x: dict):
    """(clean_ids, corrupted_ids, y_clean, y_corr). Only the last position (where the next token is predicted) is patched, so the two
    sequences may differ in length: search and method lines, and added or removed edges, are usable."""
    pre = x["b1"][:x["d"]]
    return x["head"] + x["e1"] + pre, x["head"] + x["e2"] + pre, x["b1"][x["d"]], x["b2"][x["d"]]


@torch.no_grad()
def follow_stats(model, items) -> dict:
    """State following: with edge line E (resp. E') written, does the model prefer the token that E (resp. E') implies at the first difference?
    Reported per line kind: table lines = reading edges; search lines = executing the queue. Separates the two explanations of the errors."""
    dev = next(model.parameters()).device; res = {}
    for x in items:
        pre = x["b1"][:x["d"]]; y1, y2 = x["b1"][x["d"]], x["b2"][x["d"]]
        m1 = float(_margin(model, torch.tensor([x["head"] + x["e1"] + pre], device=dev), y1, y2))
        m2 = float(_margin(model, torch.tensor([x["head"] + x["e2"] + pre], device=dev), y1, y2))
        r = res.setdefault(x["kind"], [0, 0, 0]); r[0] += 1; r[1] += (m1 > 0) and (m2 < 0); r[2] += m1 - m2
    return {k: dict(n=v[0], both=v[1] / v[0], mean_shift=v[2] / v[0]) for k, v in res.items()}


# ------------------------------------------------------------------ stage 2
def ce_tail(model, ids: List[int], start: int):
    """mean CE of ids[start:] given what precedes them."""
    dev = next(model.parameters()).device
    t = torch.tensor([ids], device=dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        logits = model(input_ids=t, use_cache=False).logits[0, start - 1:-1]
    return F.cross_entropy(logits.float(), t[0, start:])


def stage2_loss(model, x: dict, lam: float, max_len: int = 1800):
    a = (x["head"] + x["e1"] + x["b1"])[:max_len]; na = len(x["head"])
    loss = ce_tail(model, a, na)
    if lam:
        b = (x["head"] + x["e2"] + x["b2"])[:max_len]; nb = len(x["head"]) + len(x["e2"])   # the changed edge line itself is never a target
        loss = loss + lam * ce_tail(model, b, nb)
    return loss


def train_stage2(model, params, items, lam, lr=5e-4, accum=8, log=print, hours=0.5):
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0); t0 = time.time(); hist = []
    scaler = torch.amp.GradScaler("cuda", enabled=params[0].device.type == "cuda")
    for i, x in enumerate(items):
        loss = stage2_loss(model, x, lam); scaler.scale(loss / accum).backward(); hist.append(loss.item())
        if (i + 1) % accum == 0 or i + 1 == len(items):
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if (i + 1) % (accum * 10) == 0:
                log(f"  stage2 {i + 1}/{len(items)} loss {sum(hist[-80:]) / len(hist[-80:]):.4f} ({(time.time() - t0) / 60:.1f} min)")
            if (time.time() - t0) / 3600 > hours:
                break
    return hist


# ------------------------------------------------------------------ real run
def run(a):
    from hgcd import distill as D, localtrace as LT
    from hgcd.cladder4 import ANS
    from hgcd.lm import LM
    from hgcd.pairs import get_e4a
    from peft import PeftModel
    os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    lm = LM(a.model, device_map="cuda:0", load_in_4bit=a.load_in_4bit)
    model = PeftModel.from_pretrained(lm.model, a.adapter, is_trainable=a.arm == "full_swap")
    model.eval(); lm.model = model; model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    enc = lambda s: lm.tok(s, add_special_tokens=False).input_ids
    rng = random.Random(a.seed)

    def make(n, seed, kind):
        base = LT.train_items(n * 3, seed, False, "local"); out = []
        for it in base:
            s = swap_item(it["prompt"], rng, kind)
            x = s and encode(enc, lm.prompt([{"role": "user", "content": s["prompt"] + ANS}]), s, lm.tok.eos_token_id, cut=(0, 3)[len(out) % 2])
            if x:
                out.append(x)
            if len(out) >= n:
                break
        return out
    # seeds 700/800 are disjoint from the stage-1 seed 100
    held = make(a.n_follow, 800, "reverse")
    before = follow_stats(model, held); D._log(f"follow before {before}")
    if all(v["both"] >= 0.90 for v in before.values()) and not a.force:       # gate G1: nothing to repair
        json.dump(dict(arm=a.arm, follow_before=before, stopped="G1"), open(f"{a.outdir}/summary.json", "w")); D._log("STOP at gate G1"); return
    loc = make(a.n_loc * 4, 700, "any")
    # sel_plain spends one forward per item instead of two, so it gets twice the items
    train = make(a.n_train * (2 if a.arm == "sel_plain" else 1), 900, "any")
    # localise on pairs where the stage-1 model DOES follow the state: there the transmitting heads are visible
    dev = next(model.parameters()).device
    good = {}                                                   # line kind -> pairs
    for x in loc:
        pp = patch_pair(x); g = good.setdefault(x["kind"], [])
        if len(g) >= a.n_loc // 2:
            continue
        with torch.no_grad():
            if _margin(model, torch.tensor([pp[0]], device=dev), pp[2], pp[3]) > 0 > _margin(model, torch.tensor([pp[1]], device=dev), pp[2], pp[3]):
                g.append(pp)
    good = {k: v for k, v in good.items() if len(v) >= 8}
    D._log(f"localisation pairs per line kind {({k: len(v) for k, v in good.items()})}")
    assert sum(map(len, good.values())) >= 20, "too few pairs where the model follows the state: localisation is not possible, stop"
    model.enable_input_require_grads()

    def balanced(part):                                          # every line kind gets the same weight
        per = {k: attribution_scores(model, v[part::2]) for k, v in good.items()}
        return sum(per.values()) / len(per), per
    S1, per1 = balanced(0); S2, per2 = balanced(1); S = (S1 + S2) / 2
    sel = select_heads(S, a.k); overlap = len(set(select_heads(S1, a.k)) & set(select_heads(S2, a.k))) / a.k
    probe = [p for v in good.values() for p in v[:4]]
    exact = {f"{l}.{h}": sum(exact_patch(model, p, (l, h)) for p in probe) / len(probe) for l, h in sel}
    by_kind = {k: select_heads((per1[k] + per2[k]) / 2, a.k) for k in good}
    json.dump(dict(selected=sel, split_half_overlap=overlap, exact=exact, scores=S.tolist(), top_by_kind=by_kind,
                   pairs={k: len(v) for k, v in good.items()}), open(f"{a.outdir}/heads.json", "w"))
    D._log(f"split-half overlap of the top {a.k}: {overlap:.2f}; exact patch positive for {sum(v > 0 for v in exact.values())}/{len(exact)}")
    if (overlap < 0.5 or sum(v > 0 for v in exact.values()) < 2 * len(exact) / 3) and not a.force:          # gate G2
        json.dump(dict(arm=a.arm, follow_before=before, stopped="G2"), open(f"{a.outdir}/summary.json", "w")); D._log("STOP at gate G2"); return
    heads = random_heads_matched(sel, head_shape(model)[0], a.seed) if a.arm == "rand_swap" else sel
    delta = None
    if a.arm == "full_swap":
        params = [p for n, p in model.named_parameters() if "lora_" in n]
        for p in params:
            p.data = p.data.float()
    else:
        delta = HeadDelta(model, heads, a.rank, a.seed); params = list(delta.parameters())
    D._log(f"{a.arm}: {sum(p.numel() for p in params)} trainable parameters")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.train()
    for m in model.modules():                       # no dropout in any arm
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    train_stage2(model, params, train, 0.0 if a.arm == "sel_plain" else a.lam, a.lr, log=D._log, hours=a.hours)
    model.eval(); model.gradient_checkpointing_disable()
    if delta is not None:
        torch.save(dict(heads=delta.heads, rank=a.rank, state=delta.state_dict()), f"{a.outdir}/head_delta.pt")
    else:
        model.save_pretrained(f"{a.outdir}/adapter")
    after = follow_stats(model, held); D._log(f"follow after {after}")
    summ = dict(arm=a.arm, follow_before=before, follow_after=after)
    model.config.use_cache = True
    for name, P, budget in (("e4a", get_e4a()[:a.e4a_n], 700), ("big", LT.big_pairs(a.big_n, 9001), 1100)):
        qs = [(x["id"] + k, x["prompt_" + k], x["label_" + k]) for k in "ab" for x in P]
        raw = D.generate_eval(lm, [lm.prompt([{"role": "user", "content": q[1] + ANS}]) for q in qs], argparse.Namespace(bs=a.bs, max_new=budget))
        rows = []
        for q, r in zip(qs, raw):
            ans = r.rsplit("Answer:", 1)[-1].strip().lower()[:3]
            rows.append(dict(key=q[0], gold=q[2], ok=ans.startswith(q[2]), error=LT.first_error(r, q[1], "local"), raw=r))
        with gzip.open(f"{a.outdir}/items_{name}.jsonl.gz", "wt") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        k = len(P); ok = [r["ok"] for r in rows]
        summ[name] = dict(n_pairs=k, pair=sum(ok[i] and ok[i + k] for i in range(k)) / k, acc=sum(ok) / len(ok), chain_right=sum(r["error"] == "none" for r in rows) / len(rows))
        json.dump(summ, open(f"{a.outdir}/summary.json", "w"), indent=1); D._log(f"{name} {summ[name]}")


# ------------------------------------------------------------------ selftest (CPU, tiny random models)
def tiny(kind: str):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    kw = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
              head_dim=16, max_position_embeddings=4096, attention_dropout=0.0)
    m = (Qwen3ForCausalLM(Qwen3Config(**kw)) if kind == "qwen3" else LlamaForCausalLM(LlamaConfig(**kw))).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def plant(model, head: Head, weak: float = 0.03):
    """Make one head the main route between positions: other heads' o_proj columns and all MLPs are shrunk."""
    n, hd = head_shape(model); l, h = head
    for li, m in attn_modules(model).items():
        W = m["o_proj"].weight
        for hj in range(n):
            W[:, hj * hd:(hj + 1) * hd] *= 6.0 if (li, hj) == head else weak
    for layer in model.model.layers:
        layer.mlp.down_proj.weight *= weak


def toy_batch(rng, n):
    """'<noise> e=A<noise>:' -> 'x' and with B -> 'y': the next token depends only on the written state symbol."""
    out = []
    for _ in range(n):
        pre = [rng.randrange(40, 60) for _ in range(3)] + [10]; post = [rng.randrange(60, 80) for _ in range(4)] + [11]
        out.append(dict(head=pre, e1=[20], e2=[21], b1=post + [30], b2=post + [31], d=len(post), kind="toy"))
    return out


def selftest():
    t0 = time.time(); torch.set_num_threads(1)
    for kind in ("qwen3", "llama"):
        print(f"== {kind}")
        m = tiny(kind); ids = torch.randint(0, 128, (1, 12), generator=torch.Generator().manual_seed(1))
        base = m(input_ids=ids, use_cache=False).logits
        heads = [(1, 2), (2, 0)]; d = HeadDelta(m, heads, rank=4)
        assert torch.equal(m(input_ids=ids, use_cache=False).logits, base); print(" [ok] zero-initialised delta: logits identical to the base model")
        with torch.no_grad():
            for k, p in d.p.items():
                if k[1] == "b":
                    p.normal_(0, 0.3)
        on = m(input_ids=ids, use_cache=False).logits
        assert (on - base).abs().max() > 1e-3
        d.enabled = False; assert torch.equal(m(input_ids=ids, use_cache=False).logits, base); d.enabled = True
        print(f" [ok] trained-size delta changes logits (max {(on - base).abs().max().item():.3f}); disabled: identical again")
        mods = attn_modules(m); x = torch.randn(1, 5, 64); q_on = mods[1]["q_proj"](x); d.enabled = False; q_off = mods[1]["q_proj"](x); d.enabled = True
        diff = (q_on - q_off).view(1, 5, 4, 16).abs().amax((0, 1, 3))
        assert diff[2] > 0 and all(diff[h] == 0 for h in (0, 1, 3))
        z = torch.randn(1, 5, 64); z[..., 32:48] = 0                       # silence head 2 of layer 1
        o_on = mods[1]["o_proj"](z); d.enabled = False; o_off = mods[1]["o_proj"](z); d.enabled = True
        assert torch.equal(o_on, o_off); print(" [ok] q_proj: only the rows of the selected head move; o_proj: no effect when that head is silent")
        full = m(input_ids=ids, use_cache=False).logits
        out = m(input_ids=ids[:, :6], use_cache=True); step = [out.logits]
        for i in range(6, 12):
            out = m(input_ids=ids[:, i:i + 1], past_key_values=out.past_key_values, use_cache=True); step.append(out.logits)
        assert torch.allclose(torch.cat(step, 1), full, atol=1e-4); print(" [ok] KV-cached decoding with the hooks equals the full forward")
        frozen = {n: p.clone() for n, p in m.named_parameters()}
        opt = torch.optim.SGD(d.parameters(), lr=0.1); F.cross_entropy(m(input_ids=ids, use_cache=False).logits[0, :-1], ids[0, 1:]).backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in d.parameters()) and all(p.grad is None for p in m.parameters()); opt.step()
        assert all(torch.equal(frozen[n], p) for n, p in m.named_parameters()); print(f" [ok] gradient reaches all {d.n_params()} new parameters and no frozen one")
        d.remove()

        planted = (1, 1); m = tiny(kind); plant(m, planted); rng = random.Random(0)
        pairs = [patch_pair(x) for x in toy_batch(rng, 12)]
        pairs = [(c, k, y, yc) if _margin(m, torch.tensor([c]), y, yc) - _margin(m, torch.tensor([k]), y, yc) > 0 else (c, k, yc, y) for c, k, y, yc in pairs]
        S = attribution_scores(m, pairs); top = select_heads(S, 1)
        E = torch.tensor([[sum(exact_patch(m, p, (l, h)) for p in pairs) / len(pairs) for h in range(4)] for l in range(3)])
        r = float(torch.corrcoef(torch.stack([S.flatten(), E.flatten()]))[0, 1])
        assert top == [planted] and select_heads(E, 1) == [planted] and r > 0.9
        print(f" [ok] localisation ranks the planted head {planted} first; attribution vs exact patching r={r:.3f}")

        def flip(model, items):
            s = follow_stats(model, items)["toy"]; return s["both"]
        rand = random_heads_matched(top, 4, 1); assert rand[0][0] == planted[0] and rand != top
        res = {}
        for name, hs in (("selected", top), ("random", rand)):
            m = tiny(kind); plant(m, planted); d = HeadDelta(m, hs, rank=8); rng = random.Random(0); held = toy_batch(random.Random(99), 40)
            f0 = flip(m, held)
            train_stage2(m, list(d.parameters()), toy_batch(rng, 640), lam=1.0, lr=1e-1, accum=8, log=lambda s: None)
            res[name] = (f0, flip(m, held))
            d.remove()
        assert res["selected"][1] > 0.95
        print(f" [ok] state swap flips the output, held-out both-directions rate: selected {res['selected'][0]:.2f} -> {res['selected'][1]:.2f}; "
              f"random same-layer head {res['random'][0]:.2f} -> {res['random'][1]:.2f} (toy, not evidence for the method)")

    print("== derivation data (hgcd.localtrace, character tokenizer)")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from hgcd import localtrace as LT, synth
    synth.COMPOUND = True; rng = random.Random(3); n = same = 0; kinds = {}
    enc = lambda s: [min(ord(c), 127) for c in s]
    late = {}; aligned = tried = 0
    while n < 60:
        it = synth.make_item(rng, "backadj", rng.randint(4, 6))
        sw = swap_item(it["prompt"], rng, "reverse") if it else None
        if not sw:
            continue
        y = encode(enc, "P\n", sw, 0, cut=3)
        if y:
            tried += 1; aligned += len(patch_pair(y)[0]) == len(patch_pair(y)[1]); late[y["kind"]] = late.get(y["kind"], 0) + 1
            assert y["b1"][:y["d"]] == y["b2"][:y["d"]] and y["kind"] in ("method", "search")
        x = encode(enc, "P\n", sw, 0); pp = patch_pair(x)
        assert pp[0] != pp[1] and pp[2] != pp[3]
        E2 = [tuple(e.split("->")) for e in sw["edges2"].split(",")]
        t2, a2 = LT.derive(dict(LT.spec_of(sw["prompt"]), edges=E2), "local")
        assert sw["body2"] == "\n".join(t2.split("\n")[2:] + [f"Answer: {a2}"])
        n += 1; kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1; same += sw["body"].split("Answer:")[1] == sw["body2"].split("Answer:")[1]
    print(f" [ok] {n} reversed-edge pairs: equal length, continuation equals derive(E'); first differing line {kinds}; answer unchanged in {same}")
    print(f" [ok] state = edges + tables (cut=3): first differing line {late}; equal length {aligned}/{tried}, all usable with last-position patching")
    ops = {}; uneven = None
    for _ in range(400):
        it = synth.make_item(rng, "backadj", rng.randint(4, 6))
        sw = swap_item(it["prompt"], rng, "any") if it else None
        if sw:
            ops[sw["op"]] = ops.get(sw["op"], 0) + 1
            y = encode(enc, "P\n", sw, 0, cut=3)
            if y and len(patch_pair(y)[0]) != len(patch_pair(y)[1]):
                uneven = patch_pair(y)
    assert set(ops) == {"reverse", "remove", "add"} and uneven
    mm = tiny("llama"); attribution_scores(mm, [uneven]); exact_patch(mm, uneven, (1, 1))
    print(f" [ok] kind='any' yields all three edge changes {ops}; patching runs on a pair of unequal length {len(uneven[0])} vs {len(uneven[1])}")
    m = tiny("qwen3"); loss = stage2_loss(m, x, 1.0); print(f" [ok] stage-2 loss on a real derivation: {loss.item():.3f} (ln 128 = {math.log(128):.3f})")
    print(f"SELFTEST PASSED in {time.time() - t0:.1f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--model"); ap.add_argument("--adapter"); ap.add_argument("--outdir", default="out")
    ap.add_argument("--arm", choices=("sel_swap", "rand_swap", "sel_plain", "full_swap"), default="sel_swap")
    ap.add_argument("--k", type=int, default=32); ap.add_argument("--rank", type=int, default=8); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--hours", type=float, default=0.7); ap.add_argument("--n_train", type=int, default=600)
    ap.add_argument("--n_loc", type=int, default=64); ap.add_argument("--n_follow", type=int, default=200); ap.add_argument("--e4a_n", type=int, default=200)
    ap.add_argument("--big_n", type=int, default=60); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--force", action="store_true", help="run past gates G1 and G2")
    a = ap.parse_args()
    return selftest() if a.selftest else run(a)


if __name__ == "__main__":
    main()

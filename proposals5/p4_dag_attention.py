"""P4, edge-line bias: a learned, typed, directed attention bias built from the edge line the model has just written.

For a query token on a reasoning line there are two anchors, both read from the text written so far (a variable counts once a delimiter follows it):
    head   the first variable completed in the current segment (after the last newline or ';'): the node being listed or expanded
    last   the last variable completed in that segment: the node the model is standing on while it walks a path
Every key token that belongs to an edge of the model's own edge line gets, per layer, per head and per anchor u, one of three learned additive biases
on the attention logit:     out  the edge is u->v          in  the edge is v->u          other  the edge does not touch u
Nothing else is computed from the graph: no ancestor, collider, path or d-separation (that would be the rule engine inside the mask).
Row i depends only on tokens <= i, so the full pass and the KV-cached generation build the same bias.

Use with a HuggingFace Qwen3 or Llama causal LM (greedy or sampling, not beam search):
    eb = EdgeLineBias(model, piece=lambda i: tok.decode([i])).attach()
    eb.start(prompt_len)          # where the completion begins in the left-padded batch (int, or one per row); the bias reads only from there
    model.generate(...)
    python proposals5/p4_dag_attention.py --selftest
    python proposals5/p4_dag_attention.py --gate results/kaggle_out_R85_b/distill_d_trace_v3/items_cladder.csv     # CPU gate: parser coverage
    python proposals5/p4_dag_attention.py --model Qwen/Qwen3-8B --load_in_4bit --arm bias --outdir out             # pilot (GPU)
"""
from __future__ import annotations

import argparse, json, math, os, random, re, sys, time

import torch
from torch import nn

VAR = r"(?:X|Y|V\d+)"
EDGE = rf"{VAR}\s*(?:->|<-)\s*{VAR}"
EDGE_LINE = re.compile(rf"^\s*{EDGE}(?:\s*,\s*{EDGE})*\s*,?\s*$")
PAIR = re.compile(rf"({VAR})\s*(->|<-)\s*({VAR})")   # "A<-B" is the edge B->A
MENTION = re.compile(rf"(?<![A-Za-z0-9_])({VAR})(?=[^A-Za-z0-9_])")     # complete only once a delimiter follows
NONE, OUT, IN, OTHER = 0, 1, 2, 3
MODES = ("bias", "perm", "undirected", "hard")
FILL = torch.finfo(torch.float16).min     # survives an autocast to fp16


class Tracker:
    """Incremental reader of one completion. push(piece) once per token; everything about position i uses pieces[0..i] only."""

    def __init__(self, mode="bias", seed=0, override=None, cut_into=(), cut_out=()):
        self.mode, self.seed, self.override = mode, seed, override
        self.cut_into, self.cut_out = set(cut_into), set(cut_out)
        self.text, self.spans, self.anchor = "", [], []
        self.ready_at, self.edges, self.keys, self.perm = None, [], {}, {}
        self._types = {}

    def push(self, piece: str):
        i = len(self.spans)
        self.spans.append((len(self.text), len(self.text) + len(piece)))
        self.text += piece
        if self.ready_at is None and "\n" in piece:
            self._find_edge_line(i)
        segment = self.text[max(self.text.rfind("\n"), self.text.rfind(";")) + 1:]
        found = [m.group(1) for m in MENTION.finditer(segment)]
        self.anchor.append((found[0], found[-1]) if found and self.ready_at is not None else None)

    def _find_edge_line(self, i):
        start = 0
        for line in self.text.split("\n")[:-1]:
            if EDGE_LINE.match(line):
                chunks = list(PAIR.finditer(line))
                written = [(m.group(1), m.group(3))[::1 if m.group(2) == "->" else -1] for m in chunks]
                self.edges = written
                if self.override is not None:                   # unchanged edges keep their own tokens; new edges take the changed ones
                    new = [e for e in self.override if e not in written]
                    if len(self.override) != len(written):
                        raise ValueError("override must keep the number of edges")
                    self.edges = [e if e in self.override else new.pop(0) for e in written]
                for k, m in enumerate(chunks):                  # key tokens of edge k: tokens that overlap the chunk "a->b"
                    a, b = start + m.start(), start + m.end()
                    for j, (s, e) in enumerate(self.spans):
                        if s < b and e > a:
                            self.keys.setdefault(j, []).append(k)
                if self.mode == "perm":                         # control: same degrees and edge count, wrong addressing
                    vs = sorted({v for e in self.edges for v in e})
                    rng = random.Random(f"{self.seed}|{line}")
                    und = lambda f: sorted((f[a], f[b]) for a, b in self.edges)
                    ident = dict(zip(vs, vs))
                    for _ in range(50):
                        p = vs[:]; rng.shuffle(p); self.perm = dict(zip(vs, p))
                        if und(self.perm) != und(ident):
                            break
                self.ready_at = i
                return
            start += len(line) + 1

    def types(self, u: str):
        """{key position: relation of that edge token to the anchor u}."""
        if u not in self._types:
            v, out = self.perm.get(u, u), {}
            for j, ks in self.keys.items():
                best = OTHER
                for k in ks:
                    a, b = self.edges[k]
                    if b in self.cut_into or a in self.cut_out:
                        continue
                    if v == a:
                        best = OUT; break
                    if v == b:
                        best = OUT if self.mode == "undirected" else IN; break
                out[j] = best
            self._types[u] = out
        return self._types[u]

    def truncate(self, n: int):
        if n >= len(self.spans):
            return
        self.text = self.text[:self.spans[n][0]] if n else ""
        del self.spans[n:], self.anchor[n:]
        if self.ready_at is not None and n <= self.ready_at:
            self.ready_at, self.edges, self.keys, self.perm, self._types = None, [], {}, {}, {}


class EdgeLineBias(nn.Module):
    def __init__(self, model, piece, layers=None, mode="bias", init=0.0):
        super().__init__()
        assert mode in MODES
        inner = model
        while not (hasattr(inner, "layers") and hasattr(inner, "embed_tokens")):   # CausalLM, PeftModel -> decoder
            inner = inner.get_base_model().model if hasattr(inner, "get_base_model") else inner.model
        self._inner, self._cfg = [inner], inner.config                            # list: do not register the LLM as a child
        self.layers = list(range(len(inner.layers))) if layers is None else list(layers)
        n_heads = inner.config.num_attention_heads
        dev = next(inner.parameters()).device
        self.table = nn.Parameter(torch.full((len(self.layers), n_heads, 2, 3), float(init), device=dev, dtype=torch.float32))
        self.mode, self.piece, self.handles = mode, piece, []
        self.prompt_len, self.rows, self.rel = None, [], None

    # ---- state
    def start(self, prompt_len: int, seeds=None, overrides=None, cut_into=(), cut_out=()):
        """Call before every new sequence batch (training example or generate call)."""
        self.prompt_len, self._kw = prompt_len, dict(seeds=seeds, overrides=overrides, cut_into=cut_into, cut_out=cut_out)
        self.rows, self.rel = [], None

    def _row(self, b):
        k = self._kw
        return Tracker(self.mode, seed=k["seeds"][b] if k["seeds"] else b, override=k["overrides"][b] if k["overrides"] else None,
                       cut_into=k["cut_into"], cut_out=k["cut_out"])

    def _before_decoder(self, module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        assert self.prompt_len is not None and ids is not None, "call start(prompt_len) before the forward pass; pass input_ids"
        cache = kwargs.get("cache", kwargs.get("past_key_values"))
        off = int(cache.get_seq_length()) if cache is not None else 0
        B, q = ids.shape
        starts = self.prompt_len if isinstance(self.prompt_len, (list, tuple)) else [self.prompt_len] * B
        if not self.rows or off == 0:
            self.rows = [self._row(b) for b in range(B)]
        assert len(self.rows) == B, "batch size changed: call start() again"
        rel = torch.zeros(2, B, q, off + q, dtype=torch.long)         # channel 0: head anchor, 1: last anchor
        any_ = False
        for b, row in enumerate(self.rows):
            P = starts[b]
            row.truncate(max(0, off - P))                                        # after cache.crop, replay from there
            assert len(row.spans) == max(0, off - P), "tokens were skipped"
            new = ids[b].tolist()
            for i in range(q):
                p = off + i
                if p < P:
                    continue
                row.push(self.piece(new[i]))
                for c, u in enumerate(row.anchor[p - P] or ()):
                    for j, t in row.types(u).items():
                        rel[c, b, i, P + j] = t; any_ = True
        self.rel = rel.to(ids.device) if any_ else None

    def _before_attn(self, idx):
        def hook(module, args, kwargs):
            if self.rel is None:
                return None
            h = kwargs.get("hidden_states", args[0] if args else None)
            _, B, q, kv = self.rel.shape
            mask = kwargs.get("attention_mask")
            if mask is None:                                                     # plain causal mask was skipped
                i = torch.arange(q, device=h.device)[:, None]; j = torch.arange(kv, device=h.device)[None]
                mask = (j <= kv - q + i)[None, None]
            mask = mask[..., :kv]
            if mask.dtype == torch.bool:
                mask = torch.zeros(mask.shape, device=h.device, dtype=h.dtype).masked_fill(~mask, max(FILL, torch.finfo(h.dtype).min))
            t = self.table[self.layers.index(idx)]                               # H x 2 x 3
            rel = self.rel.to(h.device)
            full = torch.cat([torch.zeros_like(t[..., :1]), t], -1)              # H x 2 x 4, column 0 = not an edge token
            bias = (full[:, 0][:, rel[0]] + full[:, 1][:, rel[1]]).permute(1, 0, 2, 3)      # B x H x q x kv
            if self.mode == "hard":                                              # ablation: edges touching neither anchor are invisible
                touched = ((rel == OUT) | (rel == IN)).any(0)
                bias = bias.masked_fill(((rel == OTHER).any(0) & ~touched)[:, None], FILL)
            new = (mask.to(torch.float32) + bias).clamp(min=FILL).to(mask.dtype)
            return args, {**kwargs, "attention_mask": new}
        return hook

    def attach(self):
        inner = self._inner[0]
        self.handles = [inner.register_forward_pre_hook(self._before_decoder, with_kwargs=True)]
        self.handles += [inner.layers[i].self_attn.register_forward_pre_hook(self._before_attn(i), with_kwargs=True) for i in self.layers]
        return self

    def detach_hooks(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# ---------------------------------------------------------------- pilot on a real model (GPU)

def run(a):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import gzip
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    from hgcd import localtrace as T
    from hgcd.cladder4 import ANS
    from hgcd.cladder import parse_yes
    from hgcd.pairs import get_e4a
    from hgcd.selftrain import LORA_TARGETS
    os.makedirs(a.outdir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16) if a.load_in_4bit else None
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=q, device_map={"": 0} if torch.cuda.is_available() else "cpu", dtype=torch.float16 if torch.cuda.is_available() else torch.float32, attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    if a.load:                                                      # evaluation in a second kernel
        from peft import load_peft_weights, set_peft_model_state_dict
        set_peft_model_state_dict(model, load_peft_weights(f"{a.load}/adapter"))
    lora = [p for p in model.parameters() if p.requires_grad]
    for p in lora:
        p.data = p.data.float()
    eb = None
    groups = [dict(params=lora, lr=a.lr, weight_decay=0.0)]
    if a.arm != "lora":
        eb = EdgeLineBias(model, piece=lambda i: tok.decode([i]), mode=a.arm).attach()
        groups.append(dict(params=[eb.table], lr=a.lr_bias, weight_decay=0.0))
        if a.load:
            eb.table.data.copy_(torch.load(f"{a.load}/edge_bias.pt"))

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p + ANS}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if not a.load:
        enc = []                                   # long items are dropped before training, so every arm takes the same optimizer steps
        for it in T.train_items(a.n_train, 100, True, a.fmt):
            pre = tok(chat(it["prompt"]), add_special_tokens=False).input_ids
            post = tok(it["trace"].strip() + f"\nAnswer: {it['label']}", add_special_tokens=False).input_ids + [tok.eos_token_id]
            if len(pre) + len(post) <= a.max_len:
                enc.append((pre, post))
        opt = torch.optim.AdamW(groups); scaler = torch.amp.GradScaler("cuda")
        n_steps = math.ceil(len(enc) / 8)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps))))
        order = list(range(len(enc))); random.Random(0).shuffle(order); model.train(); t0 = time.time()
        dec = model.get_base_model()
        print(f"{len(enc)} items, {n_steps} optimizer steps", flush=True)
        for k, i in enumerate(order):
            pre, post = enc[i]
            ids = torch.tensor([pre + post], device=model.device)
            if eb is not None:
                eb.start(len(pre), seeds=[i])
            with torch.autocast("cuda", dtype=torch.float16):
                h = dec.model(input_ids=ids, use_cache=False).last_hidden_state
                logits = dec.lm_head(h[0, len(pre) - 1:-1])          # target positions only
            loss = torch.nn.functional.cross_entropy(logits.float(), ids[0, len(pre):])
            scaler.scale(loss / 8).backward()
            if (k + 1) % 8 == 0 or k + 1 == len(order):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(lora, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
                if (k + 1) % 80 == 0:
                    w = "" if eb is None else " |out-other| %.3f |in-other| %.3f" % tuple((eb.table[..., c] - eb.table[..., 2]).abs().mean().item() for c in (0, 1))
                    print(f"{(time.time() - t0) / 60:.1f} min item {k + 1} loss {loss.item():.4f}{w}", flush=True)
    model.eval(); model.config.use_cache = True; model.gradient_checkpointing_disable()
    if not a.load:
        model.save_pretrained(f"{a.outdir}/adapter")
        if eb is not None:
            torch.save(eb.table.detach().cpu(), f"{a.outdir}/edge_bias.pt")

    def gen(prompts, forced=None, overrides=None, budget=700):
        """forced: per prompt a teacher-written beginning of the completion."""
        outs, bs = [], 4 if forced else a.bs         # a biased prefill costs B x heads x L x L floats
        for s in range(0, len(prompts), bs):
            batch = [tok(chat(p), add_special_tokens=False).input_ids for p in prompts[s:s + bs]]
            beg = [tok(f, add_special_tokens=False).input_ids for f in forced[s:s + bs]] if forced else [[]] * len(batch)
            L = max(len(x) + len(f) for x, f in zip(batch, beg))
            ids = torch.tensor([[tok.pad_token_id] * (L - len(x) - len(f)) + x + f for x, f in zip(batch, beg)], device=model.device)
            am = torch.tensor([[0] * (L - len(x) - len(f)) + [1] * (len(x) + len(f)) for x, f in zip(batch, beg)], device=model.device)
            if eb is not None:
                eb.start([L - len(f) for f in beg], seeds=list(range(s, s + len(batch))), overrides=overrides[s:s + bs] if overrides else None)
            with torch.no_grad():
                o = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=budget, do_sample=False, pad_token_id=tok.pad_token_id)
            outs += [(forced[s + i] if forced else "") + tok.decode(r[L:], skip_special_tokens=True) for i, r in enumerate(o)]
        return outs

    def save(name, rows, summ):
        with gzip.open(f"{a.outdir}/{name}.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(name, summ, flush=True); json.dump(summ, open(f"{a.outdir}/{name}.json", "w"))
    pairs = get_e4a()[:a.n_eval]; big = T.big_pairs(a.n_big, 9001)
    sets = a.sets.split(",")

    def ev(tag, name, P_):
        ps = [x["prompt_a"] for x in P_] + [x["prompt_b"] for x in P_]; gold = [x["label_a"] for x in P_] + [x["label_b"] for x in P_]
        out = gen(ps, budget=1100 if name == "big" else 700); ok = [parse_yes(o) == g for o, g in zip(out, gold)]; n = len(P_)
        err = [T.first_error(o, p, a.fmt) for o, p in zip(out, ps)]
        save(tag, [dict(prompt=p, raw=o, ok=k_, error=e) for p, o, k_, e in zip(ps, out, ok, err)],
             dict(acc=sum(ok) / len(ok), pair=sum(ok[i] and ok[n + i] for i in range(n)) / n, chain=err.count("none") / len(err)))
    for name, P_ in (("e4a", pairs), ("big", big)):
        if name in sets:
            ev(name, name, P_)
        if "ablate" in sets and eb is not None:          # trained model, the channel damaged at inference only
            keep = eb.table.detach().clone(); eb.table.data.zero_(); ev(f"{name}_zero", name, P_); eb.table.data.copy_(keep)
            mode, eb.mode = eb.mode, "perm"; ev(f"{name}_permuted", name, P_); eb.mode = mode
    if "cladder" in sets and a.n_cladder:                                         # forgetting check on the 165 CLADDER back-door items
        from hgcd.cladder import load
        from hgcd.reader import inputs
        rec = inputs()["llama"]; full = load("full_v1.5_default.csv"); full["id"] = full["id"].astype(str); f = full.set_index("id")
        ids = [i for i in rec if f.loc[i, "query_type"] == "backadj"][:a.n_cladder]
        out = gen([f.loc[i, "prompt"] for i in ids]); ok = [parse_yes(o) == rec[i][2] for o, i in zip(out, ids)]
        save("cladder", [dict(id=i, raw=o, ok=k_) for i, o, k_ in zip(ids, out, ok)], dict(acc=sum(ok) / len(ok)))
    # state following (survey M): the written edge line is replaced by that of the edge-swapped partner; does the rest follow it?
    todo = []
    for x in pairs[:a.n_follow if "follow" in sets else 0]:
        sa, sb = T.spec_of(x["prompt_a"]), T.spec_of(x["prompt_b"])
        da, db = T.derive(sa, a.fmt)[0].split("\n"), T.derive(sb, a.fmt)[0].split("\n")
        if len(sa["edges"]) == len(sb["edges"]) and da[0] == db[0] and da[2:] != db[2:]:
            todo.append((x["prompt_a"], da, db, [tuple(e) for e in sb["edges"]]))
    arms = [("text_swap", 1, None)] + ([("bias_swap", 0, [t[3] for t in todo])] if eb is not None else [])
    for name, which, ov in arms if todo else []:                     # text_swap: the text says graph B; bias_swap: the text says A, only the bias says B
        out = gen([t[0] for t in todo], forced=[t[1][0] + "\n" + t[1 + which][1] + "\n" for t in todo], overrides=ov)
        r = [dict(raw=o, follows=o.split("\n")[2:len(t[2])] == t[2][2:]) for o, t in zip(out, todo)]
        save(name, r, dict(n=len(r), follow=sum(v["follows"] for v in r) / len(r)))


def gate(path):
    """CPU gate: on saved completions, does the parser find the edge line and how many later lines get an anchor? (word-level pieces)"""
    import pandas as pd
    d = pd.read_csv(path)
    found = anchored = lines = 0
    for raw in d.raw.astype(str):
        t = Tracker()
        for piece in re.findall(r"\s|\w+|[^\w\s]", raw):
            t.push(piece)
        found += t.ready_at is not None
        if t.ready_at is not None:
            for s, e in [m.span() for m in re.finditer(r"[^\n]+", raw)]:
                if s > t.spans[t.ready_at][0] and not raw[s:e].startswith("Answer"):
                    lines += 1
                    anchored += any(t.anchor[i] is not None for i, (a, b) in enumerate(t.spans) if s <= a < e)
    print(f"{path}: n={len(d)} edge line found={found} ({found / len(d):.1%}); later non-answer lines with an anchor={anchored}/{lines}")


def first_wrong(raw, gold):
    """Kind of the first wrong line of a 'local' derivation: 'lookup' (neighbours misread), 'other', or None."""
    r = [x.strip() for x in raw.strip().split("\n") if x.strip()]
    for i, g in enumerate(gold.split("\n")[2:], 2):
        if i >= len(r):
            return "other"
        if r[i] == g:
            continue
        if g.startswith(("Parents", "Children", "Descendants")):
            return "lookup"
        nxt = lambda t: re.search(r" Next (.*?)\. Queue", t)
        a, b = nxt(r[i]), nxt(g)
        same_head = a and b and r[i][:a.start()] == g[:b.start()]           # node, direction and rule right, neighbour list wrong
        return "lookup" if same_head and a.group(1) != b.group(1) else "other"
    return None


def lookup_gate(path):
    """Run P4 only if enough of Round 110's first wrong lines are neighbour lookups. Edges are those the model wrote."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import pandas as pd
    from hgcd import localtrace as T
    from hgcd.pairs import get_e4a
    name = os.path.basename(path)
    pairs = get_e4a() if "e4a" in name else T.big_pairs(60, 9001)          # the set Round 110 used
    q = {x["id"] + k: x["prompt_" + k] for x in pairs for k in "ab"}
    d = pd.read_csv(path); c = {"lookup": 0, "other": 0, None: 0, "unreadable": 0}
    for key, raw in zip(d.key, d.raw.astype(str)):
        L = [x.strip() for x in raw.strip().split("\n") if x.strip()]
        s = T.spec_of(q[key])
        if len(L) < 3 or not EDGE_LINE.match(L[1]):
            c["unreadable"] += 1; continue
        W = [(m.group(1), m.group(3))[::1 if m.group(2) == "->" else -1] for m in PAIR.finditer(L[1])]
        c[first_wrong(raw, T.derive(dict(s, edges=W), "local")[0])] += 1
    wrong = c["lookup"] + c["other"]
    print(f"{path}: {c}; lookup share of wrong derivations = {c['lookup'] / max(wrong, 1):.1%}")


def anchor_gate_local(n=400):
    """CPU gate on gold 'local' derivations: line coverage, and whether head is the node being expanded or listed."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from hgcd import localtrace as T
    items = T.train_items(n, 100, True, "local")
    lines = anchored = 0; hit = {"search": [0, 0], "table": [0, 0]}
    for it in items:
        t = Tracker()
        for piece in re.findall(r"\s|\w+|->|<-|[^\w\s]", it["trace"] + "\n"):
            t.push(piece)
        text = t.text
        for m in list(re.finditer(r"[^\n]+", text))[2:]:
            idx = [i for i, (a, b) in enumerate(t.spans) if m.start() <= a < m.end()]
            lines += 1; anchored += any(t.anchor[i] for i in idx)
            sm = re.match(rf"({VAR}) (?:up|down):", m.group())
            if sm:                                                        # tokens after 'V up' on a search line
                for i in idx:
                    if t.spans[i][1] - m.start() > len(sm.group(1)):
                        hit["search"][1] += 1; hit["search"][0] += bool(t.anchor[i]) and t.anchor[i][0] == sm.group(1)
            if m.group().startswith(("Parents:", "Children:")):           # tokens at and after 'V:' inside each entry
                for e in re.finditer(rf"({VAR}):[^;]*", text[m.start():m.end()]):
                    for i in idx:
                        if m.start() + e.start() + len(e.group(1)) <= t.spans[i][0] < m.start() + e.end():
                            hit["table"][1] += 1; hit["table"][0] += bool(t.anchor[i]) and t.anchor[i][0] == e.group(1)
    print(f"gold local derivations: {len(items)}; later lines with an anchor {anchored}/{lines} ({anchored / lines:.1%}); "
          + "; ".join(f"head = expanded variable on {k} tokens {a}/{b} ({a / b:.1%})" for k, (a, b) in hit.items()))


# ---------------------------------------------------------------- selftest

PIECES = ["Let ", "V", "1", "2", "3", ",V", "->", "V1", "X", "Y", ",", "\n", ":", ": ", " ", "=", ";", ".", "-", ">", "<-", "a", "e", "t", "h", "b", "<p>"]


def encode(text, rng):
    """Random segmentation, so variables are split ('V','1') and merged (',V', 'V1') in different places."""
    out, i = [], 0
    while i < len(text):
        c = [k for k, p in enumerate(PIECES) if text.startswith(p, i)]
        assert c, repr(text[i:])
        k = rng.choice(c); out.append(k); i += len(PIECES[k])
    return out


def tiny(kind, impl, seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
    C, M = (Qwen3Config, Qwen3ForCausalLM) if kind == "qwen3" else (LlamaConfig, LlamaForCausalLM)
    torch.manual_seed(seed)
    cfg = C(vocab_size=len(PIECES), hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=512, attn_implementation=impl, pad_token_id=len(PIECES) - 1, eos_token_id=None, initializer_range=0.2)
    return M(cfg).eval()


def selftest():
    g = "l\ne\nParents: X: V1\nV1 up: free. Next V2 up. Queue: V2 up"
    assert first_wrong(g, g) is None and first_wrong(g.replace("Parents: X: V1", "Parents: X: V2"), g) == "lookup"
    assert first_wrong(g.replace("Next V2 up", "Next Y down"), g) == "lookup" and first_wrong(g.replace("free", "closed"), g) == "other"
    from transformers import DynamicCache
    from peft import LoraConfig, get_peft_model
    torch.set_num_threads(1); t0 = time.time()
    piece = lambda i: PIECES[i]
    rng = random.Random(1)
    A = "Let X=a; V1=b.\nX->Y,V1->X,V1->Y\nX<-V1->Y:\nV1: X,Y\nX: Y\n"
    Bt = "Let X=a; V1=t; V2=h.\nV1->X,V2->V1,V2->Y\nX<-V1<-V2->Y\nV2: V1\n"

    # 0. the annotation is causal: row i of a prefix equals row i of the whole text, for every prefix
    ids = encode(A, rng)
    full = Tracker()
    for i in ids:
        full.push(PIECES[i])
    rows = lambda t, i: [t.types(u) for u in t.anchor[i] or ()]
    for n in range(1, len(ids) + 1):
        t = Tracker()
        for i in ids[:n]:
            t.push(PIECES[i])
        assert rows(t, n - 1) == rows(full, n - 1) and t.anchor == full.anchor[:n]
    r = Tracker()
    for i in encode("Let X=a.\nV1<-X,V1->Y\nV1: X\n", random.Random(7)):
        r.push(PIECES[i])
    assert r.edges == [("X", "V1"), ("V1", "Y")]
    assert ("V1", "X") in full.anchor, "after 'V1: X,' the head stays V1 while the last mention is X"
    o = Tracker(override=[("V1", "X"), ("V1", "Y"), ("Y", "V1")])     # listed in another order than the text
    for i in ids:
        o.push(PIECES[i])
    assert o.edges == [("Y", "V1"), ("V1", "X"), ("V1", "Y")], "only the replaced edge's tokens change"
    assert full.edges == [("X", "Y"), ("V1", "X"), ("V1", "Y")] and any(full.anchor)
    ty = full.types("V1"); assert sorted(set(ty.values())) == [OUT, OTHER]
    print(f"[0] causal annotation: {len(ids)} prefixes agree with the full text")

    for kind in ("qwen3", "llama"):
        P = 5
        prompt = [PIECES.index("a")] * P
        x = torch.tensor([prompt + ids])
        nl = [i for i, p in enumerate(full.spans) if full.ready_at == i][0] + P        # position of the newline that closes the edge line
        m = tiny(kind, "sdpa")
        with torch.no_grad():
            base = m(x).logits
            eb = EdgeLineBias(m, piece).attach()
            eb.start(P); zero = m(x).logits
            assert torch.allclose(zero, base, atol=1e-5)
            eb.table.data = torch.randn_like(eb.table) * 2
            eb.start(P); on = m(x).logits
            assert torch.equal(on[:, :nl + 1], base[:, :nl + 1]) or torch.allclose(on[:, :nl + 1], base[:, :nl + 1], atol=1e-5)
            d_on = (on - base)[:, nl + 1:].abs().max().item(); assert d_on > 1e-2
            eb.detach_hooks(); assert torch.equal(m(x).logits, base); eb.attach()
            print(f"[{kind} 1] zero table = base (max diff {(zero - base).abs().max():.1e}); hooks removed = base bit for bit; rows up to the edge line unchanged; "
                  f"after it the bias moves logits by up to {d_on:.2f}")
            # 2. one edge of the bias graph changed, text untouched
            eb.start(P, overrides=[[("X", "Y"), ("V1", "X"), ("Y", "V1")]]); sw = m(x).logits
            assert torch.allclose(sw[:, :nl + 1], on[:, :nl + 1], atol=1e-5)
            d_sw = (sw - on)[:, nl + 1:].abs().max().item(); assert d_sw > 1e-3
            eb.start(P, cut_out={"X"}); cut = m(x).logits
            d_cut = (cut - on)[:, nl + 1:].abs().max().item(); assert d_cut > 1e-3
            print(f"[{kind} 2] one edge reversed in the bias only: logits move {d_sw:.2f} after the edge line, 0 before; cutting the arrows out of X in the bias: {d_cut:.2f}")
            # 3. no parsable edge line -> exactly the base model
            y = torch.tensor([prompt + encode("Let X=a.\nX-Y,V1-X\nV1: X\nX: Y\n", rng)])
            eb.start(P); got = m(y).logits
            eb.detach_hooks(); assert torch.equal(got, m(y).logits); eb.attach()
            print(f"[{kind} 3] unparsable edge line: bias off, output equals the base model bit for bit")
            # 4. eager = sdpa with a per-head bias, for every mode
            me = tiny(kind, "eager"); me.load_state_dict(m.state_dict())
            eb2 = EdgeLineBias(me, piece).attach(); eb2.table.data.copy_(eb.table.data)
            eb.detach_hooks()
            diffs, outs = [], {}
            for mode in MODES:
                eb.mode = eb2.mode = mode; eb.attach()
                eb.start(P); s = m(x).logits; eb2.start(P); e = me(x).logits
                assert torch.isfinite(s).all() and torch.allclose(s, e, atol=1e-4), mode
                diffs.append((s - e).abs().max().item()); outs[mode] = s; eb.detach_hooks()
            eb.mode = "bias"; eb.attach()
            for mode in MODES[1:]:
                assert (outs[mode] - outs["bias"]).abs().max() > 1e-3, mode
            print(f"[{kind} 4] sdpa = eager in modes {MODES} (max diff {max(diffs):.1e}); the control modes differ from 'bias'")

            # 5. KV cache: left-padded batch, two different edge lines ending at different places, token by token = one pass = each row alone
            seqs = [(prompt, encode(A, random.Random(2))), ([PIECES.index("t")] * 9, encode(Bt, random.Random(3)))]
            P2 = 9; T = min(len(s[1]) for s in seqs)
            pad = PIECES.index("<p>")
            xb = torch.tensor([[pad] * (P2 - len(p)) + p + c[:T] for p, c in seqs])
            am = torch.tensor([[0] * (P2 - len(p)) + [1] * (len(p) + T) for p, c in seqs])
            pos = (am.cumsum(1) - 1).clamp(min=0)
            eb.start(P2); one = m(xb, attention_mask=am, position_ids=pos, use_cache=False).logits
            ready = [r.ready_at for r in eb.rows]; assert None not in ready and ready[0] != ready[1]
            eb.start(P2); cache = DynamicCache(config=m.config); step = []
            cuts = [0, P2] + list(range(P2 + 1, P2 + T + 1))
            for s, e in zip(cuts[:-1], cuts[1:]):
                o = m(xb[:, s:e], attention_mask=am[:, :e], position_ids=pos[:, s:e], cache=cache, use_cache=True)
                step.append(o.logits)
            step = torch.cat(step, 1)
            real = am.bool()
            d_c = (step - one)[real].abs().max().item(); assert d_c < 1e-4, d_c
            eb.detach_hooks(); effect = (m(xb, attention_mask=am, position_ids=pos, use_cache=False).logits - one)[real].abs().max().item(); eb.attach()
            assert effect > 100 * d_c and effect > 1e-2
            # crop the cache back to the end of the edge lines and replay (the soft do() probe mid-generation)
            keep = P2 + max(ready) + 1; cache.crop(keep - cache.get_seq_length())
            rep = m(xb[:, keep:], attention_mask=am, position_ids=pos[:, keep:], cache=cache, use_cache=True).logits
            d_r = (rep - one[:, keep:]).abs().max().item(); assert d_r < 1e-4, d_r
            for b, (p, c) in enumerate(seqs):
                eb.start(len(p)); alone = m(torch.tensor([p + c[:T]])).logits
                assert torch.allclose(alone[0], one[b][real[b]], atol=1e-4)
            # greedy generate with the bias (the model writes freely; a forced beginning holds the edge line)
            beg = [(p, encode(t, random.Random(4))) for (p, _), t in zip(seqs, (A, Bt))]
            L = max(len(p) + len(c) for p, c in beg)
            g_in = torch.tensor([[pad] * (L - len(p) - len(c)) + p + c for p, c in beg])
            g_am = (g_in != pad).long()
            P3 = [L - len(c) for p, c in beg]                                    # one completion start per row
            eb.start(P3); gen = m.generate(g_in, attention_mask=g_am, max_new_tokens=12, do_sample=False, pad_token_id=pad)
            used = sum(r.ready_at is not None for r in eb.rows); assert used == 2
            g_pos = (torch.cat([g_am, torch.ones(2, 12, dtype=torch.long)], 1).cumsum(1) - 1).clamp(min=0)
            eb.start(P3); again = m(gen[:, :-1], attention_mask=torch.cat([g_am, torch.ones(2, 11, dtype=torch.long)], 1), position_ids=g_pos[:, :-1], use_cache=False).logits
            assert torch.equal(again[:, L - 1:].argmax(-1), gen[:, L:])
            print(f"[{kind} 5] KV cache, token by token vs one pass: max logit diff {d_c:.1e} (the bias itself moves this batch by {effect:.2f}); rows alone = rows in batch; crop+replay diff {d_r:.1e}; "
                  f"model.generate (12 new tokens x 2) equals the uncached argmax")

        # 6. gradients
        eb.detach_hooks()
        m = tiny(kind, "sdpa")
        for p in m.parameters():
            p.requires_grad_(False)
        pm = get_peft_model(m, LoraConfig(r=4, target_modules=["q_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
        eb = EdgeLineBias(pm, piece).attach()
        lab = x.clone(); lab[0, :P] = -100
        grads = []
        for ck in (False, True):
            if ck:
                pm.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); pm.enable_input_require_grads()
            pm.train(); pm.zero_grad(); eb.table.grad = None; eb.start(P)
            pm(input_ids=x, labels=lab, use_cache=False).loss.backward()
            grads.append(eb.table.grad.clone())
        assert torch.allclose(grads[0], grads[1], atol=1e-5) and all(grads[0][..., c].abs().sum() > 0 for c in range(3))
        lo = [p for n, p in pm.named_parameters() if "lora_B" in n]
        assert lo and all(p.grad is not None and p.grad.abs().sum() > 0 for p in lo)
        assert all(p.grad is None for n, p in pm.named_parameters() if "lora_" not in n)
        eb.detach_hooks()
        print(f"[{kind} 6] gradient reaches the {eb.table.numel()} bias parameters (all three types) and LoRA, nothing frozen; same with gradient checkpointing")
    print(f"selftest passed in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--gate", nargs="+"); ap.add_argument("--model"); ap.add_argument("--outdir", default="out")
    ap.add_argument("--arm", choices=("lora",) + MODES, default="bias"); ap.add_argument("--fmt", choices=("line", "local"), default="local")
    ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--n_train", type=int, default=1600); ap.add_argument("--n_eval", type=int, default=150)
    ap.add_argument("--n_follow", type=int, default=150); ap.add_argument("--n_big", type=int, default=150); ap.add_argument("--n_cladder", type=int, default=165); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--lr_bias", type=float, default=0.03)
    ap.add_argument("--max_len", type=int, default=1400); ap.add_argument("--load", help="outdir of a trained run: skip training")
    ap.add_argument("--sets", default="e4a,big,cladder,follow,ablate")
    ap.add_argument("--lookup_gate", help="items_*.csv.gz of Round 110 (columns key, raw)"); ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.gate:
        for f in a.gate:
            gate(f)
        anchor_gate_local()
    elif a.lookup_gate:
        lookup_gate(a.lookup_gate)
    else:
        run(a)

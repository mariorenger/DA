"""P5: per-edge fast weights. The DAG the model writes becomes a low-rank ADDITIVE weight update of its own MLP blocks.

For layer l, x = input of model.layers[l].mlp, h_i = mean of x over the tokens "V_i = name" of the Let line:

  dW_l(G) = g_l * U_c [ sum_{(i->j) in G} v(h_j) k(h_i)^T ] Q  +  g_l * U_p [ sum_{(i->j) in G} v(h_i) k(h_j)^T ] Q
  mlp_l(x) <- mlp_l(x) + dW_l(G) x          only at positions from the end of the edge line on

k, v are unit-normalised. No reachability, no paths, no ancestor sets are computed in code: only the raw edge list.

  python proposals5/p5_dag_to_weights.py --selftest                       CPU, random tiny Qwen3 and Llama
  python proposals5/p5_dag_to_weights.py --toy [--toy_sparse 30]           CPU, compositionality experiment on unseen graphs
  python proposals5/p5_dag_to_weights.py --model Qwen/Qwen3-8B --load_in_4bit --arm edge --blind 0.5 --outdir out   (GPU; NOT run yet)
"""
from __future__ import annotations

import argparse, itertools, json, math, os, random, re, sys, time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARMS = ("edge", "child", "parent", "shuffled", "global", "none")


# ---------------------------------------------------------------- module

class EdgeFastWeights(nn.Module):
    def __init__(self, hidden: int, layers: Sequence[int], rank: int = 256, arm: str = "edge", max_vars: int = 12, n_basis: int = 8):
        super().__init__()
        assert arm in ARMS
        self.layers, self.arm, self.max_vars = list(layers), arm, max_vars
        self.blocks = nn.ModuleList()
        for _ in self.layers:
            b = nn.ModuleDict()
            if arm == "global":      # ablation: one code per DAG mixes n_basis LoRAs (not additive in edges, needs a slot order)
                b["code"] = nn.Sequential(nn.Linear(max_vars * max_vars, 64), nn.Tanh(), nn.Linear(64, n_basis))
                b["A"] = nn.Linear(hidden, n_basis * (rank // n_basis or 1), bias=False)
                b["B"] = nn.Linear(n_basis * (rank // n_basis or 1), hidden, bias=False)
                nn.init.zeros_(b["B"].weight)
            else:
                for n in ("Q", "K", "V"):
                    b[n] = nn.Linear(hidden, rank, bias=False)
                for n in ("Uc", "Up"):
                    b[n] = nn.Linear(rank, hidden, bias=False)
                    nn.init.zeros_(b[n].weight)      # exact identity with the base model at step 0
                b["gain"] = nn.ParameterDict({"g": nn.Parameter(torch.tensor(1.0))})
            self.blocks.append(b)
        self.ctx: Optional[dict] = None
        self.enabled = True
        self._hooks: list = []

    # -- context: the graph of each sample in the batch, in positions of the (padded) batch
    def set_graph(self, edges: List[List[Tuple[int, int]]], spans: List[List[Tuple[int, int]]], start: List[int], do: Optional[List[Sequence[int]]] = None, seed: int = 0):
        """edges[b]: (src, dst) variable indices. spans[b][i]: token span [s, e) of variable i. start[b]: first position that gets dW.
        do[b]: variables intervened on; every edge INTO them is dropped."""
        E = [list(e) for e in edges]
        if do is not None:
            E = [[(i, j) for i, j in e if j not in set(d)] for e, d in zip(E, do)]
        if self.arm == "shuffled":      # same number of edges, endpoints drawn at random: placebo
            rng = random.Random(seed)
            E = [rng.sample([(i, j) for i in range(len(s)) for j in range(len(s)) if i != j], len(e)) for e, s in zip(E, spans)]
        self.ctx = dict(edges=E, spans=spans, start=start)
        self.state = [dict(off=0, h=None, n=None) for _ in self.layers]

    def clear(self):
        self.ctx = None

    def _tensors(self, device):
        E = self.ctx["edges"]; B = len(E); M = max(1, max(len(e) for e in E))
        src = torch.zeros(B, M, dtype=torch.long); dst = src.clone(); mask = torch.zeros(B, M)
        for b, es in enumerate(E):
            for m, (i, j) in enumerate(es):
                src[b, m], dst[b, m], mask[b, m] = i, j, 1.0
        return src.to(device), dst.to(device), mask.to(device)

    def _delta(self, li: int, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape; st = self.state[li]; blk = self.blocks[li]; off = st["off"]; st["off"] = off + T
        assert B == len(self.ctx["edges"]), "batch size differs from set_graph (beam search / num_return_sequences not supported)"
        pos = torch.arange(off, off + T, device=x.device)
        active = (pos[None, :] >= torch.tensor(self.ctx["start"], device=x.device)[:, None]).to(x.dtype)      # B,T
        if self.arm == "global":
            A = torch.zeros(B, self.max_vars, self.max_vars, device=x.device)
            for b, es in enumerate(self.ctx["edges"]):
                for i, j in es:
                    A[b, i, j] = 1.0
            c = blk["code"](A.flatten(1)); K = c.shape[1]                                   # B,K
            z = blk["A"](x).view(B, T, K, -1) * c[:, None, :, None]
            return blk["B"](z.flatten(2)) * active[..., None]
        nv = max(len(s) for s in self.ctx["spans"])
        W = torch.zeros(B, nv, T, device=x.device, dtype=x.dtype)
        for b, sp in enumerate(self.ctx["spans"]):
            for i, (s, e) in enumerate(sp):
                W[b, i] = ((pos >= s) & (pos < e)).to(x.dtype)
        if W.any():      # accumulate the variable states; they may arrive in several chunks
            h = torch.bmm(W, x); n = W.sum(-1)
            st["h"] = h if st["h"] is None else st["h"] + h
            st["n"] = n if st["n"] is None else st["n"] + n
        if st["h"] is None or not active.any():
            return x.new_zeros(x.shape)
        H = st["h"] / st["n"].clamp(min=1.0)[..., None]                                     # B,nv,d
        src, dst, mask = self._tensors(x.device)
        gather = lambda idx: torch.gather(H, 1, idx[..., None].expand(-1, -1, d))
        hs, hd = gather(src), gather(dst)                                                   # B,M,d
        unit = lambda t: F.normalize(t, dim=-1)
        q = blk["Q"](x)                                                                     # B,T,r
        out = 0
        if self.arm != "parent":     # query matches the parent's key, returns the child
            s = torch.bmm(q, unit(blk["K"](hs)).transpose(1, 2)) * mask[:, None, :]
            out = out + blk["Uc"](torch.bmm(s, unit(blk["V"](hd))))
        if self.arm != "child":      # query matches the child's key, returns the parent
            s = torch.bmm(q, unit(blk["K"](hd)).transpose(1, 2)) * mask[:, None, :]
            out = out + blk["Up"](torch.bmm(s, unit(blk["V"](hs))))
        return out * blk["gain"]["g"] * active[..., None]

    def delta_w(self, li: int, H: torch.Tensor, edges: Sequence[Tuple[int, int]]) -> torch.Tensor:
        """The materialised d x d weight of one layer for one graph (for tests and analysis only; arm 'edge')."""
        blk = self.blocks[li]; unit = lambda t: F.normalize(t, dim=-1); W = H.new_zeros(H.shape[1], H.shape[1])
        K, V = unit(blk["K"](H)), unit(blk["V"](H))
        for i, j in edges:
            W = W + blk["Uc"].weight @ torch.outer(V[j], K[i]) @ blk["Q"].weight + blk["Up"].weight @ torch.outer(V[i], K[j]) @ blk["Q"].weight
        return W * blk["gain"]["g"]

    # -- attach to a HuggingFace Qwen3 / Llama (also under a PEFT wrapper)
    def attach(self, model: nn.Module):
        dec = decoder_layers(model)
        self.detach()
        for li, l in enumerate(self.layers):
            def hook(mod, args, output, li=li):
                if self.ctx is None or not self.enabled or self.arm == "none":
                    return output
                x = args[0]
                if mod.training:      # training passes hold the whole sequence; gradient checkpointing runs the block twice, so keep no state
                    self.state[li] = dict(off=0, h=None, n=None)
                return output + self._delta(li, x.float()).to(output.dtype)
            self._hooks.append(dec[l].mlp.register_forward_hook(hook))
        p = next(model.parameters())
        self.to(p.device)
        return self

    def detach(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []


def decoder_layers(model):
    for name, m in model.named_modules():
        if name.endswith("layers") and isinstance(m, nn.ModuleList) and hasattr(m[0], "mlp"):
            return m
    raise ValueError("no decoder layers found")


def blind_mask(attn: torch.Tensor, blocked: List[List[Tuple[int, int]]], dtype=torch.float32) -> torch.Tensor:
    """4D additive causal mask. For every blocked span [lo, hi) of a sample, positions >= hi cannot attend to it: the story sentences that state the
    edges, the model's own edge line and the Parents/Children tables. The raw edge text is then hidden from later lines; later lines (Descendants,
    search) still carry state derived from the graph."""
    B, T = attn.shape
    ok = torch.ones(T, T, dtype=torch.bool).tril()[None].repeat(B, 1, 1) & attn[:, None, :].bool().cpu()
    for b, spans in enumerate(blocked):
        for lo, hi in spans:
            ok[b, hi:, lo:hi] = False
    ok |= torch.eye(T, dtype=torch.bool)[None]                          # padding rows stay finite
    m = torch.zeros(B, 1, T, T, dtype=dtype)
    return m.masked_fill(~ok[:, None], torch.finfo(dtype).min).to(attn.device)


# ---------------------------------------------------------------- text <-> graph (format of hgcd/localtrace.py)

def parse_header(text: str) -> Optional[dict]:
    """text starts with 'Let X = a; V1 = b; Y = c.\\nX->V1,V1->Y\\n'. Returns character spans and edges as variable indices, or None."""
    m = re.match(r"\s*(Let [^\n]*)\n([^\n]*)\n", text)
    if not m:
        return None
    base = m.start(1); names, spans = [], []
    for d in re.finditer(r"(\w+) = [^;\n]+?(?=;|\.$)", m.group(1)):
        names.append(d.group(1)); spans.append((base + d.start(), base + d.end()))
    idx = {v: i for i, v in enumerate(names)}
    pairs = re.findall(r"(\w+)\s*(?:->|→)\s*(\w+)", m.group(2))
    if not pairs or len(idx) != len(names) or any(a not in idx or b not in idx for a, b in pairs):
        return None
    return dict(names=names, spans=spans, edges=sorted({(idx[a], idx[b]) for a, b in pairs}), line2=(m.start(2), m.end(2)), end=m.end(2))


def encode(tok, prompt_text: str, completion: str) -> Optional[dict]:
    """Token ids of prompt + completion with the graph positions. tok must be a fast tokenizer (offset mapping)."""
    g = parse_header(completion)
    if g is None:
        return None
    full = prompt_text + completion; L = len(prompt_text)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    off = enc["offset_mapping"]

    def toks(a, b):      # token span covering characters [a, b)
        hit = [i for i, (s, e) in enumerate(off) if e > a and s < b]
        return (hit[0], hit[-1] + 1)
    spans = [toks(L + a, L + b) for a, b in g["spans"]]
    start = next((i for i, (s, e) in enumerate(off) if e > L + g["end"]), len(off))
    line2 = toks(L + g["line2"][0], L + g["line2"][1])
    a = prompt_text.find("relationships: "); b = prompt_text.find(" Method 1:")
    blocked = [line2] + ([toks(a + len("relationships: "), b)] if a >= 0 and b > a else [])
    # the trace restates the whole adjacency in its two table lines: hide them from later lines as well
    blocked += [toks(L + m.start(), L + m.end()) for m in re.finditer(r"(?m)^(?:Parents|Children):[^\n]*", completion)]
    n_prompt = next((i for i, (s, e) in enumerate(off) if e > L), len(off))
    return dict(ids=enc["input_ids"], n_prompt=n_prompt, spans=spans, edges=g["edges"], start=start, blocked=blocked, loss_from_blind=start)


def collate(rows: List[dict], pad_id: int, blind: List[bool], device) -> Tuple[dict, dict]:
    """Right padding for training. In a blinded sample the loss starts after the header (the header cannot be predicted without the story)."""
    T = max(len(r["ids"]) for r in rows); B = len(rows)
    ids = torch.full((B, T), pad_id); att = torch.zeros(B, T, dtype=torch.long); lab = torch.full((B, T), -100)
    for b, r in enumerate(rows):
        n = len(r["ids"]); ids[b, :n] = torch.tensor(r["ids"]); att[b, :n] = 1
        a = r["start"] + 1 if blind[b] else r["n_prompt"]
        lab[b, a:n] = ids[b, a:n]
    inp = dict(input_ids=ids.to(device), labels=lab.to(device), attention_mask=att.to(device))
    if any(blind):
        inp["attention_mask"] = blind_mask(inp["attention_mask"], [r["blocked"] if z else [] for r, z in zip(rows, blind)])
    graph = dict(edges=[r["edges"] for r in rows], spans=[r["spans"] for r in rows], start=[r["start"] for r in rows])
    return inp, graph


@torch.no_grad()
def generate_batch(model, fw: EdgeFastWeights, tok, prompts: List[str], max_new: int = 700, header_new: int = 320, edit=None) -> List[Tuple[str, bool]]:
    """Two phases: (1) the model writes the Let line and the edge line; (2) they are parsed into the weights and it continues. Returns (text, header read).
    edit(k, edges) -> edges changes the graph in the WEIGHTS only (conflict test: does the output follow the weights or the written edge line)."""
    dev = next(model.parameters()).device
    pad = tok.eos_token_id

    def run(seqs, n):      # greedy decoding with left padding; returns only the new ids
        T = max(len(q) for q in seqs)
        ids = torch.tensor([[pad] * (T - len(q)) + q for q in seqs], device=dev)
        att = torch.tensor([[0] * (T - len(q)) + [1] * len(q) for q in seqs], device=dev)
        return model.generate(ids, attention_mask=att, max_new_tokens=n, do_sample=False, pad_token_id=pad, use_cache=True)[:, T:].tolist()
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    fw.clear()
    rows = []
    for p, h in zip(prompts, run(ids, header_new)):
        lines = tok.decode(h, skip_special_tokens=True).split("\n")
        rows.append(encode(tok, p, "\n".join(lines[:2]) + "\n") if len(lines) > 2 else None)
    seqs = [r["ids"] if r else q for r, q in zip(rows, ids)]
    T = max(len(q) for q in seqs); shift = [T - len(q) for q in seqs]
    edges = [(edit(k, r["edges"]) if edit else r["edges"]) if r else [] for k, r in enumerate(rows)]      # unreadable header: no dW for that sample
    fw.set_graph(edges, [[(a + z, b + z) for a, b in r["spans"]] if r else [] for r, z in zip(rows, shift)], [r["start"] + z if r else 10 ** 9 for r, z in zip(rows, shift)])
    new = run(seqs, max_new)
    fw.clear()
    return [(tok.decode((r["ids"][r["n_prompt"]:] if r else []) + o, skip_special_tokens=True), r is not None) for r, o in zip(rows, new)]


@torch.no_grad()
def line_exact(model, fw: EdgeFastWeights, row: dict, chars: Tuple[int, int], offsets) -> bool:
    """Weights-only diagnostic (teacher forced): with the story and the edge line hidden from attention, is every token of the given character range right?"""
    ids = torch.tensor([row["ids"]], device=next(model.parameters()).device)
    at = [i for i, (s, e) in enumerate(offsets) if e > chars[0] and s < chars[1] and i > row["start"]]
    fw.set_graph([row["edges"]], [row["spans"]], [row["start"]])
    logits = model(ids, attention_mask=blind_mask(torch.ones_like(ids), [row["blocked"]], next(model.parameters()).dtype), use_cache=False).logits
    fw.clear()
    return bool((logits[0, [i - 1 for i in at]].argmax(-1) == ids[0, at]).all())


# ---------------------------------------------------------------- GPU entry point (not exercised by the self-test)

def main_train(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from hgcd import localtrace as LT
    torch.manual_seed(a.seed); os.makedirs(a.outdir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16) if a.load_in_4bit else None
    model = AutoModelForCausalLM.from_pretrained(a.model, device_map={"": 0} if torch.cuda.is_available() else None, quantization_config=q, dtype=torch.float16)
    if q is not None:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    n_l = model.config.num_hidden_layers
    layers = [int(v) for v in a.layers.split(",")] if a.layers else [round(n_l * f) for f in (0.5, 0.65, 0.8)]
    fw = EdgeFastWeights(model.config.hidden_size, layers, a.rank, a.arm).attach(model)

    def chat(p):
        kw = dict(tokenize=False, add_generation_prompt=True)
        if "qwen3" in a.model.lower():
            kw["enable_thinking"] = False
        from hgcd.cladder4 import ANS
        return tok.apply_chat_template([{"role": "user", "content": p + ANS}], **kw)
    rows = []
    for it in LT.train_items(a.n_train, 100, True, "local"):
        r = encode(tok, chat(it["prompt"]), it["trace"] + f"\nAnswer: {it['label']}" + tok.eos_token)
        if r and len(r["ids"]) <= a.max_len:
            rows.append(r)
    print("train rows", len(rows), flush=True)
    random.Random(a.seed).shuffle(rows)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([dict(params=params, lr=a.lr), dict(params=list(fw.parameters()), lr=a.lr_new)], weight_decay=0.01)
    rng = random.Random(a.seed); t0 = time.time(); model.train()
    for step, r in enumerate(rows):
        inp, graph = collate([r], pad, [rng.random() < a.blind], model.device)
        fw.set_graph(**graph)
        loss = model(**inp, use_cache=False).loss
        (loss / a.accum).backward()
        if (step + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params + list(fw.parameters()), 1.0); opt.step(); opt.zero_grad()
            if (step + 1) % (20 * a.accum) == 0:
                print(f"step {step + 1} loss {loss.item():.4f} gains {[round(float(b['gain']['g']), 3) for b in fw.blocks if 'gain' in b]}", flush=True)
        if time.time() - t0 > a.train_hours * 3600:
            break
    model.save_pretrained(f"{a.outdir}/adapter"); torch.save(fw.state_dict(), f"{a.outdir}/fastweights.pt")
    model.eval(); model.config.use_cache = True
    from hgcd.pairs import get_e4a, partner_of
    # weights-only diagnostic on questions not in training: the 'Parents:' and 'Children:' lines with the edge text hidden
    # floors for the diagnostic: the same lines with the module off, and with randomly drawn edges
    hit = {(v, key): [] for v in ("module", "off", "shuffled") for key in ("Parents:", "Children:")}
    rs = random.Random(1)
    for it in LT.train_items(a.diag_n, 777, False, "local"):
        text = chat(it["prompt"]); comp = it["trace"] + f"\nAnswer: {it['label']}"
        r = encode(tok, text, comp)
        off = tok(text + comp, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        nv = len(r["spans"])
        rnd = dict(r, edges=rs.sample([(i, j) for i in range(nv) for j in range(nv) if i != j], len(r["edges"])))
        for v, key in hit:
            i = (text + comp).index("\n" + key) + 1
            fw.enabled = v != "off"
            hit[v, key].append(line_exact(model, fw, rnd if v == "shuffled" else r, (i, (text + comp).index("\n", i)), off))
            fw.enabled = True
    diag = {f"{v} {k}": sum(x) / len(x) for (v, k), x in hit.items()}; print("weights-only line accuracy", diag, flush=True)
    json.dump(diag, open(f"{a.outdir}/weights_only.json", "w"))
    qs = [(x["id"] + k, x["prompt_" + k], x["label_" + k]) for x in get_e4a()[a.e4a_from:a.e4a_from + a.e4a_n] for k in "ab"]
    out = []; t0 = time.time()
    for i in range(0, len(qs), a.bs):
        part = qs[i:i + a.bs]
        for (key, p, gold), (raw, ok) in zip(part, generate_batch(model, fw, tok, [chat(q[1]) for q in part], max_new=a.max_new)):
            out.append(dict(id=key, gold=gold, header_ok=ok, n_vars=len(LT.spec_of(p)["names"]), raw=raw, error=LT.first_error(raw, p, "local")))
        json.dump(out, open(f"{a.outdir}/e4a.json", "w"))
        if time.time() - t0 > a.eval_hours * 3600:
            break


# ---------------------------------------------------------------- self-test

def _tiny(kind: str, max_pos: int = 256):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    kw = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
              max_position_embeddings=max_pos, attn_implementation="eager")
    if kind == "qwen3":
        m = Qwen3ForCausalLM(Qwen3Config(head_dim=16, **kw))
    else:
        m = LlamaForCausalLM(LlamaConfig(**kw))
    return m.eval()


class _CharTok:
    """One token per character, with offsets: enough to test the span bookkeeping."""
    def __call__(self, s, **kw):
        return dict(input_ids=[min(ord(c), 127) for c in s], offset_mapping=[(i, i + 1) for i in range(len(s))])


def selftest():
    t0 = time.time()
    # 1. header parsing on real derivations of hgcd/localtrace.py
    from hgcd import localtrace as LT, synth
    synth.COMPOUND = True
    rng = random.Random(3); n = 0
    while n < 60:
        it = synth.make_item(rng, "backadj", rng.randint(4, 6))
        if not it:
            continue
        s = LT.spec_of(it["prompt"]); tr, _ = LT.derive(s, "local")
        r = encode(_CharTok(), it["prompt"] + "\n", tr)
        names = [k for k, _ in s["names"]]
        assert {(names[i], names[j]) for i, j in r["edges"]} == set(s["edges"])
        full = it["prompt"] + "\n" + tr
        for i, (a, b) in enumerate(r["spans"]):
            assert full[a:b].startswith(names[i] + " = ")
        assert full[r["start"]] == "\n" and full[r["start"] - 1] != "\n" and len(r["blocked"]) == 4
        last = r, full
        n += 1
    print(f"[ok] header/span parsing on {n} derivations: edges equal the spec, spans start with 'V = ', dW starts after the edge line")

    r, full = last      # leak test on a real derivation: edit the text inside each hidden span, nothing after that span may change
    for kind in ("qwen3", "llama"):
        m = _tiny(kind, max_pos=4096)
        ids = torch.tensor([r["ids"]]); T = ids.shape[1]
        bm = blind_mask(torch.ones_like(ids), [r["blocked"]])
        with torch.no_grad():
            ref = m(ids, attention_mask=bm, use_cache=False).logits
            for lo, hi in r["blocked"]:
                ch = ids.clone(); ch[0, lo:hi] = (ch[0, lo:hi] + 7) % 128
                new = m(ch, attention_mask=bm, use_cache=False).logits
                assert hi == T or (new[0, hi:] - ref[0, hi:]).abs().max() < 1e-5
                assert (m(ch, use_cache=False).logits[0, hi:] - m(ids, use_cache=False).logits[0, hi:]).abs().max() > 1e-5
        print(f"[ok] {kind}: no leak on a real derivation: editing the story, edge line, Parents or Children changes nothing after that span under the blind mask")

    for kind in ("qwen3", "llama"):
        m = _tiny(kind)
        for p in m.parameters():
            p.requires_grad_(False)
        T, start = 40, 20
        ids = torch.randint(0, 128, (2, T), generator=torch.Generator().manual_seed(1))
        spans = [[(2, 4), (5, 7), (8, 10), (11, 13)], [(3, 5), (6, 8), (9, 11)]]
        edges = [[(1, 0), (1, 3), (0, 3), (2, 0)], [(0, 1), (1, 2)]]
        base = m(ids).logits
        fw = EdgeFastWeights(64, [0, 1], rank=8).attach(m)
        fw.set_graph(edges, spans, [start, start])
        assert torch.equal(m(ids).logits, base)
        print(f"[ok] {kind}: zero-initialised module is bit-identical to the base model")
        torch.manual_seed(5)
        for b in fw.blocks:
            for u in ("Uc", "Up"):
                nn.init.normal_(b[u].weight, std=0.3)

        def run(e, sp=spans, x=ids, **kw):
            fw.set_graph(e, sp, [start, start], **kw)
            return m(x).logits
        out = run(edges)
        other = run([[(1, 0), (1, 3), (2, 0)], edges[1]])
        d = (out - other).abs().amax(-1)
        assert d[0, :start].max() == 0 and d[0, start:].max() > 1e-3 and d[1].max() < 1e-5
        print(f"[ok] {kind}: removing one edge changes logits only at positions >= {start} of that sample (max change {d[0].max():.3f}; other sample {d[1].max():.1e})")
        assert (out[:, start:] - run([e[::-1] for e in edges])[:, start:]).abs().max() < 1e-5
        perm = [2, 0, 3, 1]                                   # new slot p holds old variable perm[p]
        inv = {o: p for p, o in enumerate(perm)}
        pe = [[(inv[i], inv[j]) for i, j in edges[0]], edges[1]]
        ps = [[spans[0][o] for o in perm], spans[1]]
        assert (out - run(pe, ps)).abs().max() < 1e-4
        print(f"[ok] {kind}: invariant to edge order and to permuting variable slots together with A")
        assert (run(edges, do=[[3], []]) - run([[(1, 0), (2, 0)], edges[1]])).abs().max() < 1e-6
        print(f"[ok] {kind}: do(V) equals dropping every edge into V")

        # additivity of the materialised weight, and agreement with the hook
        H = torch.randn(4, 64)
        full = fw.delta_w(0, H, edges[0]); part = sum(fw.delta_w(0, H, [e]) for e in edges[0])
        assert (full - part).abs().max() < 1e-5
        cap = {}
        h1 = decoder_layers(m)[0].mlp.register_forward_pre_hook(lambda mod, a: cap.__setitem__("x", a[0]))
        run(edges); h1.remove()
        x = cap["x"][0]; H = torch.stack([x[s:e].mean(0) for s, e in spans[0]])
        fw.set_graph(edges, spans, [start, start])
        got = fw._delta(0, cap["x"])[0, start:]
        assert (got - x[start:] @ fw.delta_w(0, H, edges[0]).T).abs().max() < 1e-4
        ff = lambda es: fw.delta_w(0, H, es)
        second = ff([(1, 0), (1, 3)]) - ff([(1, 0)]) - ff([(1, 3)]) + ff([])
        print(f"[ok] {kind}: hook output = dW x with dW materialised; dW exactly additive in edges (2nd difference of dW {second.abs().max():.1e})")
        run_ = [run([es, edges[1]])[0, start:] for es in ([], [(1, 0)], [(1, 3)], [(1, 0), (1, 3)])]
        sd = (run_[3] - run_[1] - run_[2] + run_[0]).abs().max()
        assert sd > 1e-6
        print(f"[ok] {kind}: the LOGITS are not additive in edges (2nd difference {sd:.2e}): weight additivity does not give function additivity")

        # batch of different graphs equals one-by-one, with left padding
        pad = 3
        ids2 = ids.clone(); ids2[1] = torch.cat([torch.zeros(pad, dtype=torch.long), ids[1, :T - pad]])
        att = torch.ones(2, T, dtype=torch.long); att[1, :pad] = 0
        fw.set_graph(edges, [spans[0], [(s + pad, e + pad) for s, e in spans[1]]], [start, start + pad])
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        bat = m(ids2, attention_mask=att, position_ids=pos).logits
        fw.set_graph([edges[1]], [spans[1]], [start]); one = m(ids[1:, :T - pad]).logits
        fw.set_graph([edges[0]], [spans[0]], [start]); zero = m(ids[:1]).logits
        assert (bat[1, pad:] - one[0]).abs().max() < 1e-4 and (bat[0] - zero[0]).abs().max() < 1e-4
        print(f"[ok] {kind}: mixed-graph batch (with left padding) equals one-at-a-time runs")

        # KV-cache decoding equals the full forward, including spans split over chunks
        fw.set_graph(edges, spans, [start, start]); ref = m(ids).logits
        fw.set_graph(edges, spans, [start, start]); past = None; chunks = []
        for a, b in [(0, 6), (6, 25)] + [(i, i + 1) for i in range(25, T)]:
            o = m(ids[:, a:b], past_key_values=past, use_cache=True); past = o.past_key_values; chunks.append(o.logits)
        assert (torch.cat(chunks, 1) - ref).abs().max() < 1e-4
        fw.set_graph(edges, spans, [start, start])
        g1 = m.generate(ids[:, :24], attention_mask=torch.ones(2, 24, dtype=torch.long), max_new_tokens=8, do_sample=False, pad_token_id=0)
        fw.set_graph(edges, spans, [start, start]); full_logits = m(g1[:, :-1]).logits
        assert torch.equal(full_logits[:, 23:].argmax(-1), g1[:, 24:])
        print(f"[ok] {kind}: cached chunked forward and model.generate agree with the uncached forward")

        # blind mask: with the module off nothing after the blocked span depends on it
        att = torch.ones(2, T, dtype=torch.long); blocked = [[(14, 18)], [(14, 18)]]
        ch = ids.clone(); ch[:, 14:18] = (ch[:, 14:18] + 7) % 128
        fw.enabled = False
        bm = blind_mask(att, blocked)
        a_, b_ = m(ids, attention_mask=bm).logits, m(ch, attention_mask=bm).logits
        assert (a_[:, 18:] - b_[:, 18:]).abs().max() < 1e-5 and (a_[:, :18] - b_[:, :18]).abs().max() > 1e-3
        assert (m(ids).logits - m(ch).logits)[:, 18:].abs().max() > 1e-4
        fw.enabled = True
        fw.set_graph(edges, spans, [start, start]); c_ = m(ids, attention_mask=bm).logits
        fw.set_graph([edges[0][:1], edges[1][:1]], spans, [start, start]); e_ = m(ids, attention_mask=bm).logits
        assert (c_[:, start:] - e_[:, start:]).abs().max() > 1e-3
        print(f"[ok] {kind}: blind mask removes the edge text for later positions (logits unchanged when it is edited), while dW still carries the graph")

        # gradients: with zero-init U only U gets gradient at step 0; after one step every new parameter does; frozen ones never
        fw.detach(); fw = EdgeFastWeights(64, [0, 1], rank=8).attach(m)
        opt = torch.optim.SGD(fw.parameters(), lr=0.5); seen = []
        for _ in range(2):
            fw.set_graph(edges, spans, [start, start]); opt.zero_grad()
            F.cross_entropy(m(ids).logits[:, start:-1].reshape(-1, 128), ids[:, start + 1:].reshape(-1)).backward()
            seen.append(sorted({n.split(".")[2] for n, p in fw.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}))
            opt.step()
        assert set(seen[0]) == {"Uc", "Up"} and set(seen[1]) == {"Q", "K", "V", "Uc", "Up", "gain"}
        assert all(p.grad is None for p in m.parameters())
        print(f"[ok] {kind}: gradient at step 0 reaches {seen[0]}, at step 1 {seen[1]}; no gradient on frozen weights")
        fw.detach(); fw = EdgeFastWeights(64, [0, 1], rank=8).attach(m)
        torch.manual_seed(5)
        for b in fw.blocks:
            for u in ("Uc", "Up"):
                nn.init.normal_(b[u].weight, std=0.3)
        grads = []
        for ck in (False, True):
            m.train()
            if ck:
                m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.enable_input_require_grads()
            fw.zero_grad(); fw.set_graph(edges, spans, [start, start])
            F.cross_entropy(m(ids, use_cache=False).logits[:, start:-1].reshape(-1, 128), ids[:, start + 1:].reshape(-1)).backward()
            grads.append(torch.cat([p.grad.flatten() for p in fw.parameters()]))
        m.gradient_checkpointing_disable(); m.eval()
        assert (grads[0] - grads[1]).abs().max() < 1e-6 and grads[0].abs().sum() > 0
        print(f"[ok] {kind}: gradients are the same with and without gradient checkpointing")
        for arm in ("child", "parent", "shuffled", "global"):
            fw.detach(); fw = EdgeFastWeights(64, [0, 1], rank=8, arm=arm, max_vars=4).attach(m)
            fw.set_graph(edges, spans, [start, start]); assert torch.equal(m(ids).logits, base)
        print(f"[ok] {kind}: ablation arms child/parent/shuffled/global run and start at the base model")
        fw.detach(); fw = EdgeFastWeights(64, [0, 1], rank=8).attach(m)
        torch.manual_seed(5)
        for b in fw.blocks:
            for u in ("Uc", "Up"):
                nn.init.normal_(b[u].weight, std=0.3)
        head = "Let X = a; V1 = b; Y = c.\nX->V1,V1->Y\nrest"

        class Tok(_CharTok):          # phase 1 decodes to a fixed header; phase 2 decodes to the raw ids so outputs can be compared
            eos_token_id = 0

            def decode(self, ids, **kw):
                return head if len(ids) == 5 else " ".join(map(str, ids))
        ps = ["short q: ", "a noticeably longer question text: "]
        both = generate_batch(m, fw, Tok(), ps, max_new=7, header_new=5)
        solo = [generate_batch(m, fw, Tok(), [p], max_new=7, header_new=5)[0] for p in ps]
        swapped = generate_batch(m, fw, Tok(), ps, max_new=7, header_new=5, edit=lambda k, e: [(j, i) for i, j in e])
        assert both == solo and all(ok for _, ok in both) and both != swapped
        print(f"[ok] {kind}: batched two-phase decoding (left padding) equals single decoding; editing the graph in the weights alone changes the output")
        fw.detach()

        if kind == "llama":
            with torch.device("meta"):
                p = sum(x.numel() for x in EdgeFastWeights(4096, range(3), rank=256).parameters())
            print(f"[info] trainable parameters added for Qwen3-8B / Llama-3.1-8B (hidden 4096), 3 layers, rank 256: {p:,}")
    print(f"selftest passed in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------- toy: does per-edge additivity give compositionality on unseen graphs?

N = 7          # slots


def _rand_dag(rng, n):
    order = list(range(n)); rng.shuffle(order)
    while True:
        E = [(a, b) for x, a in enumerate(order) for b in order[x + 1:] if rng.random() < 0.45]
        if E:
            return tuple(sorted(E))


def _backdoor_open(E, n):
    """Label only (never given to a model): with X=0, Y=1, is there an open back-door path under the empty set, i.e. a common cause."""
    anc = lambda v, es: {a for a, b in es if b == v} | {c for a, b in es if b == v for c in anc(a, es)}
    cut = [(a, b) for a, b in E if a != 0]                     # ancestors of Y by paths that do not leave X
    ax = anc(0, E)
    return float(bool(ax & anc(1, cut)) or 1 in ax)


class _Toy(nn.Module):
    """One-layer (or K-layer) abstraction of the mechanism on node states; 'global' replaces the per-edge sum by a hypernetwork over vec(A)."""
    def __init__(self, arm, hops, d=32):
        super().__init__()
        self.arm, self.hops, self.d = arm, hops, d
        if arm == "global":
            self.hyper = nn.ModuleList(nn.Sequential(nn.Linear(N * N, 128), nn.ReLU(), nn.Linear(128, 2 * d * 8)) for _ in range(hops))
        else:
            self.Q = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(hops)); self.K = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(hops))
            self.Vc = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(hops)); self.Vp = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(hops))
        self.norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(hops))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, d)) for _ in range(hops))
        self.look = nn.Linear(d, d)
        self.thr = nn.Parameter(torch.zeros(1))      # threshold of the lookup read-out
        self.head = nn.Sequential(nn.Linear(3 * d, 64), nn.GELU(), nn.Linear(64, 1))

    def dW(self, l, H, A, s):
        if self.arm == "global":
            U, V = self.hyper[l](A.flatten(1)).view(len(A), 2, self.d, 8).unbind(1)
            return torch.bmm(torch.bmm(s, V), U.transpose(1, 2)) / 4
        q, k = self.Q[l](s), self.K[l](H)
        sc = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d)          # B,N,N : does state i match key j
        return torch.bmm(torch.bmm(sc, A), self.Vc[l](H)) + torch.bmm(torch.bmm(sc, A.transpose(1, 2)), self.Vp[l](H))

    def forward(self, H, A, task):
        s = H
        for l in range(self.hops):
            m = self.dW(l, H, A, s)
            if task == "children":
                return torch.bmm(self.look(m), H.transpose(1, 2)) / math.sqrt(self.d) + self.thr    # B,N,N logits: j is a child of i
            s = s + self.mlp[l](torch.cat([s, self.norm[l](m)], -1))
        x, y = s[:, 0], s[:, 1]
        return self.head(torch.cat([x, y, x * y], -1))[:, 0]


def capacity(trials=2000, seed=0):
    """No training: ideal maps (Q = K = V = identity), random unit keys. Fraction of graphs whose whole adjacency the linear lookup reads back exactly."""
    g = torch.Generator().manual_seed(seed); rng = random.Random(seed)
    print("task 0, capacity of the additive lookup by key rank r (no training)")
    for r in (32, 64, 128, 256):
        cells = []
        for n, m in ((5, 5), (7, 8), (10, 12)):
            K = F.normalize(torch.randn(trials, n, r, generator=g), dim=-1); A = torch.zeros(trials, n, n)
            for t in range(trials):
                for i, j in rng.sample([(a, b) for a in range(n) for b in range(a + 1, n)], m):
                    A[t, i, j] = 1
            S = K @ K.transpose(1, 2)
            cells.append(f"n={n},|E|={m}: {(((S @ A @ S) > 0.5) == (A > 0.5)).flatten(1).all(1).float().mean().item():.3f}")
        print(f"  r={r:4d}  " + "  ".join(cells), flush=True)


def toy(steps=600, bs=128, seed=0, n_graphs=3000, sparse=False):
    if not sparse:
        capacity()
    t0 = time.time(); torch.manual_seed(seed); d = 32
    fixed = F.normalize(torch.randn(N, d, generator=torch.Generator().manual_seed(7)), dim=-1) * math.sqrt(d)

    def pool(rng, n, k, forbid):
        out = set()
        while len(out) < k:
            g = _rand_dag(rng, n)
            if g not in forbid:
                out.add(g)
        return sorted(out)
    rng = random.Random(seed)
    train = pool(rng, 5, n_graphs, set()); test5 = pool(rng, 5, 1000, set(train)); test7 = pool(rng, 7, 1000, set())

    def make(graphs):
        A = torch.zeros(len(graphs), N, N)
        for b, g in enumerate(graphs):
            for i, j in g:
                A[b, i, j] = 1
        return A, torch.tensor([_backdoor_open(g, N) for g in graphs])
    data = dict(train=(make(train), 5), test5=(make(test5), 5), test7=(make(test7), 7))

    def keys(B, mode, g):
        if mode == "fixed":
            return fixed.expand(B, -1, -1)
        return F.normalize(torch.randn(B, N, d, generator=g), dim=-1) * math.sqrt(d)

    def run(task, arm, hops, keymode, shuffle=False):
        torch.manual_seed(seed + 1); g = torch.Generator().manual_seed(seed + 2)
        net = _Toy("global" if arm == "global" else "edge", hops, d)
        opt = torch.optim.Adam(net.parameters(), lr=4e-3)
        (A, y), _ = data["train"]
        for _ in range(steps):
            i = torch.randint(0, len(A), (bs,), generator=g)
            a = A[i][torch.randperm(bs, generator=g)] if shuffle else A[i]
            z = net(keys(bs, keymode, g), a, task)
            if task == "children":
                loss = F.binary_cross_entropy_with_logits(z[:, :5, :5], A[i][:, :5, :5])
            else:
                loss = F.binary_cross_entropy_with_logits(z, y[i])
            opt.zero_grad(); loss.backward(); opt.step()
        res = {}
        with torch.no_grad():
            for name in ("train", "test5", "test7"):
                (A, y), n = data[name]
                a = A[torch.randperm(len(A), generator=g)] if shuffle else A
                z = net(keys(len(A), keymode, g), a, task)
                if task == "children":                    # exact-graph accuracy: every entry of A recovered
                    res[name] = ((z[:, :n, :n] > 0) == (A[:, :n, :n] > 0)).flatten(1).all(1).float().mean().item()
                else:                                     # balanced accuracy
                    ok = ((z > 0) == (y > 0.5)).float()
                    res[name] = 0.5 * (ok[y > 0.5].mean() + ok[y < 0.5].mean()).item()
        return res

    if sparse:          # few training graphs: per-edge sum against one code per graph, both with fixed slot keys
        print(f"sparse training support: {len(train)} five-node graphs, fixed slot keys, {steps} steps (unseen5 = 1000 other graphs)")
        for task, hops in (("children", 1), ("backdoor", 4)):
            for arm in ("edge", "global"):
                r = run(task, arm, hops, "fixed")
                print(f"  {task:9s} {arm:7s} train {r['train']:.3f}  unseen5 {r['test5']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        return

    print(f"train: {len(train)} graphs on 5 nodes; test5: {len(test5)} unseen 5-node graphs; test7: {len(test7)} 7-node graphs; {steps} steps")
    print("task A, one-hop lookup, metric = fraction of graphs whose whole adjacency is read back exactly")
    for name, kw in (("per-edge, random keys", dict(arm="edge", hops=1, keymode="random")),
                     ("per-edge, fixed slot keys", dict(arm="edge", hops=1, keymode="fixed")),
                     ("global hypernet(A), fixed slot keys", dict(arm="global", hops=1, keymode="fixed")),
                     ("per-edge, shuffled A (placebo)", dict(arm="edge", hops=1, keymode="random", shuffle=True))):
        r = run("children", **kw)
        print(f"  {name:38s} train {r['train']:.3f}  unseen5 {r['test5']:.3f}  size7 {r['test7']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    print("task B, open back-door path (needs multi-hop + conjunction), balanced accuracy (0.5 = chance)")
    for name, kw in (("per-edge 1 layer", dict(arm="edge", hops=1, keymode="random")),
                     ("per-edge 4 layers, fixed slot keys", dict(arm="edge", hops=4, keymode="fixed")),
                     ("per-edge 4 layers", dict(arm="edge", hops=4, keymode="random")),
                     ("global hypernet(A) 1 layer, fixed", dict(arm="global", hops=1, keymode="fixed")),
                     ("global hypernet(A) 4 layers, fixed", dict(arm="global", hops=4, keymode="fixed")),
                     ("per-edge 4 layers, shuffled A", dict(arm="edge", hops=4, keymode="random", shuffle=True))):
        r = run("backdoor", **kw)
        print(f"  {name:38s} train {r['train']:.3f}  unseen5 {r['test5']:.3f}  size7 {r['test7']:.3f}  ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--toy", action="store_true"); ap.add_argument("--toy_steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--diag_n", type=int, default=200); ap.add_argument("--max_new", type=int, default=700)
    ap.add_argument("--toy_sparse", type=int, default=0, help="toy with only this many training graphs")
    ap.add_argument("--model"); ap.add_argument("--outdir", default="out_p5"); ap.add_argument("--arm", choices=ARMS, default="edge"); ap.add_argument("--blind", type=float, default=0.5)
    ap.add_argument("--rank", type=int, default=256); ap.add_argument("--layers", default=""); ap.add_argument("--lora_r", type=int, default=16); ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--n_train", type=int, default=2000); ap.add_argument("--max_len", type=int, default=1400); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--lr_new", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=8); ap.add_argument("--train_hours", type=float, default=1.3); ap.add_argument("--eval_hours", type=float, default=0.5)
    ap.add_argument("--e4a_from", type=int, default=0); ap.add_argument("--e4a_n", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        torch.set_num_threads(1); return selftest()
    if a.toy:
        torch.set_num_threads(1); return toy(a.toy_steps, n_graphs=a.toy_sparse or 3000, sparse=bool(a.toy_sparse))
    if a.model:
        return main_train(a)
    ap.print_help()


if __name__ == "__main__":
    main()

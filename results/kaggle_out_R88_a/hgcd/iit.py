"""Round 85, pilot B: interchange intervention training (IIT) of the back-door identification algorithm into an LLM that answers directly.
High-level causal model (given by the engine): two variables read from the question, V_set = "the method that adjusts for one variable is
valid" and V_gen = "the method that adjusts for nothing is valid"; answer = f(V_set, V_gen, order of the two methods).
Training pairs (base, source): for a variable v the hidden state of the base question at the last prompt token, projected on a learned
k-dimensional subspace of layer L, is replaced by the source's; the model must then answer f with v taken from the source (the other variable
and the order from the base). L = LM(answer of the base) + lambda * IIT(counterfactual answer). The subspace is a learned orthonormal basis (DAS).
Arms:  iit      the objective above
       sft      the same LoRA and data, language-model loss only, dup times as many items (compute control)
       iit_fake the counterfactual answers shuffled over pairs (placebo: the intervention carries no information)
Evaluation (forced choice yes/no at the answer position, no generation): E4a edge-swap pairs of CLADDER backadj questions (sealed, outside the 1100
items), the 165 backadj items of the 1100 set, IIA on synthetic validation pairs.
  smoke (CPU, random init): python -m hgcd.iit --tiny --arm iit --n_train 6 --max_steps 2 --accum 2 --n_pairs 4 --outdir /tmp/iit
"""
from __future__ import annotations

import argparse, gzip, json, math, os, random, time

import numpy as np
import pandas as pd
import torch

from .cladder import load
from .cladder4 import ANS

T0 = time.time()


def _log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def f_label(vset, vgen, set_first):
    if vset and vgen:
        return "no" if set_first else "yes"
    return "yes" if (vset and set_first) or (vgen and not set_first) else "no"


class Interv:
    """Forward hook on decoder layer L: replaces the subspace component of the hidden state at one position by the source's."""
    def __init__(self):
        self.on, self.src, self.p, self.U = False, None, 0, None

    def __call__(self, mod, inp, out):
        if not self.on:
            return out
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] <= self.p:
            return out
        hb = h[0, self.p].float()
        new = hb + self.U @ (self.U.T @ (self.src - hb))
        h2 = h.clone()
        h2[0, self.p] = new.to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


def build_items(n, seed, types=("backadj",)):
    from . import synth
    synth.COMPOUND = True
    return synth.generate(n, seed, types=list(types))


def run(a):
    from peft import LoraConfig, get_peft_model
    from .lm import LM
    from .selftrain import LORA_TARGETS, _pad, _tok
    if a.tiny:
        from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
        lm = LM.__new__(LM); lm.tok = tok; lm.model = Qwen2ForCausalLM(cfg); lm.device = torch.device("cpu")
        lm.prompt = lambda m, assistant_prefix="", thinking=False: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) + assistant_prefix
    else:
        lm = LM(a.model, device_map=a.device_map, load_in_4bit=a.load_in_4bit)
    tok, model, dev = lm.tok, lm.model, lm.device
    cuda = torch.cuda.is_available() and not a.tiny
    rng = random.Random(a.seed); torch.manual_seed(a.seed)
    items = build_items(a.n_train * (a.dup if a.arm == "sft" else 1) + 400, 300 + a.data_seed)
    val = items[-400:]; items = items[:-400]
    if a.arm == "sft_pairs":      # every question followed by its edge-swap partner (same compute as 2 * n_train independent questions)
        from .pairs import partner_of
        prng = random.Random(1000 + a.seed); mixed = []
        for it in items:
            mixed.append(it); seen_p = {it["prompt"]}
            for _ in range(3 * a.partners):
                if len(seen_p) > a.partners:
                    break
                q = partner_of(it["prompt"], prng)
                if q is not None and q[0] not in seen_p:
                    seen_p.add(q[0]); mixed.append(dict(it, prompt=q[0], label=q[1], vset=None, vgen=None))
        _log(f"sft_pairs: {len(items)} questions and {len(mixed) - len(items)} partners")
        items = mixed
    _log(f"{a.arm}: {len(items)} training items, {len(val)} validation items")

    def enc_item(it, label):
        pt = lm.prompt([{"role": "user", "content": it["prompt"] + ANS}])
        ids, lab = _tok(tok, pt, f"Answer: {label}", a.max_len)
        return ids, lab, len(tok(pt, add_special_tokens=False).input_ids)
    E = [(enc_item(it, "yes"), enc_item(it, "no")) for it in items]
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    pm = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    inner = pm.get_base_model()
    nl = inner.config.num_hidden_layers; hid = inner.config.hidden_size; L = a.layer if a.layer >= 0 else nl // 2
    params = [p for p in pm.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    W = torch.nn.Parameter(torch.randn(hid, 2 * a.rank, device=dev) / math.sqrt(hid))
    S = Interv(); hook = inner.model.layers[L].register_forward_hook(S)
    groups = [dict(params=params, lr=a.lr)] + ([dict(params=[W], lr=a.rot_lr)] if a.arm.startswith("iit") else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    n_items = len(items)
    n_steps = math.ceil(n_items / a.accum)
    if a.max_steps:
        n_steps = min(n_steps, a.max_steps); n_items = n_steps * a.accum
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    def basis():
        Q, _ = torch.linalg.qr(W.float())
        return Q[:, :a.rank], Q[:, a.rank:]

    def lm_loss(ids, lab, use_hook=False):
        ids_t, lab_t, att = _pad([(ids, lab)], tok.pad_token_id, dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            h = inner.model(input_ids=ids_t, attention_mask=att).last_hidden_state
            tgt = lab_t[:, 1:]; sel = tgt[0] != -100
            logits = inner.lm_head(h[0, :-1][sel])
        return torch.nn.functional.cross_entropy(logits.float(), tgt[0][sel])

    def src_state(ids, n_prompt):
        ids_t = torch.tensor([ids[:n_prompt]], device=dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            hs = inner.model(input_ids=ids_t, output_hidden_states=True).hidden_states[L + 1][0, n_prompt - 1]
        return hs.float()

    pm.train()
    order = list(range(len(items))); rng.shuffle(order); order = order[:n_items] if a.arm != "base" else []
    pair_src, cf_for = [], []
    for i in order:                      # informative pairs: the counterfactual answer differs from the base answer and from the source answer
        b = items[i]
        for _ in range(300):
            j = rng.randrange(len(items)); var = rng.choice(["set", "gen"]); s = items[j]
            vs, vg = (s["vset"], b["vgen"]) if var == "set" else (b["vset"], s["vgen"])
            cf = f_label(vs, vg, b["order"])
            if cf != b["label"] and cf != s["label"]:
                break
        pair_src.append(j); cf_for.append((var, cf))
    if a.arm == "iit_fake":
        lab = [c[1] for c in cf_for]; rng.shuffle(lab); cf_for = [(c[0], l) for c, l in zip(cf_for, lab)]
    inform = 0.0 if not order else np.mean([cf_for[k][1] != items[i]["label"] and cf_for[k][1] != items[pair_src[k]]["label"] for k, i in enumerate(order)])
    _log(f"counterfactual label differs from both the base and the source label in {inform:.2f} of the pairs")
    log, ilog, step, t0 = [], [], 0, time.time()
    for k, i in enumerate(order):
        it = items[i]; yes, no = E[i]; ids, lab_, npr = yes if it["label"] == "yes" else no
        loss = lm_loss(ids, lab_)
        log.append(float(loss.item())); scaler.scale(loss / a.accum).backward()
        if a.arm.startswith("iit") and step >= a.warm_steps:
            j = pair_src[k]; var, cfl = cf_for[k]
            sids, _, snp = (E[j][0] if items[j]["label"] == "yes" else E[j][1])
            Us, Ug = basis(); S.U = Us if var == "set" else Ug
            S.src = src_state(sids, snp); S.p = npr - 1; S.on = True
            cids, clab, _ = (yes if cfl == "yes" else no)
            closs = lm_loss(cids, clab); S.on = False
            ilog.append(float(closs.item())); scaler.scale(a.lam * closs / a.accum).backward()
        if (k + 1) % a.accum == 0 or k + 1 == len(order):
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params + ([W] if a.arm.startswith("iit") else []), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            if step % 10 == 0 or step == n_steps:
                _log(f"  step {step}/{n_steps} lm {np.mean(log[-10 * a.accum:]):.4f}" + (f" iit {np.mean(ilog[-10 * a.accum:]):.4f}" if ilog else "") + f" ({(time.time() - t0) / 60:.1f} min)")
            if (time.time() - T0) / 3600 > a.train_hours:
                _log(f"STOP at train_hours after {step} of {n_steps} steps"); break
    pm.eval(); S.on = False
    info = dict(steps=step, planned=n_steps, minutes=(time.time() - t0) / 60, lm_loss=float(np.mean(log[-20:])) if log else None, iit_loss=float(np.mean(ilog[-20:])) if ilog else None, informative_pairs=float(inform))
    if a.arm.startswith("iit") and a.save_adapter:
        pm.save_pretrained(f"{a.outdir}/adapter"); torch.save(W.detach().cpu(), f"{a.outdir}/rotation.pt")

    # ---- evaluation: forced choice between the two answer words at the first position where the two targets differ
    ty = tok("Answer: yes" + tok.eos_token, add_special_tokens=False).input_ids; tn = tok("Answer: no" + tok.eos_token, add_special_tokens=False).input_ids
    c = next(q for q in range(min(len(ty), len(tn))) if ty[q] != tn[q]); common, iy, ino = ty[:c], ty[c], tn[c]

    @torch.no_grad()
    def margin(text, interv=None):
        pt = lm.prompt([{"role": "user", "content": text + ANS}]); ids = tok(pt, add_special_tokens=False).input_ids; n_p = len(ids)
        if interv is not None:
            S.U, S.src, S.p, S.on = interv[0], interv[1], n_p - 1, True
        x = torch.tensor([ids + common], device=dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            h = inner.model(input_ids=x).last_hidden_state[0, -1]; lg = inner.lm_head(h).float()
        S.on = False
        return float(lg[iy] - lg[ino])

    def rep(text):
        pt = lm.prompt([{"role": "user", "content": text + ANS}]); ids = tok(pt, add_special_tokens=False).input_ids
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            return inner.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True).hidden_states[L + 1][0, -1].float()
    res = dict(arm=a.arm, train=info)
    full = load("full_v1.5_default.csv"); full["id"] = full["id"].astype(str)
    if not a.tiny:
        from .reader import inputs
        rec = inputs()["llama"]; ids1100 = set(rec)
        from .pairs import get_e4a; pairs = get_e4a(a.e4a)
    else:
        pairs = [dict(prompt_a=it["prompt"], prompt_b=it["prompt"], label_a=it["label"], label_b="no" if it["label"] == "yes" else "yes", id=str(q), graph_id="x", story_id=0, kind="tiny") for q, it in enumerate(val[:a.n_pairs])]
        ids1100 = set()
    pairs = pairs[a.pair_offset:]
    pairs = pairs[:a.n_pairs] if a.n_pairs else pairs
    rows = []
    for pr in pairs:
        ma, mb = margin(pr["prompt_a"]), margin(pr["prompt_b"])
        rows.append(dict(id=pr["id"], graph_id=pr["graph_id"], story_id=pr["story_id"], kind=pr["kind"], ok_a=(ma > 0) == (pr["label_a"] == "yes"), ok_b=(mb > 0) == (pr["label_b"] == "yes")))
    d = pd.DataFrame(rows); d["pair_ok"] = d.ok_a & d.ok_b; d.to_csv(f"{a.outdir}/items_e4a.csv", index=False)
    res.update(e4a_n=len(d), e4a_pair_acc=float(d.pair_ok.mean()), e4a_item_acc=float(np.r_[d.ok_a, d.ok_b].mean()), e4a_by_graph=d.groupby("graph_id").pair_ok.mean().round(3).to_dict(),
               e4a_by_kind=d.groupby("kind").pair_ok.mean().round(3).to_dict(), e4a_orig_acc=float(d.ok_a.mean()), e4a_pert_acc=float(d.ok_b.mean()))
    if not a.tiny:
        b = full[(full.query_type == "backadj") & full.id.isin(ids1100)]
        c1 = [(margin(r.prompt) > 0) == (r.label == "yes") for r in b.itertuples()]
        res.update(cladder_backadj_n=len(c1), cladder_backadj_acc=float(np.mean(c1)))
    # IIA on synthetic validation pairs (interchange on the learned subspace; for sft the subspace is random, a chance reference)
    Us, Ug = basis() if a.arm.startswith("iit") else (lambda Q: (Q[:, :a.rank], Q[:, a.rank:]))(torch.linalg.qr(torch.randn(hid, 2 * a.rank, device=dev))[0])
    iia = {}
    for var, U in (("set", Us), ("gen", Ug)):
        ok, okd = [], []
        for q in range(min(a.n_pairs or 300, 300)):
            b, s = val[q], val[(q * 7 + 3) % len(val)]
            vs, vg = (s["vset"], b["vgen"]) if var == "set" else (b["vset"], s["vgen"]); cfl = f_label(vs, vg, b["order"])
            m_ = margin(b["prompt"], (U, rep(s["prompt"]))); g = (m_ > 0) == (cfl == "yes"); ok.append(g)
            if cfl != b["label"]:
                okd.append(g)
        iia[var] = dict(iia=float(np.mean(ok)), iia_informative=float(np.mean(okd)) if okd else None, n_informative=len(okd))
    res["iia"] = iia
    sv = [(margin(v["prompt"]) > 0) == (v["label"] == "yes") for v in val[:a.n_pairs or 400]]
    res["synth_val_acc"] = float(np.mean(sv))
    json.dump(res, open(f"{a.outdir}/summary.json", "w"), indent=1, default=str); _log(json.dumps(res, default=str)[:2500])
    hook.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B"); ap.add_argument("--outdir", required=True)
    ap.add_argument("--arm", choices=["iit", "sft", "sft_pairs", "iit_fake", "base"], required=True)
    ap.add_argument("--n_train", type=int, default=2000); ap.add_argument("--dup", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rot_lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=8); ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--layer", type=int, default=-1); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--max_len", type=int, default=1024); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--train_hours", type=float, default=2.0); ap.add_argument("--n_pairs", type=int, default=0)
    ap.add_argument("--e4a", default="results/synth/e4a_pairs.jsonl.gz")
    ap.add_argument("--device_map", default="auto"); ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--partners", type=int, default=1); ap.add_argument("--warm_steps", type=int, default=0); ap.add_argument("--pair_offset", type=int, default=0)
    ap.add_argument("--save_adapter", action="store_true"); ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    run(a)


if __name__ == "__main__":
    main()

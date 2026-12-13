"""Round 71 (registered in REVIEW.md): one forward pass of Qwen3-8B over the half-A items (probe training) and the dev items (probe evaluation).
Stores the hidden state of the last prompt token at layers 12, 16, 20, 24, 28, 32 and 36 (float16) and the logits of yes and no for a direct-answer prompt
(the prompt ends at the assistant header, thinking off). The labels are never given to the model. Outputs: hidden.npy (N, 7, d), meta.csv, logits.csv.
usage: python -m hgcd.probe_extract --model Qwen/Qwen3-8B --outdir out"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from . import cladder4 as c4
from .cladder import load

LAYERS = [12, 16, 20, 24, 28, 32, 36]
ASK = "\nAnswer with yes or no only."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--n", type=int, default=None, help="smoke: first n items only")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    full = load("full_v1.5_default.csv")
    ev, pool = c4.make_sets(full, "dev", None)                 # dev items and the half-A store (all labelled items of half A)
    items = pd.concat([pool.assign(split="train"), ev.assign(split="dev")], ignore_index=True)
    if a.n:
        items = items.sample(n=a.n, random_state=0).reset_index(drop=True)
    meta = items[["id", "story_id", "graph_id", "query_type", "rung", "question_property", "label", "split"]]
    meta.to_csv(f"{a.outdir}/meta.csv", index=False)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=(torch.float16 if torch.cuda.is_available() else torch.float32), device_map="auto")
    model.eval()
    texts = [tok.apply_chat_template([{"role": "user", "content": q + ASK}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for q in items.prompt]
    yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes", " yes", " Yes")]
    no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No", " no", " No")]
    order = np.argsort([len(t) for t in texts])               # similar lengths together (less padding)
    layers = [l for l in LAYERS if l <= model.config.num_hidden_layers]
    H = np.zeros((len(texts), len(layers), model.config.hidden_size), np.float16)
    L = np.zeros((len(texts), 2), np.float32)
    t0 = time.time()
    guard_yes, guard_lab = [], []
    with torch.no_grad():
        for st in range(0, len(texts), a.bs):
            idx = order[st:st + a.bs]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            out = model(**enc, output_hidden_states=True, logits_to_keep=1)
            for k, l in enumerate(layers):
                H[idx, k] = out.hidden_states[l][:, -1, :].float().cpu().numpy().astype(np.float16)
            lg = out.logits[:, -1, :].float()
            if st < 5 * a.bs:                                    # guard: fp16 overflow or a broken prompt must kill the run in minutes, not after an hour
                hs = np.stack([out.hidden_states[l][:, -1, :].float().cpu().numpy() for l in layers], 1)
                assert np.isfinite(hs).all() and np.isfinite(lg.cpu().numpy()).all(), "non-finite hidden state or logit (fp16 overflow)"
                guard_yes.extend(((torch.logsumexp(lg[:, yes_ids], 1) - torch.logsumexp(lg[:, no_ids], 1)) > 0).cpu().numpy().tolist())
                guard_lab.extend((items.label.values[idx] == "yes").tolist())
                if st == 4 * a.bs:
                    g_acc = float(np.mean(np.array(guard_yes) == np.array(guard_lab)))
                    print(f"guard: finite states; spoken yes/no on the first {len(guard_yes)} items: {g_acc:.2f}", flush=True)
                    assert len(set(guard_yes)) > 1 or g_acc > 0.3, "spoken yes/no is constant: the prompt or the dtype is broken"
            L[idx, 0] = torch.logsumexp(lg[:, yes_ids], 1).cpu().numpy()
            L[idx, 1] = torch.logsumexp(lg[:, no_ids], 1).cpu().numpy()
            if (st // a.bs) % 50 == 0:
                print(f"[{(time.time() - t0) / 60:6.1f} min] {st + len(idx)} of {len(texts)}", flush=True)
    np.save(f"{a.outdir}/hidden.npy", H)
    pd.DataFrame(dict(id=items.id, logit_yes=L[:, 0], logit_no=L[:, 1])).to_csv(f"{a.outdir}/logits.csv", index=False)
    rng = np.random.default_rng(0)                              # data-independent Gaussian projection to 256 dimensions, small enough to commit
    R = rng.normal(size=(H.shape[2], 256)).astype(np.float32) / 16.0
    np.save(f"{a.outdir}/proj256.npy", (H.astype(np.float32) @ R).astype(np.float16))
    print("done", H.shape, flush=True)


if __name__ == "__main__":
    main()

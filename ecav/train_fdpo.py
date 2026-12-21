"""Label-Free Falsification-DPO (F-DPO) Trainer with Noise-Robust rDPO Objective.

Implements Proposition 3 of `docs/research_v2/01_academic_survey_and_method_theory.md`
using the unbiased noise-robust DPO loss of Chowdhury et al. (ICML 2024, arXiv:2403.00409):

    L_rDPO(theta; x, y+, y-) = [(1 - eps) * L_DPO(theta; x, y+, y-) - eps * L_DPO(theta; x, y-, y+)] / (1 - 2 * eps)

where `(y+, y-)` preference pairs are extracted purely from the zero-gold statistical
falsification log-likelihood `L_falsify(D | h)` via `ecav/fdpo_pairs.py`, and `eps` is the
theoretical/empirical verifier flip rate (e.g., eps = 0.05; guaranteed < 0.5 whenever
verifier Youden index J = TPR - FPR > 0).

Supports QLoRA (4-bit NF4, fp16 compute for Kaggle T4) and `--tiny` CPU smoke testing.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def rdpo_loss(
    pi_logp_w: torch.Tensor,
    pi_logp_l: torch.Tensor,
    ref_logp_w: torch.Tensor,
    ref_logp_l: torch.Tensor,
    beta: float = 0.1,
    eps: float = 0.05,
) -> Tuple[torch.Tensor, float]:
    """Noise-robust rDPO loss (Chowdhury et al., ICML 2024) for a single (chosen, rejected) pair."""
    if not (0.0 <= eps < 0.5):
        raise ValueError(f"rDPO requires 0 <= eps < 0.5, got {eps}")
    margin = beta * ((pi_logp_w - ref_logp_w) - (pi_logp_l - ref_logp_l))
    l_pos = -F.logsigmoid(margin)
    l_neg = -F.logsigmoid(-margin)
    loss = ((1.0 - eps) * l_pos - eps * l_neg) / (1.0 - 2.0 * eps)
    return loss, float(margin.detach().item())


def _seq_logprob(model, input_ids: torch.Tensor, prompt_len: int, cuda: bool) -> torch.Tensor:
    """Average per-token log-probability over completion tokens (length-normalized for stability)."""
    with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
        out = model(input_ids=input_ids)
        logits = out.logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    logp = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    comp_start = max(0, prompt_len - 1)
    comp_logp = logp[:, comp_start:]
    return comp_logp.mean()


def load_fdpo_pairs(pairs_gz: Path) -> List[Dict[str, Any]]:
    pairs = []
    with gzip.open(pairs_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))
    return pairs


def train_fdpo(args: argparse.Namespace) -> Dict[str, Any]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    pairs = load_fdpo_pairs(args.pairs_gz)
    if not pairs:
        raise RuntimeError(f"No F-DPO pairs found in {args.pairs_gz}")
    print(f"Loaded {len(pairs)} label-free F-DPO pairs (eps={args.eps}, beta={args.beta})", flush=True)

    if args.tiny:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        cfg = Qwen2Config(
            vocab_size=len(tok), hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=1024,
        )
        base_model = Qwen2ForCausalLM(cfg)
        dev = torch.device("cpu")
        cuda = False
    else:
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        kw: Dict[str, Any] = {"device_map": {"": 0} if torch.cuda.device_count() == 1 else "auto", "trust_remote_code": True}
        if args.load_in_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            kw["torch_dtype"] = torch.float16
        base_model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
        dev = next(base_model.parameters()).device
        cuda = torch.cuda.is_available()

    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base_model.config.use_cache = False
    if not args.tiny:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

    pm = get_peft_model(
        base_model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=2 * args.lora_r,
            lora_dropout=0.05,
            target_modules=LORA_TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    params = [p for p in pm.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()

    # Pre-tokenize and pre-compute reference logprobs (with LoRA disabled -> zero extra VRAM for ref model!)
    encoded: List[Tuple[torch.Tensor, torch.Tensor, int, float, float]] = []
    pm.eval()
    with torch.no_grad(), pm.disable_adapter():
        for pair in pairs:
            prompt_text = pair.get("prompt") or f"Query {pair['index']} causal identification and estimation:\n"
            p_ids = tok(prompt_text, add_special_tokens=False).input_ids[: args.max_prompt_len]
            w_ids = tok(pair["chosen"].strip() + tok.eos_token, add_special_tokens=False).input_ids[: args.max_comp_len]
            l_ids = tok(pair["rejected"].strip() + tok.eos_token, add_special_tokens=False).input_ids[: args.max_comp_len]
            if not w_ids or not l_ids:
                continue
            xw = torch.tensor([p_ids + w_ids], dtype=torch.long, device=dev)
            xl = torch.tensor([p_ids + l_ids], dtype=torch.long, device=dev)
            ref_w = float(_seq_logprob(pm, xw, len(p_ids), cuda).item())
            ref_l = float(_seq_logprob(pm, xl, len(p_ids), cuda).item())
            encoded.append((xw.cpu(), xl.cpu(), len(p_ids), ref_w, ref_l))

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    rng = random.Random(args.seed)
    order: List[int] = []
    for _ in range(args.epochs):
        o = list(range(len(encoded)))
        rng.shuffle(o)
        order.extend(o)
    if args.max_steps > 0:
        order = order[: args.max_steps * args.accum]

    pm.train()
    losses, margins, step = [], [], 0
    for k, idx in enumerate(order):
        xw_c, xl_c, plen, ref_w, ref_l = encoded[idx]
        xw, xl = xw_c.to(dev), xl_c.to(dev)
        pi_w = _seq_logprob(pm, xw, plen, cuda)
        pi_l = _seq_logprob(pm, xl, plen, cuda)
        loss, margin = rdpo_loss(
            pi_w, pi_l,
            torch.tensor(ref_w, device=dev),
            torch.tensor(ref_l, device=dev),
            beta=args.beta,
            eps=args.eps,
        )
        losses.append(float(loss.item()))
        margins.append(margin)
        scaler.scale(loss / args.accum).backward()
        if (k + 1) % args.accum == 0 or (k + 1) == len(order):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 5 == 0 or (k + 1) == len(order):
                print(
                    f"[step {step:3d}] rDPO_loss={sum(losses[-10:])/len(losses[-10:]):.4f} "
                    f"margin={sum(margins[-10:])/len(margins[-10:]):+.4f} ({(time.time()-t0)/60:.1f}m)",
                    flush=True,
                )

    args.outdir.mkdir(parents=True, exist_ok=True)
    pm.save_pretrained(str(args.outdir / "lora_adapter"))
    stats = {
        "n_pairs": len(encoded),
        "steps": step,
        "beta": args.beta,
        "eps": args.eps,
        "init_loss": round(losses[0], 4) if losses else None,
        "final_loss": round(sum(losses[-10:]) / len(losses[-10:]), 4) if losses else None,
        "final_margin": round(sum(margins[-10:]) / len(margins[-10:]), 4) if margins else None,
        "minutes": round((time.time() - t0) / 60.0, 2),
    }
    (args.outdir / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_gz", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--max_prompt_len", type=int, default=1600)
    ap.add_argument("--max_comp_len", type=int, default=900)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tiny", action="store_true")
    args = ap.parse_args()
    stats = train_fdpo(args)
    print("F-DPO training complete:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

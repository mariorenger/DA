#!/usr/bin/env python3
"""Build a self-contained Kaggle 2xT4 notebook for Phase-3 Label-Free F-DPO (rDPO) training + eval.

Packs the full `ecav/` package (including `train_fdpo.py`, `evalue.py`, `cvrp.py`, `fdpo_pairs.py`,
`pilot_runner.py`, and sealed `crb_split.json`), trains QLoRA rDPO on zero-gold preference pairs,
and evaluates the resulting LoRA adapter on CRB v3 across both T4 GPUs.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

ECAV_FILES = [
    "ecav/__init__.py",
    "ecav/splits.py",
    "ecav/schema.py",
    "ecav/evalue.py",
    "ecav/cvrp.py",
    "ecav/falsifier.py",
    "ecav/prompts.py",
    "ecav/evaluator.py",
    "ecav/pilot_runner.py",
    "ecav/fdpo_pairs.py",
    "ecav/spec_curve.py",
    "ecav/train_fdpo.py",
    "results/ecav/crb_split.json",
]


def pack_files(repo_root: Path) -> str:
    bundle = {rel: (repo_root / rel).read_text(encoding="utf-8") for rel in ECAV_FILES}
    return base64.b64encode(zlib.compress(json.dumps(bundle).encode("utf-8"), level=9)).decode("ascii")


def make_code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    }


def make_md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in src.splitlines()],
    }


def build_fdpo_notebook(
    repo_root: Path,
    out_path: Path,
    model_name: str = "Qwen/Qwen3-8B",
    pairs_path: str = "/kaggle/input/ecav-fdpo-pairs/fdpo_pairs.jsonl.gz",
    eval_subset: str = "dev",
    beta: float = 0.1,
    eps: float = 0.05,
    epochs: int = 2,
    lora_r: int = 16,
) -> None:
    payload = pack_files(repo_root)
    cells = [
        make_md_cell(
            f"# Phase-3 Label-Free F-DPO (`rDPO`) Training & Evaluation (`{model_name}`, 2×T4)\n\n"
            f"Trains QLoRA noise-robust rDPO (`beta={beta}`, `eps={eps}`, `epochs={epochs}`, `r={lora_r}`) "
            f"on zero-gold intra-strategy pairs from `{pairs_path}`, then evaluates on `{eval_subset}` "
            "with `scoring_mode=evalue`."
        ),
        make_code_cell(
            "import os, torch\n"
            f"MODEL = {model_name!r}\n"
            f"PAIRS_PATH = {pairs_path!r}\n"
            f"EVAL_SUBSET = {eval_subset!r}\n"
            f"BETA = {beta!r}\n"
            f"EPS = {eps!r}\n"
            f"EPOCHS = {epochs!r}\n"
            f"LORA_R = {lora_r!r}\n"
            "N_GPUS = max(1, torch.cuda.device_count())\n"
            "FDPO_DIR = '/kaggle/working/fdpo_out'\n"
            "EVAL_DIR = '/kaggle/working/fdpo_eval'\n"
            "os.makedirs(FDPO_DIR, exist_ok=True)\n"
            "os.makedirs(EVAL_DIR, exist_ok=True)\n"
            "print(dict(MODEL=MODEL, PAIRS_PATH=PAIRS_PATH, EVAL_SUBSET=EVAL_SUBSET, BETA=BETA, EPS=EPS, EPOCHS=EPOCHS, LORA_R=LORA_R, N_GPUS=N_GPUS))\n"
            "for i in range(torch.cuda.device_count()):\n"
            "    print(f'GPU {i}:', torch.cuda.get_device_name(i))\n"
        ),
        make_code_cell(
            "# Cell 2: Install QLoRA + econometric dependencies\n"
            "import subprocess, sys\n"
            "pkgs = ['peft', 'bitsandbytes', 'accelerate', 'statsmodels', 'linearmodels', 'huggingface_hub', 'pydantic']\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q'] + pkgs)\n"
            "subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', 'rdrobust'])\n"
        ),
        make_code_cell(
            "# Cell 3: Unpack embedded `ecav/` package and sealed `crb_split.json`\n"
            "import base64, json, zlib\n"
            "from pathlib import Path\n"
            f"PAYLOAD = {payload!r}\n"
            "bundle = json.loads(zlib.decompress(base64.b64decode(PAYLOAD)).decode('utf-8'))\n"
            "for rel, text in bundle.items():\n"
            "    p = Path('/kaggle/working') / rel\n"
            "    p.parent.mkdir(parents=True, exist_ok=True)\n"
            "    p.write_text(text, encoding='utf-8')\n"
            "print('Unpacked files:', sorted(bundle.keys()))\n"
        ),
        make_code_cell(
            "# Cell 4: Download CRB v3 and base model weights once\n"
            "from huggingface_hub import snapshot_download\n"
            "CRB_DIR = snapshot_download(\n"
            "    repo_id='syrgkanislab/CausalReasoningBenchmark',\n"
            "    repo_type='dataset',\n"
            "    local_dir='/tmp/crb_v3',\n"
            ")\n"
            "MODEL_DIR = snapshot_download(repo_id=MODEL)\n"
            "print('CRB:', CRB_DIR, '| MODEL:', MODEL_DIR)\n"
        ),
        make_code_cell(
            "# Cell 5: Train QLoRA noise-robust Label-Free rDPO (Proposition 3)\n"
            "import json, subprocess, sys\n"
            "from pathlib import Path\n"
            "train_cmd = [\n"
            "    sys.executable, '-m', 'ecav.train_fdpo',\n"
            "    '--pairs_gz', PAIRS_PATH,\n"
            "    '--model', MODEL_DIR,\n"
            "    '--load_in_4bit',\n"
            "    '--beta', str(BETA),\n"
            "    '--eps', str(EPS),\n"
            "    '--epochs', str(EPOCHS),\n"
            "    '--lora_r', str(LORA_R),\n"
            "    '--outdir', FDPO_DIR,\n"
            "]\n"
            "subprocess.check_call(train_cmd, cwd='/kaggle/working')\n"
            "print('Train stats:', Path(f'{FDPO_DIR}/train_stats.json').read_text())\n"
        ),
        make_code_cell(
            "# Cell 6: Evaluate trained LoRA adapter across 2xT4 GPUs (scoring_mode=evalue)\n"
            "import json, os, subprocess, sys, time\n"
            "from pathlib import Path\n"
            "t0 = time.time()\n"
            "ADAPTER_DIR = f'{FDPO_DIR}/lora_adapter'\n"
            "num_shards = min(2, N_GPUS)\n"
            "procs, shard_dirs = [], []\n"
            "for s in range(num_shards):\n"
            "    sdir = f'{EVAL_DIR}/shard_{s}'\n"
            "    shard_dirs.append(sdir)\n"
            "    env = os.environ.copy()\n"
            "    env['CUDA_VISIBLE_DEVICES'] = str(s)\n"
            "    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n"
            "    cmd = [\n"
            "        sys.executable, '-m', 'ecav.pilot_runner',\n"
            "        '--crb_dir', CRB_DIR,\n"
            "        '--split', '/kaggle/working/results/ecav/crb_split.json',\n"
            "        '--subset', EVAL_SUBSET,\n"
            "        '--arms', 'B1_pot', 'M1_bayesfalsify',\n"
            "        '--scoring_mode', 'evalue',\n"
            "        '--backend', 'hf',\n"
            "        '--model', MODEL_DIR,\n"
            "        '--lora_adapter', ADAPTER_DIR,\n"
            "        '--load_in_4bit',\n"
            "        '--shard_idx', str(s),\n"
            "        '--num_shards', str(num_shards),\n"
            "        '--outdir', sdir,\n"
            "    ]\n"
            "    log_f = open(f'{EVAL_DIR}/shard_{s}.log', 'w')\n"
            "    procs.append((s, subprocess.Popen(cmd, cwd='/kaggle/working', env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))\n"
            "for s, p, log_f in procs:\n"
            "    rc = p.wait()\n"
            "    log_f.close()\n"
            "    print(f'=== Eval shard {s} rc={rc} ({(time.time()-t0)/60:.1f} min) ===')\n"
            "    print(open(f'{EVAL_DIR}/shard_{s}.log').read()[-2000:])\n"
            "    if rc != 0:\n"
            "        raise RuntimeError(f'Eval shard {s} failed with rc={rc}')\n"
            "subprocess.check_call([\n"
            "    sys.executable, '-m', 'ecav.pilot_runner',\n"
            "    '--crb_dir', CRB_DIR,\n"
            "    '--split', '/kaggle/working/results/ecav/crb_split.json',\n"
            "    '--subset', EVAL_SUBSET,\n"
            "    '--arms', 'B1_pot', 'M1_bayesfalsify',\n"
            "    '--scoring_mode', 'evalue',\n"
            "    '--backend', 'hf',\n"
            "    '--model', MODEL,\n"
            "    '--merge_dirs', *shard_dirs,\n"
            "    '--outdir', EVAL_DIR,\n"
            "], cwd='/kaggle/working')\n"
            "print('Summary:', Path(f'{EVAL_DIR}/summary.json').read_text()[:3000])\n"
        ),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Built {out_path} ({out_path.stat().st_size / 1024:.1f} KB) for {model_name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--pairs_path", default="/kaggle/input/ecav-fdpo-pairs/fdpo_pairs.jsonl.gz")
    ap.add_argument("--eval_subset", choices=["dev", "test_sealed"], default="dev")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path("notebooks/ecav_fdpo_kaggle.ipynb"))
    args = ap.parse_args()
    build_fdpo_notebook(
        Path(__file__).resolve().parents[2],
        args.out,
        model_name=args.model,
        pairs_path=args.pairs_path,
        eval_subset=args.eval_subset,
        beta=args.beta,
        eps=args.eps,
        epochs=args.epochs,
        lora_r=args.lora_r,
    )

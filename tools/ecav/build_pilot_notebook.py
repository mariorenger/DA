#!/usr/bin/env python3
"""Build a self-contained Kaggle 2xT4 notebook for the BayesFalsify Phase-2 Pilot on CRB v3.

Runs Shard 0 on GPU 0 and Shard 1 on GPU 1 in parallel (cutting 47-query pilot runtime in half),
then merges both shards cleanly and extracts Label-Free F-DPO pairs + Specification Curve Uncertainty.

Usage:
    python tools/ecav/build_pilot_notebook.py --model Qwen/Qwen3-8B --out notebooks/ecav_pilot_kaggle.ipynb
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
    "results/ecav/crb_split.json",
]


def pack_files(repo_root: Path) -> str:
    bundle = {}
    for rel in ECAV_FILES:
        p = repo_root / rel
        bundle[rel] = p.read_text(encoding="utf-8")
    raw = json.dumps(bundle).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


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


def build_notebook(
    repo_root: Path,
    out_path: Path,
    model_name: str = "Qwen/Qwen3-8B",
    subset: str = "dev",
    question_field: str = "causal_question",
    enable_thinking: bool = False,
    arms: list[str] | None = None,
    scoring_mode: str = "legacy",
    lora_adapter: str | None = None,
) -> None:
    payload = pack_files(repo_root)
    arms_list = arms or ["B1_pot", "B2_pot_sc", "B3_react", "M1_bayesfalsify"]

    cells = [
        make_md_cell(
            f"# BayesFalsify Phase-2/3 Evaluation on CausalReasoningBenchmark v3 (`{model_name}`, 2×T4)\n\n"
            f"Runs strictly controlled equal-schema evaluation on `{subset}` (`{question_field}`, `scoring_mode={scoring_mode}`) sharded across both T4 GPUs:\n"
            + "\n".join(f"- `{a}`" for a in arms_list)
        ),
        make_code_cell(
            "import os, torch\n"
            f"MODEL = {model_name!r}\n"
            f"SUBSET = {subset!r}\n"
            f"QUESTION_FIELD = {question_field!r}\n"
            f"ENABLE_THINKING = {enable_thinking!r}\n"
            f"ARMS = {arms_list!r}\n"
            f"SCORING_MODE = {scoring_mode!r}\n"
            f"LORA_ADAPTER = {lora_adapter!r}\n"
            "N_GPUS = max(1, torch.cuda.device_count())\n"
            "OUTDIR = '/kaggle/working/ecav_pilot_out'\n"
            "os.makedirs(OUTDIR, exist_ok=True)\n"
            "print(dict(MODEL=MODEL, SUBSET=SUBSET, QUESTION_FIELD=QUESTION_FIELD, ARMS=ARMS, SCORING_MODE=SCORING_MODE, LORA_ADAPTER=LORA_ADAPTER, N_GPUS=N_GPUS))\n"
            "for i in range(torch.cuda.device_count()):\n"
            "    print(f'GPU {i}:', torch.cuda.get_device_name(i))\n"
        ),
        make_code_cell(
            "# Cell 2: Install econometric + 4-bit quantization dependencies\n"
            "import subprocess, sys\n"
            "pkgs = ['statsmodels', 'linearmodels', 'bitsandbytes', 'accelerate', 'peft', 'huggingface_hub', 'pydantic']\n"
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
            "# Cell 4: Pre-download CRB v3 and HuggingFace model weights once into cache\n"
            "from huggingface_hub import snapshot_download\n"
            "CRB_DIR = snapshot_download(\n"
            "    repo_id='syrgkanislab/CausalReasoningBenchmark',\n"
            "    repo_type='dataset',\n"
            "    local_dir='/tmp/crb_v3',\n"
            ")\n"
            "print('CRB v3 ready at:', CRB_DIR)\n"
            "MODEL_DIR = snapshot_download(repo_id=MODEL)\n"
            "print('Model cached at:', MODEL_DIR)\n"
        ),
        make_code_cell(
            "# Cell 5: Launch parallel GPU workers (Shard 0 on GPU 0, Shard 1 on GPU 1)\n"
            "import os, subprocess, sys, time\n"
            "t0 = time.time()\n"
            "num_shards = min(2, N_GPUS)\n"
            "procs = []\n"
            "shard_dirs = []\n"
            "for s in range(num_shards):\n"
            "    sdir = f'{OUTDIR}/shard_{s}'\n"
            "    shard_dirs.append(sdir)\n"
            "    env = os.environ.copy()\n"
            "    env['CUDA_VISIBLE_DEVICES'] = str(s)\n"
            "    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n"
            "    cmd = [\n"
            "        sys.executable, '-m', 'ecav.pilot_runner',\n"
            "        '--crb_dir', CRB_DIR,\n"
            "        '--split', '/kaggle/working/results/ecav/crb_split.json',\n"
            "        '--subset', SUBSET,\n"
            "        '--question_field', QUESTION_FIELD,\n"
            "        '--arms', *ARMS,\n"
            "        '--scoring_mode', SCORING_MODE,\n"
            "        '--backend', 'hf',\n"
            "        '--model', MODEL_DIR,\n"
            "        '--load_in_4bit',\n"
            "        '--shard_idx', str(s),\n"
            "        '--num_shards', str(num_shards),\n"
            "        '--outdir', sdir,\n"
            "    ]\n"
            "    if LORA_ADAPTER:\n"
            "        cmd.extend(['--lora_adapter', LORA_ADAPTER])\n"
            "    if ENABLE_THINKING:\n"
            "        cmd.append('--enable_thinking')\n"
            "    log_f = open(f'{OUTDIR}/shard_{s}.log', 'w')\n"
            "    p = subprocess.Popen(cmd, cwd='/kaggle/working', env=env, stdout=log_f, stderr=subprocess.STDOUT)\n"
            "    procs.append((s, p, log_f))\n"
            "    print(f'Started shard {s} on GPU {s}, pid={p.pid}', flush=True)\n"
            "for s, p, log_f in procs:\n"
            "    rc = p.wait()\n"
            "    log_f.close()\n"
            "    print(f'=== Shard {s} finished rc={rc} ({(time.time()-t0)/60:.1f} min) ===')\n"
            "    print(open(f'{OUTDIR}/shard_{s}.log').read()[-2500:])\n"
            "    if rc != 0:\n"
            "        raise RuntimeError(f'Shard {s} failed with rc={rc}')\n"
        ),
        make_code_cell(
            "# Cell 6: Merge shards, run official CRB v3 eval, extract Label-Free F-DPO pairs & Spec Curve\n"
            "import json, subprocess, sys\n"
            "from pathlib import Path\n"
            "merge_cmd = [\n"
            "    sys.executable, '-m', 'ecav.pilot_runner',\n"
            "    '--crb_dir', CRB_DIR,\n"
            "    '--split', '/kaggle/working/results/ecav/crb_split.json',\n"
            "    '--subset', SUBSET,\n"
            "    '--question_field', QUESTION_FIELD,\n"
            "    '--arms', *ARMS,\n"
            "    '--scoring_mode', SCORING_MODE,\n"
            "    '--backend', 'hf',\n"
            "    '--model', MODEL,\n"
            "    '--merge_dirs', *shard_dirs,\n"
            "    '--outdir', OUTDIR,\n"
            "]\n"
            "subprocess.check_call(merge_cmd, cwd='/kaggle/working')\n"
            "subprocess.check_call([\n"
            "    sys.executable, '-m', 'ecav.fdpo_pairs',\n"
            "    f'{OUTDIR}/raw_candidates.jsonl.gz',\n"
            "    '--crb_dir', CRB_DIR,\n"
            "    '--out', f'{OUTDIR}/fdpo_pairs.jsonl.gz',\n"
            "], cwd='/kaggle/working')\n"
            "sc_out = subprocess.check_output([\n"
            "    sys.executable, '-m', 'ecav.spec_curve',\n"
            "    f'{OUTDIR}/raw_candidates.jsonl.gz',\n"
            "], cwd='/kaggle/working', text=True)\n"
            "Path(f'{OUTDIR}/spec_curve.json').write_text(sc_out)\n"
            "print('Spec curve:', sc_out)\n"
            "summary = json.loads(Path(f'{OUTDIR}/summary.json').read_text())\n"
            "print('Paired diffs vs M1:', json.dumps(summary['paired_diffs_vs_M1'], indent=2))\n"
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
    ap.add_argument("--subset", default="dev")
    ap.add_argument("--question_field", default="causal_question")
    ap.add_argument("--enable_thinking", action="store_true")
    ap.add_argument("--arms", nargs="+", default=["B1_pot", "B2_pot_sc", "B3_react", "M1_bayesfalsify"])
    ap.add_argument("--scoring_mode", choices=["legacy", "evalue"], default="legacy")
    ap.add_argument("--lora_adapter", default=None)
    ap.add_argument("--out", type=Path, default=Path("notebooks/ecav_pilot_kaggle.ipynb"))
    args = ap.parse_args()
    build_notebook(
        Path(__file__).resolve().parents[2],
        args.out,
        model_name=args.model,
        subset=args.subset,
        question_field=args.question_field,
        enable_thinking=args.enable_thinking,
        arms=args.arms,
        scoring_mode=args.scoring_mode,
        lora_adapter=args.lora_adapter,
    )

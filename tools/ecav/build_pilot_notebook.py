#!/usr/bin/env python3
"""Build a self-contained Kaggle 2xT4 notebook for the BayesFalsify Phase-2 Pilot on CRB v3.

Embeds the clean `ecav/` package and sealed `results/ecav/crb_split.json` directly into the notebook
so Kaggle kernels need zero external git pulls or private datasets.

Usage:
    python tools/ecav/build_pilot_notebook.py --out notebooks/ecav_pilot_kaggle.ipynb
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


def build_notebook(repo_root: Path, out_path: Path) -> None:
    payload = pack_files(repo_root)

    cells = [
        make_md_cell(
            "# BayesFalsify Phase-2 Pilot on CausalReasoningBenchmark v3 (Kaggle 2×T4)\n\n"
            "Runs strictly controlled equal-schema evaluation on the 47-query `dev` split (37 paper clusters):\n"
            "- `B1_pot`: Standard PoT + traceback repair\n"
            "- `B2_pot_sc`: Self-Consistent PoT (K=3)\n"
            "- `B3_react`: 2-turn generic self-critique (no falsification diagnostics)\n"
            "- `M1_bayesfalsify`: Semantic Causal Role Decomposition + L_falsify(D | h) + Posterior Revision"
        ),
        make_code_cell(
            "# Cell 1: Configuration (override via environment variables if needed)\n"
            "import os\n"
            "MODEL = os.environ.get('ECAV_MODEL', 'Qwen/Qwen3-8B')\n"
            "BACKEND = os.environ.get('ECAV_BACKEND', 'hf')  # 'hf' (4-bit) or 'vllm'\n"
            "SUBSET = os.environ.get('ECAV_SUBSET', 'dev')\n"
            "QUESTION_FIELD = os.environ.get('ECAV_QFIELD', 'causal_question')  # or 'vague_question'\n"
            "LIMIT = int(os.environ.get('ECAV_LIMIT', '0'))  # 0 = all 47 dev queries\n"
            "ENABLE_THINKING = os.environ.get('ECAV_THINK', '0') == '1'\n"
            "OUTDIR = '/kaggle/working/ecav_pilot_out'\n"
            "print(dict(MODEL=MODEL, BACKEND=BACKEND, SUBSET=SUBSET, QUESTION_FIELD=QUESTION_FIELD, LIMIT=LIMIT))\n"
        ),
        make_code_cell(
            "# Cell 2: Install econometric + quantization dependencies\n"
            "import subprocess, sys\n"
            "pkgs = ['statsmodels', 'linearmodels', 'bitsandbytes', 'accelerate', 'huggingface_hub', 'pydantic']\n"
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
            "# Cell 4: Download CausalReasoningBenchmark v3 from HuggingFace\n"
            "from huggingface_hub import snapshot_download\n"
            "CRB_DIR = snapshot_download(\n"
            "    repo_id='syrgkanislab/CausalReasoningBenchmark',\n"
            "    repo_type='dataset',\n"
            "    local_dir='/kaggle/working/crb_v3',\n"
            ")\n"
            "print('CRB v3 ready at:', CRB_DIR)\n"
        ),
        make_code_cell(
            "# Cell 5: Run BayesFalsify Pilot & Equal-Cost Baselines\n"
            "import subprocess, sys\n"
            "cmd = [\n"
            "    sys.executable, '-m', 'ecav.pilot_runner',\n"
            "    '--crb_dir', CRB_DIR,\n"
            "    '--split', '/kaggle/working/results/ecav/crb_split.json',\n"
            "    '--subset', SUBSET,\n"
            "    '--question_field', QUESTION_FIELD,\n"
            "    '--backend', BACKEND,\n"
            "    '--model', MODEL,\n"
            "    '--load_in_4bit',\n"
            "    '--outdir', OUTDIR,\n"
            "]\n"
            "if LIMIT > 0:\n"
            "    cmd += ['--limit', str(LIMIT)]\n"
            "if ENABLE_THINKING:\n"
            "    cmd += ['--enable_thinking']\n"
            "print('Running:', ' '.join(cmd))\n"
            "subprocess.check_call(cmd, cwd='/kaggle/working')\n"
        ),
        make_code_cell(
            "# Cell 6: Extract Label-Free F-DPO Preference Pairs & Print Final Summary\n"
            "import json, subprocess, sys\n"
            "from pathlib import Path\n"
            "subprocess.check_call([\n"
            "    sys.executable, '-m', 'ecav.fdpo_pairs',\n"
            "    f'{OUTDIR}/raw_candidates.jsonl.gz',\n"
            "    '--out', f'{OUTDIR}/fdpo_pairs.jsonl.gz',\n"
            "], cwd='/kaggle/working')\n"
            "summary = json.loads(Path(f'{OUTDIR}/summary.json').read_text())\n"
            "print(json.dumps(summary['paired_diffs_vs_M1'], indent=2))\n"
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
    print(f"Built {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("notebooks/ecav_pilot_kaggle.ipynb"))
    args = ap.parse_args()
    build_notebook(Path(__file__).resolve().parents[2], args.out)

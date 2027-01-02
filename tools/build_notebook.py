import json
"""Build the self-contained Kaggle notebook from the package sources.

    python tools/build_notebook.py   ->  notebooks/hgcd_kaggle.ipynb

The notebook embeds every hgcd/*.py file via %%writefile, so it runs on Kaggle with
"Run All" without cloning this repository (Internet must be ON to download models/data).
"""

import glob
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULES = ["__init__", "data", "chain", "prompts", "lm", "decoding", "experiments", "metrics",
           "report", "pipeline", "causaldec", "cftrain", "egen", "cfrl", "hall", "compress", "blind", "scalecopy", "stride", "waitfix", "loadweight", "intercheck", "cuedistill", "ruleverify", "propagate", "gsmprop", "probedetect", "vote", "causalengine", "cladder", "r55_translations", "cladder_cls", "vote2", "causalengine2", "cladder3", "selftrain", "cladder4", "cltrain", "engine5", "estengine", "designcheck", "causci", "selfgen", "probe_extract", "r76_inputs", "reader", "verbalize", "scbase", "potcl", "synth", "distill", "pairs", "iit", "specread", "pairs_cot", "calm", "calmp", "e4a_slice", "rewrite", "syntax", "synaug_data", "synaug", "localtrace", "alltrace", "twopair", "threestage", "selfsample", "r127data", "selftalk", "math500"]

INTRO = """# Read, not reasoned? Kaggle run-all

**Setup:** *Settings -> Accelerator -> GPU T4 x2*, *Settings -> Internet -> On*, then **Save Version -> Run All**.
Two notebooks can run at the same time (each uses its own 2 GPUs):

* **A_reliance_small** (~8 h): estimator benchmark for Qwen2.5-0.5B/1.5B/3B and SmolLM2-1.7B with the
  round-3 additions: resampled-baseline rollout, wrong-answer copy test (conditioned on chains the model
  solves), volume-matched mask control, raw log-prob effects.
* **B_7b_and_mediation** (~8 h): Qwen2.5-7B estimator benchmark (sharded over both GPUs), then the exact
  mediation analysis on MuSiQue at n=500 for Qwen2.5-1.5B and 3B.

No job starts after `MAX_START_HOURS`, so the session never hits Kaggle's 12-hour limit (which would
discard all output). Download `results_<notebook>.zip` at the end.
"""

CFG_TEMPLATE = """# ---- configuration -------------------------------------------------------------
NOTEBOOK = "{name}"
OUT = "/kaggle/working/results" if os.path.isdir("/kaggle/working") else "results"
MAX_START_HOURS = 8.5   # never START a job after this many hours (Kaggle kills sessions at 12 h
                        # and then saves nothing); finished jobs are always kept
# PHASES run one after another; inside a phase, each GPU queue runs in parallel.
# job = (label, model, preset, extra CLI args)
PHASES = {phases}
"""

RUN = """import subprocess, sys, threading, time, torch
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
ngpu = torch.cuda.device_count()

def run_job(label, model, preset, extra, gpus):
    if (time.time() - T0) / 3600 > MAX_START_HOURS:
        print(f"[{label}] SKIPPED: past MAX_START_HOURS"); return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus)
    out = f"{OUT}/{preset}_{label}"
    with open(out + ".log", "w") as log:
        cmd = ([sys.executable, "-m", "hgcd.cfrl", "--model", model, "--outdir", out, *extra]
               if preset.startswith("cfrl") else
               [sys.executable, "-m", "hgcd.hall", "--model", model, "--outdir", out, *extra]
               if preset.startswith("hall") else
               [sys.executable, "-m", "hgcd.compress", "--model", model, "--outdir", out, *extra]
               if preset.startswith("compress") else
               [sys.executable, "-m", "hgcd.blind", "--model", model, "--outdir", out, *extra]
               if preset.startswith("blind") else
               [sys.executable, "-m", "hgcd.scalecopy", "--model", model, "--outdir", out, *extra]
               if preset.startswith("scale") else
               [sys.executable, "-m", "hgcd.stride", "--model", model, "--outdir", out, *extra]
               if preset.startswith("stride") else
               [sys.executable, "-m", "hgcd.waitfix", "--model", model, "--outdir", out, *extra]
               if preset.startswith("waitfix") else
               [sys.executable, "-m", "hgcd.intercheck", "--model", model, "--outdir", out, *extra]
               if preset.startswith("intercheck") else
               [sys.executable, "-m", "hgcd.cuedistill", "--model", model, "--outdir", out, *extra]
               if preset.startswith("cuedistill") else
               [sys.executable, "-m", "hgcd.ruleverify", "--model", model, "--outdir", out, *extra]
               if preset.startswith("ruleverify") else
               [sys.executable, "-m", "hgcd.propagate", "--model", model, "--outdir", out, *extra]
               if preset.startswith("propagate") else
               [sys.executable, "-m", "hgcd.gsmprop", "--model", model, "--outdir", out, *extra]
               if preset.startswith("gsmprop") else
               [sys.executable, "-m", "hgcd.probedetect", "--model", model, "--outdir", out, *extra]
               if preset.startswith("probedetect") else
               [sys.executable, "-m", "hgcd.vote", "--model", model, "--outdir", out, *extra]
               if preset.startswith("vote") else
               [sys.executable, "-m", "hgcd.cladder", "--model", model, "--outdir", out, *extra]
               if preset.startswith("cladder") else
               [sys.executable, "-m", "hgcd.cladder_cls", "--model", model, "--outdir", out, *extra]
               if preset.startswith("clsq") else
               [sys.executable, "-m", "hgcd.vote2", "--model", model, "--outdir", out, *extra]
               if preset.startswith("selvote") else
               [sys.executable, "-m", "hgcd.cladder3", "--model", model, "--outdir", out, *extra]
               if preset.startswith("cl3") else
               [sys.executable, "-m", "hgcd.cladder4", "--model", model, "--outdir", out, *extra]
               if preset.startswith("ccl4") else
               [sys.executable, "-m", "hgcd.causci", "--model", model, "--outdir", out, *extra]
               if preset.startswith("causci") else
               [sys.executable, "-m", "hgcd.selfgen", "--model", model, "--outdir", out, *extra]
               if preset.startswith("sgen") else
               [sys.executable, "-m", "hgcd.probe_extract", "--model", model, "--outdir", out, *extra]
               if preset.startswith("probex") else
               [sys.executable, "-m", "hgcd.reader", "--model", model, "--outdir", out, *extra]
               if preset.startswith("reader") else
               [sys.executable, "-m", "hgcd.scbase", "--model", model, "--outdir", out, *extra]
               if preset.startswith("scbase") else
               [sys.executable, "-m", "hgcd.distill", "--model", model, "--outdir", out, *extra]
               if preset.startswith("distill") else
               [sys.executable, "-m", "hgcd.calmp", "--model", model, "--outdir", out, *extra]
               if preset.startswith("calmp") else
               [sys.executable, "-m", "hgcd.calm", "--model", model, "--outdir", out, *extra]
               if preset.startswith("calm") else
               [sys.executable, "-m", "hgcd.rewrite", "--model", model, "--outdir", out, *extra]
               if preset.startswith("rewrite") else
               [sys.executable, "-m", "hgcd.syntax", "--model", model, "--outdir", out, *extra]
               if preset.startswith("syntax") else
               [sys.executable, "-m", "hgcd.synaug", "--model", model, "--outdir", out, *extra]
               if preset.startswith("synaug") else
               [sys.executable, "-m", "hgcd.localtrace", "--model", model, "--outdir", out, *extra]
               if preset.startswith("localtrace") else
               [sys.executable, "-m", "hgcd.alltrace", "--model", model, "--outdir", out, *extra]
               if preset.startswith("alltrace") else
               [sys.executable, "-m", "hgcd.threestage", "--model", model, "--outdir", out, *extra]
               if preset.startswith("threestage") else
               [sys.executable, "-m", "hgcd.selfsample", "--model", model, "--outdir", out, *extra]
               if preset.startswith("selfsample") else
               [sys.executable, "-m", "hgcd.selftalk", "--model", model, "--outdir", out, *extra]
               if preset.startswith("selftalk") else
               [sys.executable, "-m", "hgcd.math500", "--model", model, "--outdir", out, *extra]
               if preset.startswith("math500") else
               [sys.executable, "-m", "hgcd.pairs_cot", "--model", model, "--outdir", out, *extra]
               if preset.startswith("pcot") else
               [sys.executable, "-m", "hgcd.iit", "--model", model, "--outdir", out, *extra]
               if preset.startswith("iit") else
               [sys.executable, "-m", "hgcd.specread", "--model", model, "--outdir", out, *extra]
               if preset.startswith("specread") else
               [sys.executable, "-m", "hgcd.potcl", "--model", model, "--outdir", out, *extra]
               if preset.startswith("potcl") else
               [sys.executable, "-m", "hgcd.cltrain", "--model", model, "--outdir", out, *extra]
               if preset.startswith("cltr") else
               [sys.executable, "-m", "hgcd.selftrain", "--model", model, "--outdir", out, *extra]
               if preset.startswith("selftrain") else
               [sys.executable, "-m", "hgcd.loadweight", "--model", model, "--outdir", out, *extra]
               if preset.startswith("loadweight") else
               [sys.executable, "-m", "hgcd.egen", "--model", model, "--outdir", out, *extra]
               if preset.startswith("egen") else
               [sys.executable, "-m", "hgcd.cftrain", "--model", model, "--outdir", out, *extra]
               if preset.startswith("cftrain") else
               [sys.executable, "-m", "hgcd.causaldec", "--model", model, "--outdir", out, *extra]
               if preset.startswith("causaldec") else
               [sys.executable, "-m", "hgcd.pipeline", "--preset", preset, "--model", model,
                "--outdir", out, *extra])
        rc = subprocess.call(cmd,
                             env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"[{label}] exit {rc} after {(time.time() - T0) / 3600:.1f} h; log tail:")
    print("".join(open(out + ".log").readlines()[-14:]))

def run_queue(gpus, queue):
    for job in queue:
        run_job(*job, gpus)

for name, queues in PHASES.items():
    print("=" * 20, "phase", name)
    if ngpu < 2 and len(queues) > 1:  # single GPU: serialise
        queues = {"0": [j for q in queues.values() for j in q]}
    ths = [threading.Thread(target=run_queue, args=(g, q)) for g, q in queues.items()]
    for t in ths: t.start()
    for t in ths: t.join()
"""

REPORT = """import json, glob, pandas as pd
from IPython.display import display
from hgcd import report as R
dirs = {os.path.basename(d): d for d in sorted(glob.glob(f"{OUT}/*")) if os.path.isdir(d)}
rel = {k: v for k, v in dirs.items() if k.startswith("reliance")}
if rel:
    df = R.reliance_table(rel, f"{OUT}/tab_reliance.tex", f"{OUT}/reliance_vs_scale.pdf")
    display(df)
    print(open(f"{OUT}/tab_reliance.tex").read())
for k, d in dirs.items():
    if os.path.exists(f"{d}/summary.csv"):
        print("=" * 10, k); print(pd.read_csv(f"{d}/summary.csv").round(3).to_string())
    if os.path.exists(f"{d}/summary.json"):
        s = json.load(open(f"{d}/summary.json"))
        print(k, "copy_wrong:", s.get("copy_wrong"))
    for f in sorted(glob.glob(f"{d}/tab_*.tex")):
        print("=" * 10, k, os.path.basename(f)); print(open(f).read())
"""


NOTEBOOKS = {
    "A_reliance_small": """{
    "estimators": {
        "0": [("qwen-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", "reliance", ()),
              ("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "reliance", ())],
        "1": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "reliance", ()),
              ("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "reliance", ())],
    },
}""",
    "B_7b_and_mediation": """{
    "7b": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "reliance_7b", ("--device_map", "auto"))]},
    "mediation_n500": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "mediation", ())],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "mediation", ())],
    },
}""",
    # ---- round 9: decoding with causal / structural information (hgcd/causaldec.py)
    "C_symbolic_clutrr": """{
    "small": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_clutrr",
               ("--task", "clutrr", "--max_minutes", "240"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "causaldec_clutrr",
               ("--task", "clutrr", "--max_minutes", "240"))],
    },
    "7b": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "causaldec_clutrr",
                    ("--task", "clutrr", "--device_map", "auto", "--bs", "4", "--max_minutes", "300"))]},
}""",
    "C2_extract_clutrr": """{
    "small": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_clutrr",
               ("--task", "clutrr", "--max_minutes", "240"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "causaldec_clutrr",
               ("--task", "clutrr", "--max_minutes", "240"))],
    },
    "7b": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "causaldec_clutrr",
                    ("--task", "clutrr", "--device_map", "auto", "--bs", "4", "--max_minutes", "300"))]},
}""",
    # confirmation on held-out chain lengths (k = 5, 7, 9, 10 were never looked at), with a
    # compute-matched self-consistency baseline (10 sampled chains)
    "C3_confirm_clutrr": """{
    "small": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_clutrr",
               ("--task", "clutrr", "--ks", "5", "7", "9", "10", "--seed", "1", "--sc_extra", "5",
                "--max_minutes", "300"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "causaldec_clutrr",
               ("--task", "clutrr", "--ks", "5", "7", "9", "10", "--seed", "1", "--sc_extra", "5",
                "--max_minutes", "300"))],
    },
    "7b": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "causaldec_clutrr",
                    ("--task", "clutrr", "--ks", "5", "7", "9", "10", "--seed", "1", "--sc_extra", "5",
                     "--device_map", "auto", "--bs", "4", "--max_minutes", "330"))]},
}""",
    # soft attention selection (after M_select_orig showed hard top-K filtering loses gold paragraphs)
    "M2_soft_select": """{
    "soft": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_musique",
               ("--task", "musique", "--n", "500", "--conditions", "orig", "dist8", "--sc_n", "0",
                "--ms_methods", "attn_rerank", "attn_drop2", "--max_minutes", "420"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "causaldec_musique",
               ("--task", "musique", "--n", "500", "--conditions", "orig", "dist8", "--sc_n", "0",
                "--ms_methods", "attn_rerank", "attn_drop2", "--bs", "4", "--max_minutes", "420"))],
    },
}""",
    # pre-registered: gender-aware extraction on the never-used CLUTRR validation split
    "C4_gender_clutrr": """{
    "small": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_clutrr",
               ("--task", "clutrr", "--split", "validation", "--ks", "2", "3", "4", "--n_per_k", "100",
                "--seed", "2", "--sc_extra", "5", "--max_minutes", "300"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "causaldec_clutrr",
               ("--task", "clutrr", "--split", "validation", "--ks", "2", "3", "4", "--n_per_k", "100",
                "--seed", "2", "--sc_extra", "5", "--max_minutes", "300"))],
    },
    "7b": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "causaldec_clutrr",
                    ("--task", "clutrr", "--split", "validation", "--ks", "2", "3", "4", "--n_per_k", "100",
                     "--seed", "2", "--sc_extra", "5", "--device_map", "auto", "--bs", "4",
                     "--max_minutes", "330"))]},
}""",
    # pre-registered: gender-aware extraction on fresh long chains (other CLUTRR task, never used)
    "C5_long_clutrr": """{
    "small": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_clutrr",
               ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "5", "6", "7", "8",
                "--n_per_k", "50", "--seed", "5", "--sc_extra", "5", "--max_minutes", "300"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "causaldec_clutrr",
               ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "5", "6", "7", "8",
                "--n_per_k", "50", "--seed", "5", "--sc_extra", "5", "--max_minutes", "300"))],
    },
    "7b": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "causaldec_clutrr",
                    ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "5", "6", "7", "8",
                     "--n_per_k", "50", "--seed", "5", "--sc_extra", "5", "--device_map", "auto",
                     "--bs", "4", "--max_minutes", "330"))]},
}""",
    # rerun of the Qwen-1.5B attention variants after the fp16 attention bug (scores were
    # non-finite, so selection fell back to the first paragraphs) + fresh short-chain CLUTRR check
    "M3_fix15_C6": """{
    "fix": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_musique",
               ("--task", "musique", "--n", "500", "--conditions", "orig", "dist8", "--sc_n", "0",
                "--ms_methods", "attn_sel", "attn_rerank", "attn_drop2", "--max_minutes", "420"))],
        "1": [("c6-qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_clutrr",
               ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "2", "3", "4",
                "--n_per_k", "60", "--seed", "7", "--sc_extra", "5", "--max_minutes", "300"))],
    },
}""",
    "C6_fresh_short": """{
    "small": {"0": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "causaldec_clutrr",
                     ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "2", "3", "4",
                      "--n_per_k", "60", "--seed", "7", "--sc_extra", "5", "--max_minutes", "300"))]},
    "7b": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "causaldec_clutrr",
                    ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "2", "3", "4",
                     "--n_per_k", "60", "--seed", "7", "--sc_extra", "5", "--device_map", "auto",
                     "--bs", "4", "--max_minutes", "300"))]},
}""",
    # ablation: same extracted facts, LLM composes vs rule table composes (fresh C6/C5 questions)
    "C7_ablate_small": """{
    "ablate": {
        "0": [("short-qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_clutrr", ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "2", "3", "4", "--n_per_k", "60", "--seed", "7", "--ext_llm", "1", "--sc_extra", "0", "--max_minutes", "200")),
              ("long-qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_clutrr", ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "5", "6", "7", "8", "--n_per_k", "50", "--seed", "5", "--ext_llm", "1", "--sc_extra", "0", "--max_minutes", "420"))],
        "1": [("short-qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "causaldec_clutrr", ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "2", "3", "4", "--n_per_k", "60", "--seed", "7", "--ext_llm", "1", "--sc_extra", "0", "--max_minutes", "200")),
              ("long-qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "causaldec_clutrr", ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "5", "6", "7", "8", "--n_per_k", "50", "--seed", "5", "--ext_llm", "1", "--sc_extra", "0", "--max_minutes", "420"))],
    },
}""",
    "C7_ablate_7b": """{
    "7b": {"0,1": [("short-qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "causaldec_clutrr",
                     ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "2", "3", "4", "--n_per_k", "60", "--seed", "7", "--ext_llm", "1", "--sc_extra", "0", "--device_map", "auto", "--bs", "4", "--max_minutes", "240")),
                    ("long-qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "causaldec_clutrr",
                     ("--task", "clutrr", "--task_name", "gen_train23_test2to10", "--ks", "5", "6", "7", "8", "--n_per_k", "50", "--seed", "5", "--ext_llm", "1", "--sc_extra", "0", "--device_map", "auto", "--bs", "4", "--max_minutes", "470"))]},
}""",
    # round 10: structured-chain SFT (see REVIEW.md, pre-registered); one seed per notebook
    "CF1_seed0": """{
    "cf1": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "cftrain",
               ("--arms", "s_plain", "s_struct", "--seed", "0", "--max_minutes", "560"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "cftrain",
               ("--arms", "s_plain", "s_struct", "--seed", "0", "--max_minutes", "560"))],
    },
}""",
    "CF1_seed1": """{
    "cf1": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "cftrain",
               ("--arms", "s_plain", "s_struct", "--seed", "1", "--max_minutes", "560"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "cftrain",
               ("--arms", "s_plain", "s_struct", "--seed", "1", "--max_minutes", "560"))],
    },
}""",
    # round 10b: does the structured-chain recipe generalise? (see REVIEW.md, pre-registered)
    "EG1_musique": """{
    "eg1": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "egen",
               ("--dataset", "musique", "--arms", "p0", "s_ans", "s_plain", "s_struct", "--n_train", "2000",
                "--conds", "orig", "dist8", "--max_minutes", "560"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "egen",
               ("--dataset", "musique", "--arms", "s_ans", "s_plain", "s_struct", "--n_train", "1500",
                "--conds", "orig", "dist8", "--max_minutes", "560"))],
    },
}""",
    "EG1_wiki2": """{
    "eg1": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "egen",
               ("--dataset", "wiki2", "--arms", "p0", "s_ans", "s_plain", "s_struct", "--n_train", "2000",
                "--max_minutes", "560"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "egen",
               ("--dataset", "wiki2", "--arms", "p0", "s_ans", "s_plain", "s_struct", "--n_train", "1500",
                "--max_minutes", "560"))],
    },
}""",
    # round 11 (see REVIEW.md, pre-registered): causal training methods on CLUTRR, 7B, OOD type shift
    "CF3_dpo_s0": """{
    "cf3": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "cfrl",
               ("--arms", "s_ans", "s_dpo", "--seed", "0", "--max_minutes", "540"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "cfrl",
               ("--arms", "s_ans", "s_dpo", "--seed", "0", "--max_minutes", "540"))],
    },
}""",
    "CF3_dpo_s1": """{
    "cf3": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "cfrl",
               ("--arms", "s_ans", "s_dpo", "--seed", "1", "--max_minutes", "540"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "cfrl",
               ("--arms", "s_ans", "s_dpo", "--seed", "1", "--max_minutes", "540"))],
    },
}""",
    "CF3_grpo": """{
    "cf3": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "cfrl",
               ("--arms", "s_grpo", "--seed", "0", "--rl_steps", "200", "--rl_minutes", "120", "--max_minutes", "540"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "cfrl",
               ("--arms", "s_grpo", "--seed", "0", "--rl_steps", "200", "--rl_minutes", "150", "--max_minutes", "540"))],
    },
}""",
    "CF4_7b": """{
    "7b": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "cfrl",
                    ("--arms", "s_plain", "s_ans", "--device_map", "auto", "--mb", "1", "--accum", "16",
                     "--bs", "4", "--seed", "0", "--max_minutes", "560"))]},
}""",
    "EG2_musique_ood": """{
    "eg1": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "egen",
               ("--dataset", "musique", "--arms", "p0", "s_ans", "s_plain", "s_struct", "--n_train", "2000",
                "--conds", "orig", "dist8", "--max_minutes", "420"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "egen",
               ("--dataset", "musique", "--arms", "s_ans", "s_plain", "s_struct", "--n_train", "1500",
                "--conds", "orig", "dist8", "--max_minutes", "420"))],
    },
    "ood": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "egen",
               ("--dataset", "wiki2", "--arms", "s_ans", "s_plain", "--n_train", "2000",
                "--train_types", "compositional", "--eval_types", "inference", "--max_minutes", "560"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "egen",
               ("--dataset", "wiki2", "--arms", "s_ans", "s_plain", "--n_train", "1500",
                "--train_types", "compositional", "--eval_types", "inference", "--max_minutes", "560"))],
    },
}""",
    # round 12 (see REVIEW.md, pre-registered): Qwen3, thinking mode, teacher distillation, hard-prompt RL
    "R12_q3_8b": """{
    "q8": {"0,1": [("qwen3-8b", "Qwen/Qwen3-8B", "cfrl",
                    ("--arms", "p_fs", "p_think", "s_plain", "s_ans", "--device_map", "auto", "--mb", "1", "--accum", "16",
                     "--bs", "8", "--think_n", "60", "--think_tokens", "1500", "--seed", "0", "--max_minutes", "560"))]},
}""",
    "R12_q3_small": """{
    "q3": {
        "0": [("qwen3-4b", "Qwen/Qwen3-4B", "cfrl",
               ("--arms", "p_fs", "p_think", "s_plain", "s_ans", "s_grpo", "--rl_hard", "1", "--rl_steps", "250",
                "--rl_minutes", "120", "--bs", "8", "--think_n", "100", "--think_tokens", "1500", "--seed", "0",
                "--max_minutes", "560"))],
        "1": [("qwen3-1.7b", "Qwen/Qwen3-1.7B", "cfrl",
               ("--arms", "p_fs", "s_plain", "s_ans", "s_grpo", "--rl_hard", "1", "--rl_steps", "250",
                "--rl_minutes", "100", "--bs", "8", "--seed", "0", "--max_minutes", "560"))],
    },
}""",
    # relaunch after the p_think NameError (covered not imported); p_think moved last so SFT results are not lost
    "R12_q3_8b_b": """{
    "q8": {"0,1": [("qwen3-8b", "Qwen/Qwen3-8B", "cfrl",
                    ("--arms", "s_plain", "s_ans", "p_think", "--device_map", "auto", "--mb", "1", "--accum", "16",
                     "--bs", "8", "--think_n", "60", "--think_tokens", "1500", "--seed", "0", "--max_minutes", "560"))]},
}""",
    "R12_q3_4b": """{
    "q4": {"0,1": [("qwen3-4b", "Qwen/Qwen3-4B", "cfrl",
                    ("--arms", "p_fs", "s_plain", "s_ans", "s_grpo", "p_think", "--rl_hard", "1", "--rl_steps", "250",
                     "--rl_minutes", "120", "--bs", "8", "--think_n", "100", "--think_tokens", "1500", "--seed", "0",
                     "--max_minutes", "560"))]},
}""",
    "R12_star": """{
    "star": {"0,1": [("qwen3-4b", "Qwen/Qwen3-4B", "cfrl",
                      ("--arms", "s_plain", "s_star", "--teacher", "Qwen/Qwen3-8B", "--teacher_device_map", "auto",
                       "--star_n", "1500", "--star_k", "2", "--bs", "8", "--seed", "0", "--max_minutes", "560"))]},
}""",
    # round 13 (see REVIEW.md, pre-registered): context-faithful answering and abstention on MuSiQue
    "R13_q25_3b": """{
    "h": {
        "0": [("qwen-3b-a", "Qwen/Qwen2.5-3B-Instruct", "hall",
               ("--arms", "p_inst", "s_plain", "s_abs", "s_abs_cf", "--bs", "6", "--seed", "0", "--max_minutes", "600"))],
        "1": [("qwen-3b-b", "Qwen/Qwen2.5-3B-Instruct", "hall",
               ("--arms", "s_dpo", "s_rl", "--bs", "6", "--seed", "0", "--max_minutes", "600"))],
    },
}""",
    "R13_q3_4b": """{
    "h": {
        "0": [("qwen3-4b-a", "Qwen/Qwen3-4B", "hall",
               ("--arms", "p_inst", "s_plain", "s_abs", "s_abs_cf", "--bs", "6", "--seed", "0", "--max_minutes", "600"))],
        "1": [("qwen3-4b-b", "Qwen/Qwen3-4B", "hall",
               ("--arms", "s_dpo", "s_rl", "--bs", "6", "--seed", "0", "--max_minutes", "600"))],
    },
}""",
    "R13_q25_3b_s1": """{
    "h": {
        "0": [("qwen-3b-s1-a", "Qwen/Qwen2.5-3B-Instruct", "hall",
               ("--arms", "s_plain", "s_abs", "s_abs_cf", "--bs", "6", "--seed", "1", "--max_minutes", "600"))],
        "1": [("qwen-3b-s1-b", "Qwen/Qwen2.5-3B-Instruct", "hall",
               ("--arms", "s_dpo", "s_rl", "--bs", "6", "--seed", "1", "--max_minutes", "600"))],
    },
}""",
    # relaunch of the Qwen3-4B part after CUDA OOM in the probe / DPO of the first launch (fixed in hall.py / cfrl.py)
    "R13_q3_4b_fix": """{
    "h": {
        "0": [("qwen3-4b-fa", "Qwen/Qwen3-4B", "hall",
               ("--arms", "s_plain", "s_abs", "--bs", "6", "--seed", "0", "--max_minutes", "600"))],
        "1": [("qwen3-4b-fb", "Qwen/Qwen3-4B", "hall",
               ("--arms", "s_dpo", "s_rl", "--bs", "6", "--seed", "0", "--rl_p", "2", "--rl_mb", "1",
                "--rl_steps", "150", "--max_minutes", "600"))],
    },
}""",
    # RL arm only, after CUDA OOM in the first launch (GRPO now applies the LM head to completion positions only)
    "R13_rl_s0": """{
    "h": {"0": [("qwen-3b-rl-s0", "Qwen/Qwen2.5-3B-Instruct", "hall",
                 ("--arms", "s_rl", "--bs", "6", "--seed", "0", "--rl_p", "2", "--rl_mb", "1", "--rl_steps", "150",
                  "--max_minutes", "600"))]},
}""",
    "R13_rl_s1": """{
    "h": {"0": [("qwen-3b-rl-s1", "Qwen/Qwen2.5-3B-Instruct", "hall",
                 ("--arms", "s_rl", "--bs", "6", "--seed", "1", "--rl_p", "2", "--rl_mb", "1", "--rl_steps", "150",
                  "--max_minutes", "600"))]},
}""",
    "M_select_orig": """{
    "orig": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_musique",
               ("--task", "musique", "--n", "500", "--conditions", "orig", "--max_minutes", "480"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "causaldec_musique",
               ("--task", "musique", "--n", "500", "--conditions", "orig", "--bs", "6",
                "--max_minutes", "480"))],
    },
}""",
    "M_select_dist8": """{
    "dist8": {
        "0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "causaldec_musique",
               ("--task", "musique", "--n", "500", "--conditions", "dist8", "--max_minutes", "480"))],
        "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "causaldec_musique",
               ("--task", "musique", "--n", "500", "--conditions", "dist8", "--bs", "4",
                "--max_minutes", "480"))],
    },
}""",
    "M_select_7b": """{
    "7b": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "causaldec_musique",
                    ("--task", "musique", "--n", "300", "--conditions", "orig", "dist8",
                     "--device_map", "auto", "--bs", "4", "--max_minutes", "560"))]},
}""",
    "R14_score_a": """{
    "s": {"0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "compress",
                 ("--phase", "score", "--n", "200", "--k", "6", "--bs", "8"))],
          "1": [("qwen3-1.7b", "Qwen/Qwen3-1.7B", "compress",
                 ("--phase", "score", "--n", "200", "--k", "6", "--bs", "8", "--roll_tokens", "400"))]},
}""",
    "R14_score_b": """{
    "s": {"0": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "compress",
                 ("--phase", "score", "--n", "200", "--k", "6", "--bs", "6"))],
          "1": [("qwen3-4b", "Qwen/Qwen3-4B", "compress",
                 ("--phase", "score", "--n", "150", "--k", "6", "--bs", "4", "--roll_tokens", "400"))]},
}""",
    "R14_sft_a": """{
    "t": {"0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "compress",
                 ("--phase", "sft", "--n_train", "800", "--k", "4", "--bs", "8"))],
          "1": [("qwen3-1.7b", "Qwen/Qwen3-1.7B", "compress",
                 ("--phase", "sft", "--n_train", "800", "--k", "4", "--bs", "8", "--roll_tokens", "400"))]},
}""",
    "R14_sft_b": """{
    "t": {"0": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "compress",
                 ("--phase", "sft", "--n_train", "800", "--k", "4", "--bs", "6", "--mb", "2", "--accum", "8"))],
          "1": [("qwen-1.5b-s1", "Qwen/Qwen2.5-1.5B-Instruct", "compress",
                 ("--phase", "sft", "--n_train", "800", "--k", "4", "--bs", "8", "--seed", "1"))]},
}""",
    "R14b_score_q25": """{
    "s": {"0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "compress",
                 ("--phase", "score", "--n", "200", "--n_pool", "500", "--k", "6", "--bs", "8"))],
          "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "compress",
                 ("--phase", "score", "--n", "200", "--n_pool", "400", "--k", "6", "--bs", "6"))]},
}""",
    "R14b_sft_q25": """{
    "t": {"0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "compress",
                 ("--phase", "sft", "--n_train", "400", "--k", "4", "--bs", "8"))],
          "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "compress",
                 ("--phase", "sft", "--n_train", "400", "--k", "4", "--bs", "6", "--mb", "2", "--accum", "8"))]},
}""",
    "R14c_score_q25_7b": """{
    "s": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "compress",
                   ("--phase", "score", "--n", "100", "--n_pool", "200", "--k", "4", "--n_alt", "3",
                    "--bs", "4", "--device_map", "auto"))]},
}""",
    "R14c_score_q3_8b": """{
    "s": {"0,1": [("qwen3-8b", "Qwen/Qwen3-8B", "compress",
                   ("--phase", "score", "--n", "100", "--n_pool", "200", "--k", "4", "--n_alt", "3",
                    "--bs", "4", "--roll_tokens", "400", "--device_map", "auto"))]},
}""",
    "R14c_sft_q25_7b": """{
    "t": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "compress",
                   ("--phase", "sft", "--n_train", "300", "--n_eval", "300", "--k", "3", "--n_alt", "3",
                    "--bs", "4", "--mb", "1", "--accum", "16", "--device_map", "auto",
                    "--arms", "base", "full", "random", "yu", "loo_g"))]},
}""",
    "R15_blind_a": """{
    "audit": {"0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "blind",
                     ("--phase", "audit", "--n", "200", "--n_pool", "500", "--bs", "8")),
                    ("qwen3-1.7b", "Qwen/Qwen3-1.7B", "blind",
                     ("--phase", "audit", "--n", "200", "--n_pool", "400", "--bs", "8"))],
              "1": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "blind",
                     ("--phase", "audit", "--n", "200", "--n_pool", "400", "--bs", "6"))]},
    "sft": {"0": [("qwen-1.5b_sft", "Qwen/Qwen2.5-1.5B-Instruct", "blind",
                   ("--phase", "sft", "--n_train", "800", "--bs", "8"))],
            "1": [("qwen-3b_sft", "Qwen/Qwen2.5-3B-Instruct", "blind",
                   ("--phase", "sft", "--n_train", "800", "--bs", "6", "--mb", "2", "--accum", "8"))]},
}""",
    "R15_blind_b": """{
    "sft": {"0,1": [("qwen3-1.7b_sft", "Qwen/Qwen3-1.7B", "blind",
                     ("--phase", "sft", "--n_train", "800", "--bs", "8", "--mb", "2", "--accum", "8",
                      "--device_map", "auto"))]},
}""",
    "R15_blind_7b": """{
    "audit": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "blind",
                       ("--phase", "audit", "--n", "100", "--n_pool", "200", "--bs", "4",
                        "--device_map", "auto"))]},
}""",
    "R16_order_a": """{
    "o": {"0": [("qwen-1.5b_order", "Qwen/Qwen2.5-1.5B-Instruct", "blind",
                 ("--phase", "order", "--n_train", "800", "--bs", "8"))],
          "1": [("qwen3-1.7b_order", "Qwen/Qwen3-1.7B", "blind",
                 ("--phase", "order", "--n_train", "800", "--bs", "8"))]},
}""",
    "R16_order_b": """{
    "o": {"0": [("qwen-3b_order", "Qwen/Qwen2.5-3B-Instruct", "blind",
                 ("--phase", "order", "--n_train", "800", "--bs", "6", "--mb", "2", "--accum", "8"))]},
}""",
    "R16_order_7b": """{
    "o": {"0,1": [("qwen-7b_order", "Qwen/Qwen2.5-7B-Instruct", "blind",
                   ("--phase", "order", "--n_train", "300", "--n_eval", "300", "--bs", "4", "--mb", "1",
                    "--accum", "16", "--device_map", "auto"))]},
}""",
    "R17_compact_a": """{
    "c": {"0": [("qwen-1.5b_compact", "Qwen/Qwen2.5-1.5B-Instruct", "blind",
                 ("--phase", "compact", "--n_train", "800", "--bs", "8"))],
          "1": [("qwen3-1.7b_compact", "Qwen/Qwen3-1.7B", "blind",
                 ("--phase", "compact", "--n_train", "800", "--bs", "8"))]},
}""",
    "R17_compact_b": """{
    "c": {"0": [("qwen-3b_compact", "Qwen/Qwen2.5-3B-Instruct", "blind",
                 ("--phase", "compact", "--n_train", "800", "--bs", "6", "--mb", "2", "--accum", "8"))]},
}""",
    "R17_compact_7b": """{
    "c": {"0,1": [("qwen-7b_compact", "Qwen/Qwen2.5-7B-Instruct", "blind",
                   ("--phase", "compact", "--n_train", "300", "--n_eval", "300", "--bs", "4", "--mb", "1",
                    "--accum", "16", "--device_map", "auto"))]},
}""",
    "R18_scale_small": """{
    "s": {"0": [("q25-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", "scale", ("--n", "200", "--n_pool", "800", "--bs", "8")),
                ("q25-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "scale", ("--n", "200", "--n_pool", "500", "--bs", "8")),
                ("q25-3b", "Qwen/Qwen2.5-3B-Instruct", "scale", ("--n", "200", "--n_pool", "400", "--bs", "6"))],
          "1": [("q3-1.7b", "Qwen/Qwen3-1.7B", "scale", ("--n", "200", "--n_pool", "400", "--bs", "8")),
                ("q3-4b", "Qwen/Qwen3-4B", "scale", ("--n", "200", "--n_pool", "300", "--bs", "6"))]},
}""",
    "R18_scale_big": """{
    "s": {"0,1": [("q25-7b", "Qwen/Qwen2.5-7B-Instruct", "scale",
                   ("--n", "200", "--n_pool", "300", "--bs", "4", "--device_map", "auto")),
                  ("q25-14b-4bit", "Qwen/Qwen2.5-14B-Instruct", "scale",
                   ("--n", "200", "--n_pool", "300", "--bs", "4", "--load_in_4bit")),
                  ("q25-32b-4bit", "Qwen/Qwen2.5-32B-Instruct", "scale",
                   ("--n", "150", "--n_pool", "220", "--bs", "4", "--load_in_4bit"))]},
}""",
    "R18_hall_q25_7b": """{
    "h": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "hall",
                   ("--arms", "p_inst", "s_plain", "s_abs", "s_abs_cf", "--n_train", "1000", "--bs", "4",
                    "--mb", "1", "--accum", "16", "--device_map", "auto", "--probe", "0", "--seed", "0",
                    "--max_minutes", "520"))]},
}""",
    "R18_hall_q3_8b": """{
    "h": {"0,1": [("qwen3-8b", "Qwen/Qwen3-8B", "hall",
                   ("--arms", "p_inst", "s_plain", "s_abs", "s_abs_cf", "--n_train", "1000", "--bs", "4",
                    "--mb", "1", "--accum", "16", "--device_map", "auto", "--probe", "0", "--seed", "0",
                    "--max_minutes", "520"))]},
}""",
    "R19_compact2_a": """{
    "c": {"0": [("qwen-1.5b_compact2", "Qwen/Qwen2.5-1.5B-Instruct", "blind",
                 ("--phase", "compact2", "--n_train", "800", "--bs", "8"))],
          "1": [("qwen3-1.7b_compact2", "Qwen/Qwen3-1.7B", "blind",
                 ("--phase", "compact2", "--n_train", "800", "--bs", "8"))]},
}""",
    "R19_compact2_b": """{
    "c": {"0": [("qwen-3b_compact2", "Qwen/Qwen2.5-3B-Instruct", "blind",
                 ("--phase", "compact2", "--n_train", "800", "--bs", "6", "--mb", "2", "--accum", "8"))]},
}""",
    "R18b_scale_32b": """{
    "s": {"0,1": [("q25-32b-bnb4", "unsloth/Qwen2.5-32B-Instruct-bnb-4bit", "scale",
                   ("--n", "150", "--n_pool", "220", "--bs", "4", "--load_in_4bit"))]},
}""",
    "R20_stride_a": """{
    "t": {"0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "stride", ("--bs", "16"))],
          "1": [("qwen3-1.7b", "Qwen/Qwen3-1.7B", "stride", ("--bs", "16"))]},
}""",
    "R20_stride_b": """{
    "t": {"0": [("qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "stride", ("--bs", "12", "--mb", "4", "--accum", "4"))]},
}""",
    "R20_stride_7b": """{
    "t": {"0,1": [("qwen-7b", "Qwen/Qwen2.5-7B-Instruct", "stride",
                   ("--bs", "8", "--mb", "2", "--accum", "8", "--n_train", "2000", "--device_map", "auto"))]},
}""",
    "R21_stride_ext": """{
    "t": {"0": [("qwen3-1.7b-ext", "Qwen/Qwen3-1.7B", "stride", ("--bs", "16", "--strides", "5", "6", "8"))],
          "1": [("qwen3-4b", "Qwen/Qwen3-4B", "stride", ("--bs", "12", "--mb", "4", "--accum", "4",
                                                         "--strides", "1", "4", "6", "8", "12"))]},
}""",
    "R22_seeds": """{
    "t": {"0": [("qwen-1.5b_s1", "Qwen/Qwen2.5-1.5B-Instruct", "stride", ("--bs", "16", "--seed", "1", "--strides", "3", "4")),
                ("qwen-1.5b_s2", "Qwen/Qwen2.5-1.5B-Instruct", "stride", ("--bs", "16", "--seed", "2", "--strides", "3", "4"))],
          "1": [("qwen-3b_s1", "Qwen/Qwen2.5-3B-Instruct", "stride",
                 ("--bs", "12", "--mb", "4", "--accum", "4", "--seed", "1", "--strides", "3", "4")),
                ("qwen-3b_s2", "Qwen/Qwen2.5-3B-Instruct", "stride",
                 ("--bs", "12", "--mb", "4", "--accum", "4", "--seed", "2", "--strides", "3", "4"))]},
}""",
    "R22_sum_a": """{
    "t": {"0": [("sum_qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "stride",
                 ("--bs", "16", "--task", "sum", "--strides", "1", "2", "3", "4", "6", "12"))],
          "1": [("sum_qwen3-1.7b", "Qwen/Qwen3-1.7B", "stride",
                 ("--bs", "16", "--task", "sum", "--strides", "1", "2", "3", "4", "6", "12"))]},
}""",
    "R22_sum_b": """{
    "t": {"0": [("sum_qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "stride",
                 ("--bs", "12", "--mb", "4", "--accum", "4", "--task", "sum", "--strides", "1", "2", "3", "4", "6", "12"))]},
}""",
    "R23_cumsum_a": """{
    "t": {"0": [("cumsum_qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "stride",
                 ("--bs", "16", "--task", "cumsum", "--strides", "1", "2", "3", "4", "5", "6", "12"))],
          "1": [("cumsum_qwen3-1.7b", "Qwen/Qwen3-1.7B", "stride",
                 ("--bs", "16", "--task", "cumsum", "--strides", "1", "2", "3", "4", "5", "6", "12"))]},
}""",
    "R23_cumsum_b": """{
    "t": {"0": [("cumsum_qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "stride",
                 ("--bs", "12", "--mb", "4", "--accum", "4", "--task", "cumsum", "--strides", "1", "2", "3", "4", "5", "6", "12"))]},
}""",
    "R24_seeds_a": """{
    "t": {"0": [("qwen-3b_s3", "Qwen/Qwen2.5-3B-Instruct", "stride",
                 ("--bs", "12", "--mb", "4", "--accum", "4", "--seed", "3", "--strides", "4")),
                ("qwen-3b_s4", "Qwen/Qwen2.5-3B-Instruct", "stride",
                 ("--bs", "12", "--mb", "4", "--accum", "4", "--seed", "4", "--strides", "4"))],
          "1": [("qwen-1.5b_s3", "Qwen/Qwen2.5-1.5B-Instruct", "stride", ("--bs", "16", "--seed", "3", "--strides", "4")),
                ("qwen-1.5b_s4", "Qwen/Qwen2.5-1.5B-Instruct", "stride", ("--bs", "16", "--seed", "4", "--strides", "4"))]},
}""",
    "R24_seeds_7b": """{
    "t": {"0,1": [("qwen-7b_s1", "Qwen/Qwen2.5-7B-Instruct", "stride",
                   ("--bs", "8", "--mb", "2", "--accum", "8", "--n_train", "2000", "--device_map", "auto", "--seed", "1", "--strides", "4")),
                  ("qwen-7b_s2", "Qwen/Qwen2.5-7B-Instruct", "stride",
                   ("--bs", "8", "--mb", "2", "--accum", "8", "--n_train", "2000", "--device_map", "auto", "--seed", "2", "--strides", "4"))]},
}""",
    "R25_14b_s4": """{
    "t": {"0,1": [("q25-14b_s4", "Qwen/Qwen2.5-14B-Instruct", "stride",
                   ("--bs", "6", "--mb", "1", "--accum", "16", "--n_train", "2000", "--device_map", "auto",
                    "--load_in_4bit", "--no_merge", "--strides", "4"))]},
}""",
    "R25_14b_s6": """{
    "t": {"0,1": [("q25-14b_s6", "Qwen/Qwen2.5-14B-Instruct", "stride",
                   ("--bs", "6", "--mb", "1", "--accum", "16", "--n_train", "2000", "--device_map", "auto",
                    "--load_in_4bit", "--no_merge", "--strides", "6"))]},
}""",
    "R26_swap_a": """{
    "t": {"0": [("swap_qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "stride",
                 ("--bs", "16", "--task", "swap", "--strides", "1", "2", "3", "4", "12"))],
          "1": [("swap_qwen3-1.7b", "Qwen/Qwen3-1.7B", "stride",
                 ("--bs", "16", "--task", "swap", "--strides", "1", "2", "3", "4", "12"))]},
}""",
    "R26_swap_b": """{
    "t": {"0": [("swap_qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "stride",
                 ("--bs", "12", "--mb", "4", "--accum", "4", "--task", "swap", "--strides", "1", "2", "3", "4", "12"))]},
}""",
    "R27_14b_s5": """{
    "t": {"0,1": [("q25-14b_s5e3", "Qwen/Qwen2.5-14B-Instruct", "stride",
                   ("--bs", "6", "--mb", "1", "--accum", "16", "--n_train", "2000", "--epochs", "3", "--device_map", "auto",
                    "--load_in_4bit", "--no_merge", "--strides", "5"))]},
}""",
    "R27_14b_s6e3": """{
    "t": {"0,1": [("q25-14b_s6e3", "Qwen/Qwen2.5-14B-Instruct", "stride",
                   ("--bs", "6", "--mb", "1", "--accum", "16", "--n_train", "2000", "--epochs", "3", "--device_map", "auto",
                    "--load_in_4bit", "--no_merge", "--strides", "6"))]},
}""",
    "R28_swap2_a": """{
    "t": {"0": [("swap2_qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "stride",
                 ("--bs", "16", "--task", "swap", "--n_train", "9000", "--epochs", "3", "--max_new", "128", "--strides", "1", "2", "3"))],
          "1": [("swap2_qwen3-1.7b", "Qwen/Qwen3-1.7B", "stride",
                 ("--bs", "16", "--task", "swap", "--n_train", "9000", "--epochs", "3", "--max_new", "128", "--strides", "1", "2", "3"))]},
}""",
    "R28_swap2_b": """{
    "t": {"0": [("swap2_qwen-3b", "Qwen/Qwen2.5-3B-Instruct", "stride",
                 ("--bs", "12", "--mb", "4", "--accum", "4", "--task", "swap", "--n_train", "9000", "--epochs", "3", "--max_new", "128",
                  "--strides", "1", "2", "3"))]},
}""",
    "R29_ptr_a": """{
    "t": {"0": [("ptr9k_qwen-1.5b_s4", "Qwen/Qwen2.5-1.5B-Instruct", "stride", ("--bs", "16", "--n_train", "9000", "--epochs", "3", "--strides", "4")),
                ("ptr9k_qwen-1.5b_s8", "Qwen/Qwen2.5-1.5B-Instruct", "stride", ("--bs", "16", "--n_train", "9000", "--epochs", "3", "--strides", "8"))],
          "1": [("ptr9k_qwen-1.5b_s6", "Qwen/Qwen2.5-1.5B-Instruct", "stride", ("--bs", "16", "--n_train", "9000", "--epochs", "3", "--strides", "6"))]},
}""",
    "R29_ptr_b": """{
    "t": {"0": [("ptr9k_qwen-3b_s4", "Qwen/Qwen2.5-3B-Instruct", "stride", ("--bs", "12", "--mb", "4", "--accum", "4", "--n_train", "9000", "--epochs", "3", "--strides", "4"))],
          "1": [("ptr9k_qwen-3b_s6", "Qwen/Qwen2.5-3B-Instruct", "stride", ("--bs", "12", "--mb", "4", "--accum", "4", "--n_train", "9000", "--epochs", "3", "--strides", "6"))]},
}""",
    "R29_ptr_c": """{
    "t": {"0": [("ptr9k_qwen3-1.7b_s5", "Qwen/Qwen3-1.7B", "stride", ("--bs", "16", "--n_train", "9000", "--epochs", "3", "--strides", "5"))],
          "1": [("ptr9k_qwen3-1.7b_s6", "Qwen/Qwen3-1.7B", "stride", ("--bs", "16", "--n_train", "9000", "--epochs", "3", "--strides", "6"))]},
}""",
    "R30_ptr_c": """{
    "t": {"0": [("ptr9k_qwen3-1.7b_s8", "Qwen/Qwen3-1.7B", "stride", ("--bs", "16", "--n_train", "9000", "--epochs", "3", "--strides", "8"))],
          "1": [("ptr9k_qwen3-1.7b_s12", "Qwen/Qwen3-1.7B", "stride", ("--bs", "16", "--n_train", "9000", "--epochs", "3", "--strides", "12"))]},
}""",
    "R30_ptr_b": """{
    "t": {"0": [("ptr9k_qwen-3b_s8", "Qwen/Qwen2.5-3B-Instruct", "stride", ("--bs", "12", "--mb", "4", "--accum", "4", "--n_train", "9000", "--epochs", "3", "--strides", "8"))],
          "1": [("ptr9k_qwen-3b_s12", "Qwen/Qwen2.5-3B-Instruct", "stride", ("--bs", "12", "--mb", "4", "--accum", "4", "--n_train", "9000", "--epochs", "3", "--strides", "12"))]},
}""",
    "R31_ptr_a": """{
    "t": {"0": [("ptr27k_qwen-1.5b_s6", "Qwen/Qwen2.5-1.5B-Instruct", "stride",
                 ("--bs", "16", "--n_train", "27000", "--epochs", "3", "--strides", "6"))]},
}""",
    "R31_ptr_b": """{
    "t": {"0": [("ptr27k_qwen3-1.7b_s8", "Qwen/Qwen3-1.7B", "stride",
                 ("--bs", "16", "--n_train", "27000", "--epochs", "3", "--strides", "8"))]},
}""",
    "R32_gsm_big": """{
    "t": {"0": [("qwen-1.5b_big", "Qwen/Qwen2.5-1.5B-Instruct", "blind",
                 ("--phase", "compact", "--n_train", "2400", "--epochs", "3", "--bs", "8", "--arms", "full", "compact", "random40"))],
          "1": [("qwen3-1.7b_big", "Qwen/Qwen3-1.7B", "blind",
                 ("--phase", "compact", "--n_train", "2400", "--epochs", "3", "--bs", "8", "--arms", "full", "compact", "random40"))]},
}""",
    # round 33 (see REVIEW.md, pre-registered): training-free recheck cue against copying a wrong stated result
    "R33_wait": """{
    "w": {"0": [("q25-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", "waitfix", ("--n", "200", "--n_pool", "800", "--bs", "8")),
                ("q25-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "waitfix", ("--n", "200", "--n_pool", "500", "--bs", "8")),
                ("q25-3b", "Qwen/Qwen2.5-3B-Instruct", "waitfix", ("--n", "200", "--n_pool", "400", "--bs", "6"))],
          "1": [("q3-1.7b", "Qwen/Qwen3-1.7B", "waitfix", ("--n", "200", "--n_pool", "400", "--bs", "8")),
                ("q3-4b", "Qwen/Qwen3-4B", "waitfix", ("--n", "200", "--n_pool", "300", "--bs", "6"))]},
    "w7": {"0,1": [("q25-7b", "Qwen/Qwen2.5-7B-Instruct", "waitfix",
                    ("--n", "150", "--n_pool", "300", "--bs", "4", "--device_map", "auto"))]},
}""",
    # round 34 (see REVIEW.md, pre-registered): SFT loss weighted by a structural load-bearing label
    "R34_loadw": """{
    "l": {"0": [("qwen-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "loadweight", ("--n_train", "1000", "--bs", "8"))],
          "1": [("qwen3-1.7b", "Qwen/Qwen3-1.7B", "loadweight", ("--n_train", "1000", "--bs", "8"))]},
}""",
    # round 35 (see REVIEW.md, pre-registered): interventions on the source text as a check of fact extraction
    "R35_intercheck": """{
    "i": {"0": [("q25-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "intercheck", ("--n_per_k", "60", "--bs", "8")),
                ("q25-3b", "Qwen/Qwen2.5-3B-Instruct", "intercheck", ("--n_per_k", "60", "--bs", "6"))],
          "1": [("q3-1.7b", "Qwen/Qwen3-1.7B", "intercheck", ("--n_per_k", "60", "--bs", "8")),
                ("q3-4b", "Qwen/Qwen3-4B", "intercheck", ("--n_per_k", "60", "--bs", "6"))]},
    "i7": {"0,1": [("q25-7b", "Qwen/Qwen2.5-7B-Instruct", "intercheck",
                    ("--n_per_k", "60", "--bs", "4", "--device_map", "auto"))]},
}""",
    # round 36 (see REVIEW.md, pre-registered): distil the recompute cue into the default behaviour
    "R36_cued_a": """{
    "d": {"0": [("q25-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "cuedistill", ("--n_train", "1000", "--bs", "8"))],
          "1": [("q3-1.7b", "Qwen/Qwen3-1.7B", "cuedistill", ("--n_train", "1000", "--bs", "8"))]},
}""",
    "R36_cued_b": """{
    "d": {"0": [("q25-3b", "Qwen/Qwen2.5-3B-Instruct", "cuedistill", ("--n_train", "1000", "--bs", "6"))],
          "1": [("q3-4b", "Qwen/Qwen3-4B", "cuedistill", ("--n_train", "1000", "--bs", "6"))]},
}""",
    # round 37 (see REVIEW.md, pre-registered): recompute only after a corrupted chain (conditional trigger)
    "R37_cond_a": """{
    "c": {"0": [("q25-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "cuedistill", ("--n_train", "1000", "--bs", "8", "--arms", "base", "cond_mix"))],
          "1": [("q3-1.7b", "Qwen/Qwen3-1.7B", "cuedistill", ("--n_train", "1000", "--bs", "8", "--arms", "base", "cond_mix"))]},
}""",
    "R37_cond_b": """{
    "c": {"0": [("q25-3b", "Qwen/Qwen2.5-3B-Instruct", "cuedistill", ("--n_train", "1000", "--bs", "6", "--arms", "base", "cond_mix"))],
          "1": [("q3-4b", "Qwen/Qwen3-4B", "cuedistill", ("--n_train", "1000", "--bs", "6", "--arms", "base", "cond_mix"))]},
}""",
    # round 38: replicate of Round 37 with a second seed, plus the model's own wrong chains (see REVIEW.md)
    "R38_cond_s1": """{
    "c": {"0": [("q25-1.5b_s1", "Qwen/Qwen2.5-1.5B-Instruct", "cuedistill", ("--n_train", "1000", "--bs", "8", "--arms", "base", "cond_mix", "--seed", "1"))],
          "1": [("q3-1.7b_s1", "Qwen/Qwen3-1.7B", "cuedistill", ("--n_train", "1000", "--bs", "8", "--arms", "base", "cond_mix", "--seed", "1"))]},
}""",
    # round 39: Qwen2.5-3B and Qwen3-4B of Round 37 again, with the natural-error evaluation; Qwen3-4B with a smaller micro-batch (OOM before)
    "R39_cond_c": """{
    "c": {"0": [("q25-3b_n", "Qwen/Qwen2.5-3B-Instruct", "cuedistill", ("--n_train", "1000", "--bs", "6", "--arms", "base", "cond_mix"))],
          "1": [("q3-4b_n", "Qwen/Qwen3-4B", "cuedistill", ("--n_train", "1000", "--bs", "4", "--mb", "2", "--accum", "8", "--arms", "base", "cond_mix"))]},
}""",
    # round 40 (see REVIEW.md, pre-registered): train the trigger on the model's OWN wrong chains
    "R40_nat_a": """{
    "n": {"0": [("q25-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "cuedistill", ("--n_train", "1000", "--n_nat", "1500", "--bs", "8", "--arms", "base", "nat_cond", "nat_mix"))],
          "1": [("q3-1.7b", "Qwen/Qwen3-1.7B", "cuedistill", ("--n_train", "1000", "--n_nat", "1500", "--bs", "8", "--arms", "base", "nat_cond", "nat_mix"))]},
}""",
    "R40_nat_b": """{
    "n": {"0": [("q25-3b", "Qwen/Qwen2.5-3B-Instruct", "cuedistill", ("--n_train", "1000", "--n_nat", "1500", "--bs", "6", "--arms", "base", "nat_cond", "nat_mix"))],
          "1": [("q3-4b", "Qwen/Qwen3-4B", "cuedistill", ("--n_train", "1000", "--n_nat", "1500", "--bs", "4", "--mb", "2", "--accum", "8", "--arms", "base", "nat_cond", "nat_mix"))]},
}""",
    # round 41 (see REVIEW.md, pre-registered): an external rule table as a step verifier of the model's own mistakes
    "R41_rule_a": """{
    "r": {"0": [("q25-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "ruleverify", ("--n_train", "2000", "--bs", "8"))],
          "1": [("q3-1.7b", "Qwen/Qwen3-1.7B", "ruleverify", ("--n_train", "2000", "--bs", "8"))]},
}""",
    "R41_rule_b": """{
    "r": {"0": [("q25-3b", "Qwen/Qwen2.5-3B-Instruct", "ruleverify", ("--n_train", "2000", "--bs", "6"))],
          "1": [("q3-4b", "Qwen/Qwen3-4B", "ruleverify", ("--n_train", "2000", "--bs", "6"))]},
}""",
    # round 42 (see REVIEW.md, pre-registered): second seed for the recheck cue (Round 33) and the cue distillation (Round 36)
    "R42_wait_s1": """{
    "w": {"0": [("q25-0.5b_s1", "Qwen/Qwen2.5-0.5B-Instruct", "waitfix", ("--n", "200", "--n_pool", "800", "--bs", "8", "--seed", "1")),
                ("q25-1.5b_s1", "Qwen/Qwen2.5-1.5B-Instruct", "waitfix", ("--n", "200", "--n_pool", "500", "--bs", "8", "--seed", "1")),
                ("q25-3b_s1", "Qwen/Qwen2.5-3B-Instruct", "waitfix", ("--n", "200", "--n_pool", "400", "--bs", "6", "--seed", "1"))],
          "1": [("q3-1.7b_s1", "Qwen/Qwen3-1.7B", "waitfix", ("--n", "200", "--n_pool", "400", "--bs", "8", "--seed", "1")),
                ("q3-4b_s1", "Qwen/Qwen3-4B", "waitfix", ("--n", "200", "--n_pool", "300", "--bs", "6", "--seed", "1"))]},
    "w7": {"0,1": [("q25-7b_s1", "Qwen/Qwen2.5-7B-Instruct", "waitfix",
                    ("--n", "150", "--n_pool", "300", "--bs", "4", "--device_map", "auto", "--seed", "1"))]},
}""",
    "R42_cued_s1": """{
    "d": {"0": [("q25-3b_s1", "Qwen/Qwen2.5-3B-Instruct", "cuedistill", ("--n_train", "1000", "--bs", "6", "--arms", "base", "base_cue", "dist_mix", "--seed", "1"))],
          "1": [("q3-1.7b_s1", "Qwen/Qwen3-1.7B", "cuedistill", ("--n_train", "1000", "--bs", "8", "--arms", "base", "base_cue", "dist_mix", "--seed", "1"))]},
}""",
    # round 43 (see REVIEW.md, pre-registered): does the model propagate an intervention on its own reasoning state?
    "R43_prop_a": """{
    "p": {"0": [("q25-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "propagate", ("--bs", "16"))],
          "1": [("q3-1.7b", "Qwen/Qwen3-1.7B", "propagate", ("--bs", "16"))]},
}""",
    "R43_prop_b": """{
    "p": {"0": [("q25-3b", "Qwen/Qwen2.5-3B-Instruct", "propagate", ("--bs", "12", "--mb", "4", "--accum", "4"))],
          "1": [("q3-4b", "Qwen/Qwen3-4B", "propagate", ("--bs", "12", "--mb", "4", "--accum", "4"))]},
}""",
    # round 41, second version: the step-wise decoding of the first version was broken (stop string matched the prompt tail)
    "R41b_rule_a": """{
    "r": {"0": [("q25-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "ruleverify", ("--n_train", "2000", "--bs", "8"))],
          "1": [("q3-1.7b", "Qwen/Qwen3-1.7B", "ruleverify", ("--n_train", "2000", "--bs", "8"))]},
}""",
    "R41b_rule_b": """{
    "r": {"0": [("q25-3b", "Qwen/Qwen2.5-3B-Instruct", "ruleverify", ("--n_train", "2000", "--bs", "6"))],
          "1": [("q3-4b", "Qwen/Qwen3-4B", "ruleverify", ("--n_train", "2000", "--bs", "6"))]},
}""",
    # round 44 (see REVIEW.md, pre-registered): propagation of do-interventions on GSM8K chains, exact implied answers
    "R44_gsmprop_a": """{
    "g": {"0": [("q25-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "gsmprop", ("--bs", "8"))],
          "1": [("q3-1.7b", "Qwen/Qwen3-1.7B", "gsmprop", ("--bs", "8"))]},
}""",
    "R44_gsmprop_b": """{
    "g": {"0": [("q25-3b", "Qwen/Qwen2.5-3B-Instruct", "gsmprop", ("--bs", "6"))],
          "1": [("q3-4b", "Qwen/Qwen3-4B", "gsmprop", ("--bs", "6", "--mb", "2", "--accum", "8"))]},
}""",
    # round 45 (see REVIEW.md, pre-registered): consistent interventions (an operand and the result changed together)
    "R45_gsmprop2_a": """{
    "g": {"0": [("q25-1.5b_op", "Qwen/Qwen2.5-1.5B-Instruct", "gsmprop", ("--bs", "8", "--mode", "operand", "--arms", "base", "base_cue"))],
          "1": [("q3-1.7b_op", "Qwen/Qwen3-1.7B", "gsmprop", ("--bs", "8", "--mode", "operand", "--arms", "base", "base_cue"))]},
}""",
    "R45_gsmprop2_b": """{
    "g": {"0": [("q25-3b_op", "Qwen/Qwen2.5-3B-Instruct", "gsmprop", ("--bs", "6", "--mode", "operand", "--arms", "base", "base_cue"))],
          "1": [("q3-4b_op", "Qwen/Qwen3-4B", "gsmprop", ("--bs", "6", "--mode", "operand", "--arms", "base", "base_cue"))]},
}""",
    # round 46 (see REVIEW.md, pre-registered): second seed for the GSM8K propagation (Round 44) and the 7B model
    "R46_gsmseed": """{
    "g": {"0": [("q25-1.5b_s1", "Qwen/Qwen2.5-1.5B-Instruct", "gsmprop", ("--bs", "8", "--seed", "1", "--arms", "base", "base_cue")),
                ("q25-3b_s1", "Qwen/Qwen2.5-3B-Instruct", "gsmprop", ("--bs", "6", "--seed", "1", "--arms", "base", "base_cue"))],
          "1": [("q3-1.7b_s1", "Qwen/Qwen3-1.7B", "gsmprop", ("--bs", "8", "--seed", "1", "--arms", "base", "base_cue")),
                ("q3-4b_s1", "Qwen/Qwen3-4B", "gsmprop", ("--bs", "6", "--seed", "1", "--arms", "base", "base_cue"))]},
}""",
    "R46_gsm7b": """{
    "g": {"0,1": [("q25-7b", "Qwen/Qwen2.5-7B-Instruct", "gsmprop", ("--bs", "4", "--device_map", "auto", "--arms", "base", "base_cue")),
                  ("q25-7b_op", "Qwen/Qwen2.5-7B-Instruct", "gsmprop", ("--bs", "4", "--device_map", "auto", "--mode", "operand", "--arms", "base", "base_cue"))]},
}""",
    # round 47 (see REVIEW.md, pre-registered): the GSM8K propagation in two other model families
    "R47_family": """{
    "f": {"0": [("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "gsmprop", ("--bs", "8", "--n_pool", "900", "--arms", "base", "base_cue"))],
          "1": [("phi35-mini", "microsoft/Phi-3.5-mini-instruct", "gsmprop", ("--bs", "6", "--n_pool", "700", "--arms", "base", "base_cue"))]},
}""",
    # round 48 (see REVIEW.md, pre-registered): the GSM8K propagation at 14B (4-bit)
    "R48_gsm14b": """{
    "g": {"0,1": [("q25-14b", "Qwen/Qwen2.5-14B-Instruct", "gsmprop",
                   ("--bs", "4", "--device_map", "auto", "--load_in_4bit", "--n_pool", "500", "--arms", "base", "base_cue"))]},
}""",
    # round 49 (see REVIEW.md, pre-registered): second seed for the consistent interventions (Round 45)
    "R49_op_s1": """{
    "g": {"0": [("q25-1.5b_op_s1", "Qwen/Qwen2.5-1.5B-Instruct", "gsmprop", ("--bs", "8", "--seed", "1", "--mode", "operand", "--arms", "base", "base_cue")),
                ("q25-3b_op_s1", "Qwen/Qwen2.5-3B-Instruct", "gsmprop", ("--bs", "6", "--seed", "1", "--mode", "operand", "--arms", "base", "base_cue"))],
          "1": [("q3-1.7b_op_s1", "Qwen/Qwen3-1.7B", "gsmprop", ("--bs", "8", "--seed", "1", "--mode", "operand", "--arms", "base", "base_cue")),
                ("q3-4b_op_s1", "Qwen/Qwen3-4B", "gsmprop", ("--bs", "6", "--seed", "1", "--mode", "operand", "--arms", "base", "base_cue"))]},
}""",
    # round 50 (see REVIEW.md, pre-registered): detection of the intervened step
    "R50_detect_a": """{
    "g": {"0": [("q25-1.5b_det", "Qwen/Qwen2.5-1.5B-Instruct", "gsmprop", ("--bs", "8", "--arms", "check", "base", "base_recompute", "base_cue")),
                ("q25-3b_det", "Qwen/Qwen2.5-3B-Instruct", "gsmprop", ("--bs", "6", "--arms", "check", "base", "base_recompute", "base_cue")),
                ("q25-1.5b_detop", "Qwen/Qwen2.5-1.5B-Instruct", "gsmprop", ("--bs", "8", "--mode", "operand", "--arms", "check")),
                ("q25-3b_detop", "Qwen/Qwen2.5-3B-Instruct", "gsmprop", ("--bs", "6", "--mode", "operand", "--arms", "check"))],
          "1": [("q3-1.7b_det", "Qwen/Qwen3-1.7B", "gsmprop", ("--bs", "8", "--arms", "check", "base", "base_recompute", "base_cue")),
                ("q3-4b_det", "Qwen/Qwen3-4B", "gsmprop", ("--bs", "6", "--arms", "check", "base", "base_recompute", "base_cue")),
                ("q3-1.7b_detop", "Qwen/Qwen3-1.7B", "gsmprop", ("--bs", "8", "--mode", "operand", "--arms", "check")),
                ("q3-4b_detop", "Qwen/Qwen3-4B", "gsmprop", ("--bs", "6", "--mode", "operand", "--arms", "check"))]},
}""",
    "R50_detect_b": """{
    "g": {"0,1": [("q25-7b_det", "Qwen/Qwen2.5-7B-Instruct", "gsmprop", ("--bs", "4", "--device_map", "auto", "--arms", "check", "base_cue")),
                  ("q25-7b_detop", "Qwen/Qwen2.5-7B-Instruct", "gsmprop", ("--bs", "4", "--device_map", "auto", "--mode", "operand", "--arms", "check")),
                  ("q25-7b-4bit", "Qwen/Qwen2.5-7B-Instruct", "gsmprop", ("--bs", "4", "--device_map", "auto", "--load_in_4bit", "--n_pool", "500", "--arms", "base", "base_cue"))]},
}""",
    # round 52 (see REVIEW.md, pre-registered): hidden-state detector of a wrong step, trained on do-interventions
    "R52_probe_a": """{
    "g": {"0,1": [("q3-8b", "Qwen/Qwen3-8B", "probedetect", ("--bs", "4", "--fbs", "4", "--device_map", "auto", "--n_train_q", "400", "--max_hours", "6"))]},
}""",
    "R52_probe_b": """{
    "g": {"0,1": [("q25-14b", "Qwen/Qwen2.5-14B-Instruct", "probedetect",
                   ("--bs", "4", "--fbs", "2", "--device_map", "auto", "--load_in_4bit", "--n_train_q", "400", "--max_hours", "9"))]},
}""",
    "R52_probe_c": """{
    "g": {"0,1": [("nemo-12b", "mistralai/Mistral-Nemo-Instruct-2407", "probedetect",
                   ("--bs", "4", "--fbs", "2", "--device_map", "auto", "--load_in_4bit", "--n_train_q", "400", "--max_hours", "9"))]},
}""",
    # round 53 (see REVIEW.md, pre-registered): confidence- and probe-weighted voting over sampled chains
    "R53_vote_a": """{
    "g": {"0,1": [("q3-8b", "Qwen/Qwen3-8B", "vote", ("--bs", "4", "--fbs", "2", "--device_map", "auto",
                   "--n_train_q", "300", "--per_type", "134", "--N", "4"))]},
}""",
    "R53_vote_b": """{
    "g": {"0,1": [("q25-14b", "Qwen/Qwen2.5-14B-Instruct", "vote", ("--bs", "2", "--fbs", "1", "--device_map", "auto", "--load_in_4bit",
                   "--n_train_q", "200", "--per_type", "84", "--N", "4"))]},
}""",
    # round 54 (see REVIEW.md, pre-registered): the LLM translates, a general causal engine reasons (CLadder)
    "R54_cladder_a": """{
    "g": {"0,1": [("q3-8b", "Qwen/Qwen3-8B", "cladder", ("--bs", "4", "--device_map", "auto", "--n_eval", "300"))]},
}""",
    # round 55 (see REVIEW.md, pre-registered): fair test of Round 54
    "R55_cladder_v2": """{
    "g": {"0,1": [("q3-8b_v2", "Qwen/Qwen3-8B", "cladder", ("--bs", "4", "--device_map", "auto", "--n_eval", "300", "--v2", "--plain_tokens", "1500"))]},
}""",
    # round 56 (see REVIEW.md, pre-registered): query type and direction as separate classifications
    "R56_cls": """{
    "g": {"0,1": [("q3-8b_cls", "Qwen/Qwen3-8B", "clsq", ("--bs", "4", "--device_map", "auto", "--think_tokens", "1200"))]},
}""",
    # round 60a (see REVIEW.md, pre-registered): propagation at large scale
    "R60a_q3_8b": """{
    "g": {"0,1": [("q3-8b", "Qwen/Qwen3-8B", "gsmprop", ("--bs", "4", "--device_map", "auto", "--n_pool", "500", "--arms", "base", "base_cue"))]},
}""",
    "R60a_q25_14b": """{
    "g": {"0,1": [("q25-14b_op", "Qwen/Qwen2.5-14B-Instruct", "gsmprop", ("--bs", "4", "--device_map", "auto", "--load_in_4bit", "--n_pool", "500", "--mode", "operand", "--arms", "base", "base_cue")),
                  ("q25-14b_s1", "Qwen/Qwen2.5-14B-Instruct", "gsmprop", ("--bs", "4", "--device_map", "auto", "--load_in_4bit", "--n_pool", "500", "--seed", "1", "--arms", "base", "base_cue"))]},
}""",
    # round 59 (docs/prereg/R59_C.md, REVIEW.md): generate once, subsample later, label-free selection (14B first)
    "R59_C_q14_a": """{
    "g": {"0": [("q25-14b_s0", "Qwen/Qwen2.5-14B-Instruct", "selvote", ("--load_in_4bit", "--device_map", "cuda:0", "--n_problems", "680", "--n_shards", "4", "--shard", "0", "--fbs", "4", "--max_hours", "8.3"))],
          "1": [("q25-14b_s1", "Qwen/Qwen2.5-14B-Instruct", "selvote", ("--load_in_4bit", "--device_map", "cuda:0", "--n_problems", "680", "--n_shards", "4", "--shard", "1", "--fbs", "4", "--max_hours", "8.3"))]},
}""",
    "R59_C_q14_b": """{
    "g": {"0": [("q25-14b_s2", "Qwen/Qwen2.5-14B-Instruct", "selvote", ("--load_in_4bit", "--device_map", "cuda:0", "--n_problems", "680", "--n_shards", "4", "--shard", "2", "--fbs", "4", "--max_hours", "8.3"))],
          "1": [("q25-14b_s3", "Qwen/Qwen2.5-14B-Instruct", "selvote", ("--load_in_4bit", "--device_map", "cuda:0", "--n_problems", "680", "--n_shards", "4", "--shard", "3", "--fbs", "4", "--max_hours", "8.3"))]},
}""",

    # round 57 (docs/prereg/R57_A.md; freeze after the Round 56 verdict): thinking translator at 14B against a thinking plain baseline
    "R57_cl3_q14": """{
    "g": {"0": [("q3-14b_plain", "Qwen/Qwen3-14B", "cl3", ("--bs", "4", "--load_in_4bit", "--arms", "plain_think", "--plain_tokens", "2048", "--deadline_min", "600"))],
          "1": [("q3-14b_pipe", "Qwen/Qwen3-14B", "cl3", ("--bs", "4", "--load_in_4bit", "--arms", "pipeline", "--think_tokens", "1000", "--trans_tokens", "700", "--deadline_min", "600"))]},
}""",
    "R57_cl3_q8plain": """{
    "g": {"0,1": [("q3-8b_plain", "Qwen/Qwen3-8B", "cl3", ("--bs", "4", "--device_map", "auto", "--arms", "plain_think", "--plain_tokens", "2048", "--deadline_min", "600"))]},
}""",
    # round 58 (see docs/prereg/R58_B.md, draft): self-training of Qwen3-8B on its own chains
    "R58_data_a": """{
    "g": {"0": [("q3-8b_data0", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "sample", "--shard", "0", "--n_shards", "2",
                 "--n_train_q", "1600", "--K1", "2", "--K2", "6", "--temp", "0.8", "--bs", "8", "--max_hours", "6"))],
          "1": [("q3-8b_data1", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "sample", "--shard", "1", "--n_shards", "2",
                 "--n_train_q", "1600", "--K1", "2", "--K2", "6", "--temp", "0.8", "--bs", "8", "--max_hours", "6"))]},
}""",
    "R58_data_b": """{
    "g": {"0": [("q3-8b_base0", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "propjobs", "eval", "prop", "--tag", "base",
                 "--shard", "0", "--n_shards", "2", "--n_pool", "600", "--per_type", "500", "--bs", "8", "--eval_hours", "4.5", "--max_hours", "6"))],
          "1": [("q3-8b_base1", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "propjobs", "eval", "prop", "--tag", "base",
                 "--shard", "1", "--n_shards", "2", "--n_pool", "600", "--per_type", "500", "--bs", "8", "--eval_hours", "4.5", "--max_hours", "6"))]},
}""",
    "R58_rft": """{
    "train": {"0": [("q3-8b_rft", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "train", "--arm", "dpo", "--beta", "0",
                     "--train_glob", "/kaggle/input/**/selftrain_q3-8b_data*/train_chains.jsonl", "--max_hours", "3.0"))],
              "1": [("q3-8b_rft_chk", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "--tag", "base_recheck",
                     "--shard", "0", "--n_shards", "2", "--per_type", "500", "--eval_limit", "96", "--bs", "8"))]},
    "eval": {"0": [("q3-8b_rft_e0", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "prop", "--tag", "rft",
                    "--adapter", "/kaggle/working/results/selftrain_q3-8b_rft/adapter",
                    "--jobs_glob", "/kaggle/input/**/selftrain_q3-8b_base*/jobs_shard{shard}.json",
                    "--shard", "0", "--n_shards", "2", "--per_type", "500", "--bs", "8", "--eval_hours", "3.5", "--max_hours", "5.0"))],
             "1": [("q3-8b_rft_e1", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "prop", "--tag", "rft",
                    "--adapter", "/kaggle/working/results/selftrain_q3-8b_rft/adapter",
                    "--jobs_glob", "/kaggle/input/**/selftrain_q3-8b_base*/jobs_shard{shard}.json",
                    "--shard", "1", "--n_shards", "2", "--per_type", "500", "--bs", "8", "--eval_hours", "3.5", "--max_hours", "5.0"))]},
}""",
    "R58_dpo": """{
    "train": {"0": [("q3-8b_dpo", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "train", "--arm", "dpo",
                     "--train_glob", "/kaggle/input/**/selftrain_q3-8b_data*/train_chains.jsonl", "--max_hours", "3.0"))],
              "1": [("q3-8b_dpo_chk", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "--tag", "base_recheck",
                     "--shard", "0", "--n_shards", "2", "--per_type", "500", "--eval_limit", "96", "--bs", "8"))]},
    "eval": {"0": [("q3-8b_dpo_e0", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "prop", "--tag", "dpo",
                    "--adapter", "/kaggle/working/results/selftrain_q3-8b_dpo/adapter",
                    "--jobs_glob", "/kaggle/input/**/selftrain_q3-8b_base*/jobs_shard{shard}.json",
                    "--shard", "0", "--n_shards", "2", "--per_type", "500", "--bs", "8", "--eval_hours", "3.5", "--max_hours", "5.0"))],
             "1": [("q3-8b_dpo_e1", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "prop", "--tag", "dpo",
                    "--adapter", "/kaggle/working/results/selftrain_q3-8b_dpo/adapter",
                    "--jobs_glob", "/kaggle/input/**/selftrain_q3-8b_base*/jobs_shard{shard}.json",
                    "--shard", "1", "--n_shards", "2", "--per_type", "500", "--bs", "8", "--eval_hours", "3.5", "--max_hours", "5.0"))]},
}""",
    # round 58 replication (REVIEW.md, H-B6): dpo arm with training seed 1
    "R58_dpo_s1": """{
    "train": {"0": [("q3-8b_dpo_s1", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "train", "--arm", "dpo", "--seed", "1",
                     "--train_glob", "/kaggle/input/**/selftrain_q3-8b_data*/train_chains.jsonl", "--max_hours", "3.0"))],
              "1": [("q3-8b_dpo_s1_chk", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "--tag", "base_recheck",
                     "--shard", "0", "--n_shards", "2", "--per_type", "500", "--eval_limit", "96", "--bs", "8"))]},
    "eval": {"0": [("q3-8b_dpo_s1_e0", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "prop", "--tag", "dpo_s1",
                    "--adapter", "/kaggle/working/results/selftrain_q3-8b_dpo_s1/adapter",
                    "--jobs_glob", "/kaggle/input/**/selftrain_q3-8b_base*/jobs_shard{shard}.json",
                    "--shard", "0", "--n_shards", "2", "--per_type", "500", "--bs", "8", "--eval_hours", "3.5", "--max_hours", "5.0"))],
             "1": [("q3-8b_dpo_s1_e1", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "prop", "--tag", "dpo_s1",
                    "--adapter", "/kaggle/working/results/selftrain_q3-8b_dpo_s1/adapter",
                    "--jobs_glob", "/kaggle/input/**/selftrain_q3-8b_base*/jobs_shard{shard}.json",
                    "--shard", "1", "--n_shards", "2", "--per_type", "500", "--bs", "8", "--eval_hours", "3.5", "--max_hours", "5.0"))]},
}""",
    # round 58 replication (REVIEW.md, H-B6): dpo arm with training seed 2
    "R58_dpo_s2": """{
    "train": {"0": [("q3-8b_dpo_s2", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "train", "--arm", "dpo", "--seed", "2",
                     "--train_glob", "/kaggle/input/**/selftrain_q3-8b_data*/train_chains.jsonl", "--max_hours", "3.0"))],
              "1": [("q3-8b_dpo_s2_chk", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "--tag", "base_recheck",
                     "--shard", "0", "--n_shards", "2", "--per_type", "500", "--eval_limit", "96", "--bs", "8"))]},
    "eval": {"0": [("q3-8b_dpo_s2_e0", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "prop", "--tag", "dpo_s2",
                    "--adapter", "/kaggle/working/results/selftrain_q3-8b_dpo_s2/adapter",
                    "--jobs_glob", "/kaggle/input/**/selftrain_q3-8b_base*/jobs_shard{shard}.json",
                    "--shard", "0", "--n_shards", "2", "--per_type", "500", "--bs", "8", "--eval_hours", "3.5", "--max_hours", "5.0"))],
             "1": [("q3-8b_dpo_s2_e1", "Qwen/Qwen3-8B", "selftrain", ("--load_in_4bit", "--stages", "eval", "prop", "--tag", "dpo_s2",
                    "--adapter", "/kaggle/working/results/selftrain_q3-8b_dpo_s2/adapter",
                    "--jobs_glob", "/kaggle/input/**/selftrain_q3-8b_base*/jobs_shard{shard}.json",
                    "--shard", "1", "--n_shards", "2", "--per_type", "500", "--bs", "8", "--eval_hours", "3.5", "--max_hours", "5.0"))]},
}""",
    # round 61 (REVIEW.md; docs/survey/phase2/EVAL_1.md section 5): retrieval + translation + causal engine, CLadder with the question
    # round 61 report shards (REVIEW.md pilot verdict and amendment): K=4, think 12288, cap 1000, max_len 14336 are the cladder4 defaults
    "R61_s0": """{
    "g": {"0,1": [("q3-8b_s0", "Qwen/Qwen3-8B", "ccl4", ("--set", "report", "--backend", "vllm", "--n_shards", "3", "--shard", "0",
                   "--arms", "plain_nothink", "ret1", "demo_text", "think_cap", "ret1_ood", "retK", "plain_think"))]},
}""",
    "R61_s1": """{
    "g": {"0,1": [("q3-8b_s1", "Qwen/Qwen3-8B", "ccl4", ("--set", "report", "--backend", "vllm", "--n_shards", "3", "--shard", "1",
                   "--arms", "plain_nothink", "ret1", "demo_text", "think_cap", "ret1_ood", "retK", "plain_think"))]},
}""",
    "R61_s2": """{
    "g": {"0,1": [("q3-8b_s2", "Qwen/Qwen3-8B", "ccl4", ("--set", "report", "--backend", "vllm", "--n_shards", "3", "--shard", "2",
                   "--arms", "plain_nothink", "ret1", "demo_text", "think_cap", "ret1_ood", "retK", "plain_think"))]},
}""",
    # round 62 (REVIEW.md): cross-fitted replication on half B and the retrieved query-type hint
    "R62_s0": """{
    "g": {"0,1": [("q3-8b_dev_s0", "Qwen/Qwen3-8B", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "0",
                   "--arms", "plain_nothink", "ret1", "ret1_hint", "demo_text", "think_cap", "ret1_ood", "plain_think"))]},
}""",
    "R62_s1": """{
    "g": {"0,1": [("q3-8b_dev_s1", "Qwen/Qwen3-8B", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "1",
                   "--arms", "plain_nothink", "ret1", "ret1_hint", "demo_text", "think_cap", "ret1_ood", "plain_think"))]},
}""",
    "R62_s2": """{
    "g": {"0,1": [("q3-8b_dev_s2", "Qwen/Qwen3-8B", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "2",
                   "--arms", "plain_nothink", "ret1", "ret1_hint", "demo_text", "think_cap", "ret1_ood", "plain_think"))]},
}""",
    # round 63 (REVIEW.md): trained translator against answer-only fine-tuning, graph IV held out
    "R63_both": """{
    "g": {"0": [("q3-8b_trans", "Qwen/Qwen3-8B", "cltr", ("--load_in_4bit", "--arm", "trans", "--heldout", "IV",
                  "--n_train", "2000", "--epochs", "1", "--bs", "8", "--max_new", "700", "--train_hours", "5.0"))],
          "1": [("q3-8b_e2e", "Qwen/Qwen3-8B", "cltr", ("--load_in_4bit", "--arm", "e2e", "--heldout", "IV",
                  "--n_train", "2000", "--epochs", "1", "--bs", "8", "--max_new", "700", "--train_hours", "5.0"))]},
}""",
    # round 61 recovery: shard 0 of 3 (= shards 0 and 3 of 6) re-run for the arms missing after the 12-hour cut
    "R61_s0a": """{
    "g": {"0,1": [("q3-8b_s0a", "Qwen/Qwen3-8B", "ccl4", ("--set", "report", "--backend", "vllm", "--n_shards", "6", "--shard", "0",
                   "--arms", "plain_nothink", "ret1_ood", "plain_think"))]},
}""",
    "R61_s0b": """{
    "g": {"0,1": [("q3-8b_s0b", "Qwen/Qwen3-8B", "ccl4", ("--set", "report", "--backend", "vllm", "--n_shards", "6", "--shard", "3",
                   "--arms", "plain_nothink", "ret1_ood", "plain_think"))]},
}""",
    # round 61 recovery with the engine time limit (halves c and d of shard 0)
    "R61_s0c": """{
    "g": {"0,1": [("q3-8b_s0c", "Qwen/Qwen3-8B", "ccl4", ("--set", "report", "--backend", "vllm", "--n_shards", "6", "--shard", "0",
                   "--arms", "plain_nothink", "ret1_ood", "plain_think"))]},
}""",
    "R61_s0d": """{
    "g": {"0,1": [("q3-8b_s0d", "Qwen/Qwen3-8B", "ccl4", ("--set", "report", "--backend", "vllm", "--n_shards", "6", "--shard", "3",
                   "--arms", "plain_nothink", "ret1_ood", "plain_think"))]},
}""",
    # round 62 recovery for dev shard 2 after the 12-hour cut: the missing arms in two kernels (watchdog and chunked thinking)
    "R62_s2b": """{
    "g": {"0,1": [("q3-8b_dev_s2b", "Qwen/Qwen3-8B", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "2",
                   "--arms", "plain_nothink", "ret1_hint", "ret1_ood"))]},
}""",
    "R62_s2c": """{
    "g": {"0,1": [("q3-8b_dev_s2c", "Qwen/Qwen3-8B", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "2",
                   "--arms", "plain_think"))]},
}""",
    # round 62 recovery on vLLM only (fail fast): hint, other graphs and thinking for each dev shard
    "R62v_s0": """{
    "g": {"0,1": [("q3-8b_dev_s0v", "Qwen/Qwen3-8B", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "0",
                   "--arms", "plain_nothink", "ret1_hint", "ret1_ood", "plain_think"))]},
}""",
    "R62v_s1": """{
    "g": {"0,1": [("q3-8b_dev_s1v", "Qwen/Qwen3-8B", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "1",
                   "--arms", "plain_nothink", "ret1_hint", "ret1_ood", "plain_think"))]},
}""",
    "R62v_s2": """{
    "g": {"0,1": [("q3-8b_dev_s2v", "Qwen/Qwen3-8B", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "2",
                   "--arms", "plain_nothink", "ret1_hint", "ret1_ood", "plain_think"))]},
}""",
    # round 61: thinking arm for report shard 0 on vLLM (fail fast, chunks of 60)
    "R61v_s0b2": """{
    "g": {"0,1": [("q3-8b_s0b2", "Qwen/Qwen3-8B", "ccl4", ("--set", "report", "--backend", "vllm", "--n_shards", "3", "--shard", "0",
                   "--arms", "plain_think"))]},
}""",
    # round 62: thinking arm alone for dev shards 0 and 1 (vLLM, fail fast, chunks of 60)
    "R62v_b2_s0": """{
    "g": {"0,1": [("q3-8b_dev_s0b2", "Qwen/Qwen3-8B", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "0",
                   "--arms", "plain_think"))]},
}""",
    "R62v_b2_s1": """{
    "g": {"0,1": [("q3-8b_dev_s1b2", "Qwen/Qwen3-8B", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "1",
                   "--arms", "plain_think"))]},
}""",
    "R61_14b": """{
    "g": {"0,1": [("q3-14b_s0", "Qwen/Qwen3-14B-AWQ", "ccl4", ("--set", "report", "--backend", "vllm", "--n_shards", "3", "--shard", "0",
                   "--arms", "plain_nothink", "think_cap", "demo_text", "ret1", "plain_think", "--think_tokens", "8192", "--max_len", "10240",
                   "--think_hours", "4"))]},
}""",
    "R65_d": """{
    "g": {"0,1": [("q3-8b_dev_s2_demos", "Qwen/Qwen3-8B", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "2",
                   "--arms", "plain_nothink", "ret_d0", "ret_d1", "ret_d2"))]},
}""",
    "R69_s0": """{
    "g": {"0,1": [("q3-8b_confirm_s0", "Qwen/Qwen3-8B", "ccl4", ("--set", "confirm", "--backend", "vllm", "--n_shards", "4", "--shard", "0",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R69_s1": """{
    "g": {"0,1": [("q3-8b_confirm_s1", "Qwen/Qwen3-8B", "ccl4", ("--set", "confirm", "--backend", "vllm", "--n_shards", "4", "--shard", "1",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R69_s2": """{
    "g": {"0,1": [("q3-8b_confirm_s2", "Qwen/Qwen3-8B", "ccl4", ("--set", "confirm", "--backend", "vllm", "--n_shards", "4", "--shard", "2",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R69_s3": """{
    "g": {"0,1": [("q3-8b_confirm_s3", "Qwen/Qwen3-8B", "ccl4", ("--set", "confirm", "--backend", "vllm", "--n_shards", "4", "--shard", "3",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R68_report": """{
    "g": {"0,1": [("q3-8b_causci_report", "Qwen/Qwen3-8B", "causci", ("--set", "report", "--backend", "vllm", "--arms", "pot", "spec"))]},
}""",
    "R75_phi4": """{
    "g": {"0,1": [("phi4_confirm", "stelterlab/phi-4-AWQ", "ccl4", ("--set", "confirm", "--n", "1100", "--backend", "vllm",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R75_nemo": """{
    "g": {"0,1": [("nemo_confirm", "casperhansen/mistral-nemo-instruct-2407-awq", "ccl4", ("--set", "confirm", "--n", "1100", "--backend", "vllm",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R75_phi4s0": """{
    "g": {"0,1": [("phi4_confirm_s0", "stelterlab/phi-4-AWQ", "ccl4", ("--set", "confirm", "--n", "1100", "--backend", "vllm", "--n_shards", "2", "--shard", "0",
                   "--arms", "plain_nothink", "ret1"))]},
}""",
    "R75_phi4s1": """{
    "g": {"0,1": [("phi4_confirm_s1", "stelterlab/phi-4-AWQ", "ccl4", ("--set", "confirm", "--n", "1100", "--backend", "vllm", "--n_shards", "2", "--shard", "1",
                   "--arms", "plain_nothink", "ret1"))]},
}""",
    "R76_a": """{
    "g": {"0,1": [("rd_q3-8b", "Qwen/Qwen3-8B", "reader", ("--tag", "q3-8b", "--backend", "vllm")),
                  ("rd_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "reader", ("--tag", "llama", "--backend", "vllm"))]},
}""",
    "R76_b": """{
    "g": {"0,1": [("rd_granite", "ibm-granite/granite-3.1-8b-instruct", "reader", ("--tag", "granite", "--backend", "vllm")),
                  ("rd_nemo", "casperhansen/mistral-nemo-instruct-2407-awq", "reader", ("--tag", "nemo", "--backend", "vllm"))]},
}""",
    "R77_a": """{
    "g": {"0,1": [("rd2_q3-8b", "Qwen/Qwen3-8B", "reader", ("--tag", "q3-8b", "--backend", "vllm", "--arms", "read_v2")),
                  ("rd2_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "reader", ("--tag", "llama", "--backend", "vllm", "--arms", "read_v2"))]},
}""",
    "R77_b": """{
    "g": {"0,1": [("rd2_granite", "ibm-granite/granite-3.1-8b-instruct", "reader", ("--tag", "granite", "--backend", "vllm", "--arms", "read_v2")),
                  ("rd2_nemo", "casperhansen/mistral-nemo-instruct-2407-awq", "reader", ("--tag", "nemo", "--backend", "vllm", "--arms", "read_v2"))]},
}""",
    "R78_a": """{
    "g": {"0,1": [("rp_q3-8b", "Qwen/Qwen3-8B", "reader", ("--tag", "q3-8b", "--backend", "vllm", "--arms", "read_partial", "--max_new", "1500")),
                  ("rp_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "reader", ("--tag", "llama", "--backend", "vllm", "--arms", "read_partial", "--max_new", "1500")),
                  ("rp_phi4", "stelterlab/phi-4-AWQ", "reader", ("--tag", "phi4", "--backend", "vllm", "--arms", "read_partial", "--max_new", "1500"))]},
}""",
    "R78_b": """{
    "g": {"0,1": [("rp_granite", "ibm-granite/granite-3.1-8b-instruct", "reader", ("--tag", "granite", "--backend", "vllm", "--arms", "read_partial", "--max_new", "1500")),
                  ("rp_nemo", "casperhansen/mistral-nemo-instruct-2407-awq", "reader", ("--tag", "nemo", "--backend", "vllm", "--arms", "read_partial", "--max_new", "1500"))]},
}""",
    "R79_a": """{
    "g": {"0,1": [("sc_q3-8b", "Qwen/Qwen3-8B", "scbase", ("--tag", "q3-8b", "--backend", "vllm")),
                  ("sc_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "scbase", ("--tag", "llama", "--backend", "vllm")),
                  ("sc_phi4", "stelterlab/phi-4-AWQ", "scbase", ("--tag", "phi4", "--backend", "vllm"))]},
}""",
    "R79_b": """{
    "g": {"0,1": [("sc_granite", "ibm-granite/granite-3.1-8b-instruct", "scbase", ("--tag", "granite", "--backend", "vllm")),
                  ("sc_nemo", "casperhansen/mistral-nemo-instruct-2407-awq", "scbase", ("--tag", "nemo", "--backend", "vllm"))]},
}""",
    "R79_c": """{
    "g": {"0,1": [("sc_q3-8b", "Qwen/Qwen3-8B", "scbase", ("--tag", "q3-8b", "--backend", "vllm")),
                  ("sc_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "scbase", ("--tag", "llama", "--backend", "vllm"))]},
}""",
    "R79_d": """{
    "g": {"0,1": [("sc_phi4", "stelterlab/phi-4-AWQ", "scbase", ("--tag", "phi4", "--backend", "vllm"))]},
}""",
    "R80_a": """{
    "g": {"0,1": [("pc_q3-8b", "Qwen/Qwen3-8B", "potcl", ("--tag", "q3-8b", "--backend", "vllm")),
                  ("pc_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "potcl", ("--tag", "llama", "--backend", "vllm")),
                  ("pc_phi4", "stelterlab/phi-4-AWQ", "potcl", ("--tag", "phi4", "--backend", "vllm"))]},
}""",
    "R80_b": """{
    "g": {"0,1": [("pc_granite", "ibm-granite/granite-3.1-8b-instruct", "potcl", ("--tag", "granite", "--backend", "vllm")),
                  ("pc_nemo", "casperhansen/mistral-nemo-instruct-2407-awq", "potcl", ("--tag", "nemo", "--backend", "vllm"))]},
}""",
    "R81_a": """{
    "g": {"0,1": [("rs_q3-8b", "Qwen/Qwen3-8B", "scbase", ("--tag", "q3-8b", "--backend", "vllm", "--rag", "4")),
                  ("rs_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "scbase", ("--tag", "llama", "--backend", "vllm", "--rag", "4")),
                  ("rs_phi4", "stelterlab/phi-4-AWQ", "scbase", ("--tag", "phi4", "--backend", "vllm", "--rag", "4"))]},
}""",
    "R81_b": """{
    "g": {"0,1": [("rs_granite", "ibm-granite/granite-3.1-8b-instruct", "scbase", ("--tag", "granite", "--backend", "vllm", "--rag", "4")),
                  ("rs_nemo", "casperhansen/mistral-nemo-instruct-2407-awq", "scbase", ("--tag", "nemo", "--backend", "vllm", "--rag", "4"))]},
}""",
    "R82_p1": """{
    "g": {"0": [("d_trace", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "trace", "--n_train", "2000", "--n_eval", "300", "--bs", "12", "--train_hours", "2.0"))],
          "1": [("d_ans", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "ans", "--n_train", "2000", "--n_eval", "300", "--bs", "12", "--train_hours", "2.0"))]},
}""",
    "R82_p2": """{
    "g": {"0": [("d_trace_aux", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "trace_aux", "--n_train", "2000", "--n_eval", "300", "--bs", "12", "--train_hours", "2.0"))],
          "1": [("d_trace_s1", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "trace", "--seed", "1", "--n_train", "2000", "--n_eval", "300", "--bs", "12", "--train_hours", "2.0"))]},
}""",
    "R83_a": """{
    "g": {"0": [("d_trace_s0", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "trace", "--seed", "0", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))],
          "1": [("d_trace_s1", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "trace", "--seed", "1", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))]},
}""",
    "R83_b": """{
    "g": {"0": [("d_trace_s2", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "trace", "--seed", "2", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))],
          "1": [("d_ans_s0", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "ans", "--seed", "0", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))]},
}""",
    "R83_c": """{
    "g": {"0": [("d_ans_s1", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "ans", "--seed", "1", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))],
          "1": [("d_aux_s0", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "trace_aux", "--seed", "0", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))]},
}""",
    "R83_d": """{
    "g": {"0": [("d_trace_s0", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "trace", "--seed", "0", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))],
          "1": [("d_aux_s0", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "trace_aux", "--seed", "0", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))]},
}""",
    "R84_a": """{
    "g": {"0": [("d_llama_trace_s0", "NousResearch/Meta-Llama-3.1-8B-Instruct", "distill", ("--load_in_4bit", "--arm", "trace", "--seed", "0", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))],
          "1": [("d_llama_ans_s0", "NousResearch/Meta-Llama-3.1-8B-Instruct", "distill", ("--load_in_4bit", "--arm", "ans", "--seed", "0", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))]},
}""",
    "R84_b": """{
    "g": {"0": [("d_llama_trace_s1", "NousResearch/Meta-Llama-3.1-8B-Instruct", "distill", ("--load_in_4bit", "--arm", "trace", "--seed", "1", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))],
          "1": [("d_llama_trace_s2", "NousResearch/Meta-Llama-3.1-8B-Instruct", "distill", ("--load_in_4bit", "--arm", "trace", "--seed", "2", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))]},
}""",
    "R85_a": """{
    "g": {"0": [("iit_iit", "Qwen/Qwen3-8B", "iit", ("--load_in_4bit", "--arm", "iit", "--n_train", "2000", "--n_pairs", "500", "--train_hours", "2.0", "--save_adapter"))],
          "1": [("iit_sft", "Qwen/Qwen3-8B", "iit", ("--load_in_4bit", "--arm", "sft", "--dup", "2", "--n_train", "2000", "--n_pairs", "500", "--train_hours", "2.0")),
                ("iit_base", "Qwen/Qwen3-8B", "iit", ("--load_in_4bit", "--arm", "base", "--n_train", "100", "--n_pairs", "500"))]},
}""",
    "R85_b": """{
    "g": {"0": [("sr_ft", "Qwen/Qwen3-8B", "specread", ("--load_in_4bit", "--arm", "ft", "--n_train", "2000", "--n_eval", "500", "--e4a_n", "300", "--train_hours", "2.0")),
                ("sr_prompted", "Qwen/Qwen3-8B", "specread", ("--load_in_4bit", "--arm", "prompted", "--n_eval", "500", "--e4a_n", "300"))],
          "1": [("d_trace_v3", "Qwen/Qwen3-8B", "distill", ("--load_in_4bit", "--arm", "trace", "--v3", "--backadj_train", "--only_backadj", "--e4a_n", "300", "--n_train", "2000", "--bs", "12", "--train_hours", "2.0"))]},
}""",
    "R86_a": """{
    "g": {"0": [("it_pairs_s0", "Qwen/Qwen3-8B", "iit", ("--load_in_4bit", "--n_train", "2000", "--n_pairs", "500", "--pair_offset", "500", "--train_hours", "2.0", "--arm", "sft_pairs", "--seed", "0")),
                ("it_pairs_s1", "Qwen/Qwen3-8B", "iit", ("--load_in_4bit", "--n_train", "2000", "--n_pairs", "500", "--pair_offset", "500", "--train_hours", "2.0", "--arm", "sft_pairs", "--seed", "1"))],
          "1": [("it_warm_s0", "Qwen/Qwen3-8B", "iit", ("--load_in_4bit", "--n_train", "2000", "--n_pairs", "500", "--pair_offset", "500", "--train_hours", "2.0", "--arm", "iit", "--seed", "0", "--warm_steps", "60", "--lam", "0.5", "--save_adapter")),
                ("it_sft_s1", "Qwen/Qwen3-8B", "iit", ("--load_in_4bit", "--n_train", "2000", "--n_pairs", "500", "--pair_offset", "500", "--train_hours", "2.0", "--arm", "sft", "--dup", "2", "--seed", "1"))]},
}""",
    "R87_a": """{
    "g": {"0": [("l_pairs", "NousResearch/Meta-Llama-3.1-8B-Instruct", "iit", ("--load_in_4bit", "--n_pairs", "500", "--pair_offset", "500", "--train_hours", "2.0", "--arm", "sft_pairs", "--n_train", "2000", "--seed", "0")),
                ("l_sft", "NousResearch/Meta-Llama-3.1-8B-Instruct", "iit", ("--load_in_4bit", "--n_pairs", "500", "--pair_offset", "500", "--train_hours", "2.0", "--arm", "sft", "--dup", "2", "--n_train", "2000", "--seed", "0"))],
          "1": [("q_pairs3", "Qwen/Qwen3-8B", "iit", ("--load_in_4bit", "--n_pairs", "500", "--pair_offset", "500", "--train_hours", "2.0", "--arm", "sft_pairs", "--partners", "3", "--n_train", "1000", "--seed", "0"))]},
}""",
    "R88_a": """{
    "g": {"0": [("pc_q3", "Qwen/Qwen3-8B", "pcot", ("--load_in_4bit", "--pair_offset", "500", "--n_pairs", "300")),
                ("pc_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "pcot", ("--load_in_4bit", "--pair_offset", "500", "--n_pairs", "300")),
                ("sr_prompted", "Qwen/Qwen3-8B", "specread", ("--load_in_4bit", "--arm", "prompted", "--n_eval", "100", "--e4a_n", "500", "--pair_offset", "500"))],
          "1": [("q_pairs3_s1", "Qwen/Qwen3-8B", "iit", ("--load_in_4bit", "--n_pairs", "500", "--pair_offset", "500", "--train_hours", "2.0", "--arm", "sft_pairs", "--partners", "3", "--n_train", "1000", "--seed", "1"))]},
}""",
    "R89_a": """{
    "g": {"0": [("pc_q3_long", "Qwen/Qwen3-8B", "pcot", ("--load_in_4bit", "--pair_offset", "500", "--n_pairs", "200", "--max_new", "1500"))],
          "1": [("pc_llama_long", "NousResearch/Meta-Llama-3.1-8B-Instruct", "pcot", ("--load_in_4bit", "--pair_offset", "500", "--n_pairs", "200", "--max_new", "1000"))]},
}""",
    "R90_a": """{
    "g": {"0": [("sp_q3", "Qwen/Qwen3-8B", "specread", ("--load_in_4bit", "--arm", "prompted", "--n_eval", "50", "--e4a_n", "500", "--pair_offset", "500", "--e4p"))],
          "1": [("sp_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "specread", ("--load_in_4bit", "--arm", "prompted", "--n_eval", "50", "--e4a_n", "500", "--pair_offset", "500", "--e4p"))]},
}""",
    "R91_a": """{
    "g": {"0": [("calm_q3", "Qwen/Qwen3-8B", "calm", ("--load_in_4bit",))],
          "1": [("calm_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "calm", ("--load_in_4bit",))]},
}""",
    "R92_a": """{
    "g": {"0": [("calm_q3r", "Qwen/Qwen3-8B", "calm", ("--load_in_4bit", "--arms", "reader", "--max_new_reader", "1000"))],
          "1": [("calm_llama2", "NousResearch/Meta-Llama-3.1-8B-Instruct", "calm", ("--load_in_4bit", "--arms", "reader", "cot", "--max_new_reader", "1000"))]},
}""",
    "R93_a": """{
    "g": {"0": [("calm_q3f", "Qwen/Qwen3-8B", "calm", ("--load_in_4bit", "--subs", "FAS", "IV", "--max_new_reader", "1000"))],
          "1": [("calm_llamaf", "NousResearch/Meta-Llama-3.1-8B-Instruct", "calm", ("--load_in_4bit", "--subs", "FAS", "IV", "--max_new_reader", "1000"))]},
}""",
    "R94_a": """{
    "g": {"0,1": [("calm_q3f2", "Qwen/Qwen3-8B", "calm", ("--load_in_4bit", "--subs", "FAS", "IV", "--max_new_reader", "1000"))]},
}""",
    "R95_a": """{
    "g": {"0": [("calm_llama_d3", "NousResearch/Meta-Llama-3.1-8B-Instruct", "calm", ("--load_in_4bit", "--subs", "FAS", "IV", "--arms", "reader", "--n_demos", "3", "--max_new_reader", "1000"))],
          "1": [("calm_llama_b3", "NousResearch/Meta-Llama-3.1-8B-Instruct", "calm", ("--load_in_4bit", "--subs", "max-BAS", "min-BAS", "mix-BAS", "--arms", "reader", "--n_demos", "3", "--max_new_reader", "1000"))]},
}""",
    "R96_a": """{
    "g": {"0": [("calm_q3c", "Qwen/Qwen3-8B", "calm", ("--load_in_4bit", "--subs", "CEI-0.2", "CEI-0.4", "CEI-0.6", "CEI-0.8", "--n_demos", "2", "--max_new_reader", "1400"))],
          "1": [("calm_llamac", "NousResearch/Meta-Llama-3.1-8B-Instruct", "calm", ("--load_in_4bit", "--subs", "CEI-0.2", "CEI-0.4", "CEI-0.6", "CEI-0.8", "--n_demos", "2", "--max_new_reader", "1400"))]},
}""",
    "R97_a": """{
    "g": {"0": [("calmp_q3", "Qwen/Qwen3-8B", "calmp", ("--load_in_4bit",))],
          "1": [("calmp_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "calmp", ("--load_in_4bit",))]},
}""",
    "R98_a": """{
    "g": {"0": [("cf_sft_s2", "Qwen/Qwen3-8B", "iit", ("--load_in_4bit", "--n_train", "2000", "--n_pairs", "415", "--pair_offset", "1000", "--train_hours", "2.0", "--arm", "sft", "--dup", "2", "--seed", "2")),
                ("cf_reader_q3", "Qwen/Qwen3-8B", "specread", ("--load_in_4bit", "--arm", "prompted", "--n_eval", "50", "--e4a_n", "415", "--pair_offset", "1000"))],
          "1": [("cf_pairs_s2", "Qwen/Qwen3-8B", "iit", ("--load_in_4bit", "--n_train", "2000", "--n_pairs", "415", "--pair_offset", "1000", "--train_hours", "2.0", "--arm", "sft_pairs", "--seed", "2")),
                ("cf_reader_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "specread", ("--load_in_4bit", "--arm", "prompted", "--n_eval", "50", "--e4a_n", "415", "--pair_offset", "1000"))]},
}""",
    "R99_a": """{
    "g": {"0": [("th_cei", "Qwen/Qwen3-8B", "calm", ("--load_in_4bit", "--subs", "CEI-0.2", "CEI-0.4", "CEI-0.6", "CEI-0.8", "--n_per", "25", "--arms", "cot", "--thinking", "--max_new_cot", "4000")),
                ("th_bas", "Qwen/Qwen3-8B", "calm", ("--load_in_4bit", "--subs", "max-BAS", "min-BAS", "mix-BAS", "--n_per", "50", "--arms", "cot", "--thinking", "--max_new_cot", "4000"))],
          "1": [("th_e4a", "Qwen/Qwen3-8B", "pcot", ("--load_in_4bit", "--pair_offset", "500", "--n_pairs", "100", "--thinking", "--max_new", "4000"))]},
}""",
    "R100_a": """{
    "g": {"0": [("cx_q3_bas", "Qwen/Qwen3-8B", "calm", ("--load_in_4bit", "--subs", "max-BAS", "min-BAS", "mix-BAS", "--demo_subs", "FAS", "IV", "--n_demos", "2", "--arms", "reader", "--max_new_reader", "1000")),
                ("cx_q3_fi", "Qwen/Qwen3-8B", "calm", ("--load_in_4bit", "--subs", "FAS", "IV", "--demo_subs", "max-BAS", "min-BAS", "mix-BAS", "--n_demos", "2", "--arms", "reader", "--max_new_reader", "1000"))],
          "1": [("cx_ll_bas", "NousResearch/Meta-Llama-3.1-8B-Instruct", "calm", ("--load_in_4bit", "--subs", "max-BAS", "min-BAS", "mix-BAS", "--demo_subs", "FAS", "IV", "--n_demos", "2", "--arms", "reader", "--max_new_reader", "1000")),
                ("cx_ll_fi", "NousResearch/Meta-Llama-3.1-8B-Instruct", "calm", ("--load_in_4bit", "--subs", "FAS", "IV", "--demo_subs", "max-BAS", "min-BAS", "mix-BAS", "--n_demos", "2", "--arms", "reader", "--max_new_reader", "1000"))]},
}""",
    "R101_a": """{
    "g": {"0": [("m14_cei", "Qwen/Qwen3-14B", "calm", ("--load_in_4bit", "--subs", "CEI-0.2", "CEI-0.4", "CEI-0.6", "CEI-0.8", "--n_per", "25", "--n_demos", "2", "--max_new_reader", "1400"))],
          "1": [("m14_bas", "Qwen/Qwen3-14B", "calm", ("--load_in_4bit", "--subs", "max-BAS", "min-BAS", "mix-BAS", "--n_per", "50", "--n_demos", "1", "--max_new_reader", "1000"))]},
}""",
    "R101_b": """{
    "g": {"0": [("m14_cei", "Qwen/Qwen3-14B", "calm", ("--load_in_4bit", "--subs", "CEI-0.2", "CEI-0.4", "CEI-0.6", "CEI-0.8", "--n_per", "25", "--n_demos", "2", "--max_new_reader", "1400", "--bs", "4"))]},
}""",
    "R112_a": """{
    "g": {"0": [("lt_q3_read", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "1600", "--header_n", "480", "--train_hours", "1.8", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9103", "--gold_n", "75", "--bs", "24", "--fmt", "read"))],
          "1": [("lt_q3_ans", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "1600", "--header_n", "480", "--train_hours", "1.8", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9103", "--gold_n", "0", "--bs", "24", "--fmt", "ans")),
                ("lt_q3_local_r111", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--e4a_n", "0", "--cladder_n", "0", "--big_n", "150", "--big_seed", "9103", "--gold_n", "75", "--bs", "24", "--fmt", "local", "--adapter_glob", "/kaggle/input/**/localtrace_lt_q3_local_h/adapter/adapter_config.json"))]},
}""",
    "R112_b": """{
    "g": {"0": [("lt_q3_local_r111", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--e4a_n", "0", "--cladder_n", "0", "--big_n", "150", "--big_seed", "9103", "--bs", "24", "--fmt", "local", "--adapter_glob", "/kaggle/input/**/adapter_config.json")),
                ("lt_q3_ans_s0", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "4000", "--header_n", "960", "--accum", "16", "--train_hours", "2.2", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9103", "--bs", "24", "--fmt", "ans", "--seed", "0"))],
          "1": [("lt_q3_ans_s1", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "4000", "--header_n", "960", "--accum", "16", "--train_hours", "2.2", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9103", "--bs", "24", "--fmt", "ans", "--seed", "1"))]},
}""",
    "R113_a": """{
    "g": {"0": [("lt_llama_read", "NousResearch/Meta-Llama-3.1-8B-Instruct", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "1600", "--header_n", "480", "--train_hours", "1.8", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9103", "--gold_n", "75", "--bs", "24", "--fmt", "read", "--seed", "0"))],
          "1": [("lt_q3_read_s1", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "1600", "--header_n", "480", "--train_hours", "1.8", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9103", "--gold_n", "75", "--bs", "24", "--fmt", "read", "--seed", "1"))]},
}""",
    "R114_a": """{
    "g": {"0": [("lt_q3_ans8_s0", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "5000", "--header_n", "1000", "--accum", "8", "--train_hours", "2.6", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9103", "--bs", "24", "--fmt", "ans", "--seed", "0"))],
          "1": [("lt_q3_ans8_s1", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "5000", "--header_n", "1000", "--accum", "8", "--train_hours", "2.6", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9103", "--bs", "24", "--fmt", "ans", "--seed", "1"))]},
}""",
    "R114_b": """{
    "g": {"0": [("lt_llama_ans8_s0", "NousResearch/Meta-Llama-3.1-8B-Instruct", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "5000", "--header_n", "1000", "--accum", "8", "--train_hours", "2.6", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9103", "--bs", "24", "--fmt", "ans", "--seed", "0"))],
          "1": [("th_q3_big", "Qwen/Qwen3-8B", "pcot", ("--load_in_4bit", "--big_n", "50", "--big_seed", "9103", "--thinking", "--max_new", "6000", "--bs", "8"))]},
}""",
    "R115_a": """{
    "g": {"0": [("at_q3_local", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--fmt", "local", "--seed", "0"))],
          "1": [("at_q3_direct", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--fmt", "direct", "--seed", "0"))]},
}""",
    "R115_c": """{
    "g": {"0": [("at_q3_local", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--fmt", "local", "--seed", "0", "--train_hours", "3.6", "--bs", "16"))],
          "1": [("at_q3_direct_c", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--fmt", "direct", "--seed", "0", "--bs", "16", "--cladder_n", "0", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_direct/adapter/adapter_config.json"))]},
}""",
    "R115_d": """{
    "g": {"0": [("at_llama_local", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--fmt", "local", "--seed", "0", "--train_hours", "3.6", "--bs", "16"))],
          "1": [("at_llama_direct", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--fmt", "direct", "--seed", "0", "--train_hours", "3.6", "--bs", "16"))]},
}""",
    "R115_e": """{
    "g": {"0": [("at_q3_local_s1", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--fmt", "local", "--seed", "1", "--train_hours", "3.6", "--bs", "16"))],
          "1": [("at_q3_direct_s1", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--fmt", "direct", "--seed", "1", "--train_hours", "3.6", "--bs", "16"))]},
}""",
    "R115_f": """{
    "g": {"0": [("at_llama_ans", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--fmt", "ans", "--seed", "0", "--n_train", "4400", "--n_methods", "600", "--header_n", "1000", "--train_hours", "2.4", "--cladder_n", "1100", "--bs", "24"))],
          "1": [("at_q3_ans_s1", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--fmt", "ans", "--seed", "1", "--n_train", "4400", "--n_methods", "600", "--header_n", "1000", "--train_hours", "2.4", "--cladder_n", "1100", "--bs", "24"))]},
}""",
    "R124_paths": """{
    "g": {"0": [("at_q3_paths", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "paths", "--train_hours", "3.6", "--eval_n", "60", "--cladder_n", "0")),
                ("s124_q3_paths", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "paths", "--adapter_glob", "/kaggle/working/results/alltrace_at_q3_paths/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_q3_paths/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "main,hard,agree", "--cladder_n", "0"))],
          "1": [("at_llama_paths", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "paths", "--train_hours", "3.6", "--eval_n", "60", "--cladder_n", "0")),
                ("s124_llama_paths", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "paths", "--adapter_glob", "/kaggle/working/results/alltrace_at_llama_paths/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_llama_paths/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "main,hard,agree", "--cladder_n", "0"))]},
}""",
    "R123_q3": """{
    "g": {"0": [("s123_q3_local_s1a", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_local_s1/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_q3_local_s1/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "main,hard", "--cladder_n", "0")),
                ("at_q3_local_s2", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "2", "--bs", "16", "--fmt", "local", "--train_hours", "3.6", "--eval_n", "10", "--cladder_n", "0")),
                ("s123_q3_local_s2a", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/working/results/alltrace_at_q3_local_s2/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_q3_local_s2/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "main,hard", "--cladder_n", "0")),
                ("s123_q3_local_s2b", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/working/results/alltrace_at_q3_local_s2/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_q3_local_s2/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "agree", "--cladder_from", "440", "--cladder_n", "660"))],
          "1": [("at_q3_direct3_s1", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "1", "--bs", "16", "--fmt", "direct", "--n_train", "4500", "--methods_add", "400", "--header_n", "1200", "--train_hours", "6.5", "--eval_n", "10", "--cladder_n", "0")),
                ("s123_q3_direct3_s1", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/working/results/alltrace_at_q3_direct3_s1/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_q3_direct3_s1/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "main,hard,agree", "--cladder_from", "440", "--cladder_n", "660")),
                ("s123_q3_local_s1b", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_local_s1/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_q3_local_s1/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "agree", "--cladder_from", "440", "--cladder_n", "660"))]},
}""",
    "R123_llama": """{
    "g": {"0": [("at_llama_local_s1", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "1", "--bs", "16", "--fmt", "local", "--train_hours", "3.6", "--eval_n", "10", "--cladder_n", "0")),
                ("at_llama_local_s2", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "2", "--bs", "16", "--fmt", "local", "--train_hours", "3.6", "--eval_n", "10", "--cladder_n", "0")),
                ("s123_llama_local_s1a", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/working/results/alltrace_at_llama_local_s1/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_llama_local_s1/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "main,hard", "--cladder_n", "0")),
                ("s123_llama_local_s1b", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/working/results/alltrace_at_llama_local_s1/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_llama_local_s1/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "agree", "--cladder_from", "440", "--cladder_n", "660"))],
          "1": [("at_llama_direct3_s1", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "1", "--bs", "16", "--fmt", "direct", "--n_train", "4500", "--methods_add", "400", "--header_n", "1200", "--train_hours", "6.5", "--eval_n", "10", "--cladder_n", "0")),
                ("s123_llama_direct3_s1", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/working/results/alltrace_at_llama_direct3_s1/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_llama_direct3_s1/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "main,hard,agree", "--cladder_from", "440", "--cladder_n", "660")),
                ("s123_llama_local_s2a", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/working/results/alltrace_at_llama_local_s2/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_llama_local_s2/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "main,hard", "--cladder_n", "0")),
                ("s123_llama_local_s2b", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/working/results/alltrace_at_llama_local_s2/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_llama_local_s2/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--sets", "agree", "--cladder_from", "440", "--cladder_n", "660"))]},
}""",
    "R121_q3": """{
    "g": {"0": [("s121_q3_local", "Qwen/Qwen3-8B", "alltrace", ("--forced", "--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_local/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_q3_local/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--cladder_n", "0"))],
          "1": [("s121_q3_direct3", "Qwen/Qwen3-8B", "alltrace", ("--forced", "--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_direct3/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_q3_direct3/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--cladder_n", "0"))]},
}""",
    "R122_pilot2": """{
    "g": {"0": [("s122b_llama_local", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_local/adapter/adapter_config.json", "--two_file", "r122b_train.jsonl", "--two_sha", "97932630e99d6923b7209d08915b96ac165f3605fb9fe64077132d1627f14369", "--two_n", "400", "--two_header", "60", "--replay_n", "100", "--max_len", "3000", "--train_hours", "1.6", "--pairs_file", "r122b_dev.jsonl", "--pairs_sha", "9b40e681910da4da733f893fd02e2f2b5566b35622eeff4d1b9a6f5d3db16555", "--sets", "two", "--budget", "2600", "--cladder_n", "0"))],
          "1": [("s122b_llama_direct", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_direct3/adapter/adapter_config.json", "--two_file", "r122b_train.jsonl", "--two_sha", "97932630e99d6923b7209d08915b96ac165f3605fb9fe64077132d1627f14369", "--two_n", "600", "--two_header", "90", "--replay_n", "150", "--max_len", "3000", "--train_hours", "1.6", "--pairs_file", "r122b_dev.jsonl", "--pairs_sha", "9b40e681910da4da733f893fd02e2f2b5566b35622eeff4d1b9a6f5d3db16555", "--sets", "two", "--budget", "2600", "--cladder_n", "0"))]},
}""",
    "R122_pilot": """{
    "g": {"0": [("s122p_llama_local", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_local/adapter/adapter_config.json", "--two_n", "400", "--two_header", "60", "--replay_n", "100", "--max_len", "3000", "--train_hours", "1.8", "--pairs_file", "r122_pilot.jsonl", "--pairs_sha", "6d7818174d948340b21d8f310e0752b31f6755158c19f49478003d15f948abd1", "--sets", "two", "--budget", "2600", "--cladder_n", "0"))],
          "1": [("s122p_llama_direct", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_direct3/adapter/adapter_config.json", "--two_n", "800", "--two_header", "120", "--replay_n", "200", "--max_len", "3000", "--train_hours", "1.8", "--pairs_file", "r122_pilot.jsonl", "--pairs_sha", "6d7818174d948340b21d8f310e0752b31f6755158c19f49478003d15f948abd1", "--sets", "two", "--budget", "2600", "--cladder_n", "0"))]},
}""",
    "R121_llama": """{
    "g": {"0": [("s121_llama_local", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--forced", "--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_local/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_llama_local/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--cladder_n", "0"))],
          "1": [("s121_llama_direct3", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--forced", "--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_direct3/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_llama_direct3/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--cladder_n", "0"))]},
}""",
    "R119_a": """{
    "g": {"0": [("s119_llama_ans", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "24", "--fmt", "ans", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_ans/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_llama_ans/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--cladder_n", "0")),
                ("s119_q3_ans", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "24", "--fmt", "ans", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_ans_s1/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_q3_ans_s1/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--cladder_n", "0"))],
          "1": [("cl660_llama_direct3", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_direct3/adapter/adapter_config.json", "--cladder_from", "440", "--cladder_n", "660"))]},
}""",
    "R119_b": """{
    "g": {"0": [("cl660_q3_direct3", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_direct3/adapter/adapter_config.json", "--cladder_from", "440", "--cladder_n", "660"))]},
}""",
    "R119_c": """{
    "g": {"0,1": [("llama_causci", "NousResearch/Meta-Llama-3.1-8B-Instruct", "causci", ("--set", "report", "--backend", "vllm", "--arms", "pot", "spec", "pot_sc"))]},
}""",
    "R120_a": """{
    "g": {"0,1": [("s120_q3", "Qwen/Qwen3-8B", "threestage", ("--arms", "own", "swap", "pot", "pot_demo")),
                  ("s120_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "threestage", ("--arms", "own", "swap", "pot", "pot_demo"))]},
}""",
    "R120_d": """{
    "g": {"0,1": [("s120_q3", "Qwen/Qwen3-8B", "threestage", ("--arms", "end_own", "end_swap")),
                  ("s120_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "threestage", ("--arms", "end_own", "end_swap"))]},
}""",
    "R120_b": """{
    "g": {"0,1": [("s120_q14", "Qwen/Qwen3-14B-AWQ", "threestage", ("--arms", "cot", "own", "swap", "end_own", "end_swap", "read", "pot", "pot_demo", "--cot_tokens", "4000"))]},
}""",
    "R120_c": """{
    "g": {"0,1": [("s120_q32", "Qwen/Qwen3-32B-AWQ", "threestage", ("--arms", "cot", "swap", "own", "end_swap", "end_own", "read", "--sets", "main", "--no_dev", "--cot_tokens", "4000", "--max_len", "8192", "--timeout", "14400"))]},
}""",
    "R118_b": """{
    "g": {"0,1": [("s118_q3", "Qwen/Qwen3-8B", "threestage", ("--arms", "cot", "read", "icl_direct"))]},
}""",
    "R118_c": """{
    "g": {"0,1": [("s118_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "threestage", ("--arms", "cot", "read", "icl_direct"))]},
}""",
    "R118_d": """{
    "g": {"0,1": [("s118_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "threestage", ("--arms", "cot", "hint", "pot", "--no_dev", "--gate", "0"))]},
}""",
    "R118_a": """{
    "g": {"0,1": [("s118_q3", "Qwen/Qwen3-8B", "threestage", ()),
                  ("s118_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "threestage", ()),
                  ("s118_q3_think", "Qwen/Qwen3-8B", "threestage", ("--arms", "think"))]},
}""",
    "R117_q3": """{
    "g": {"0": [("at_q3_direct3", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--n_train", "4500", "--methods_add", "400", "--header_n", "1200", "--train_hours", "6.5", "--cladder_n", "0")),
                ("s117_q3_direct3", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/working/results/alltrace_at_q3_direct3/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_q3_direct3/items_big.csv*", "--pairs_file", "/kaggle/input/**/twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--cladder_n", "440"))],
          "1": [("s117_q3_local", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_local/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_q3_local/items_big.csv*", "--pairs_file", "/kaggle/input/**/twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--extra_file", "/kaggle/input/**/collider_r117.jsonl", "--extra_sha", "585f21a0a0d6385abea89a927f293d41a58e23a938c1c1b60766860d67ec1fff", "--cladder_n", "0")),
                ("s117_q3_direct", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_direct/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_q3_direct/items_big.csv*", "--pairs_file", "/kaggle/input/**/twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--cladder_n", "0")),
                ("at_q3_localbal", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--collider_n", "80", "--train_hours", "3.6", "--eval_n", "50", "--extra_file", "/kaggle/input/**/collider_r117.jsonl", "--extra_sha", "585f21a0a0d6385abea89a927f293d41a58e23a938c1c1b60766860d67ec1fff", "--cladder_n", "440"))]},
}""",
    "R117_llama": """{
    "g": {"0": [("at_llama_direct3", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--n_train", "4500", "--methods_add", "400", "--header_n", "1200", "--train_hours", "6.5", "--cladder_n", "0")),
                ("s117_llama_direct3", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/working/results/alltrace_at_llama_direct3/adapter/adapter_config.json", "--saved_items", "/kaggle/working/results/alltrace_at_llama_direct3/items_big.csv*", "--pairs_file", "/kaggle/input/**/twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--cladder_n", "440"))],
          "1": [("s117_llama_local", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_local/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_llama_local/items_big.csv*", "--pairs_file", "/kaggle/input/**/twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--extra_file", "/kaggle/input/**/collider_r117.jsonl", "--extra_sha", "585f21a0a0d6385abea89a927f293d41a58e23a938c1c1b60766860d67ec1fff", "--cladder_n", "0")),
                ("s117_llama_direct", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "direct", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_direct/adapter/adapter_config.json", "--saved_items", "/kaggle/input/**/alltrace_at_llama_direct/items_big.csv*", "--pairs_file", "/kaggle/input/**/twin_sealed_r117.jsonl", "--pairs_sha", "a895987105affd5f286960d109d18e09400ddcb4778477b2152a1608f8bad205", "--cladder_n", "0")),
                ("at_llama_localbal", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "16", "--fmt", "local", "--collider_n", "80", "--train_hours", "3.6", "--eval_n", "50", "--extra_file", "/kaggle/input/**/collider_r117.jsonl", "--extra_sha", "585f21a0a0d6385abea89a927f293d41a58e23a938c1c1b60766860d67ec1fff", "--cladder_n", "440"))]},
}""",
    "R116_q3": """{
    "g": {"0": [("sealed_q3_local", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--fmt", "local", "--seed", "0", "--bs", "16", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_local/adapter/adapter_config.json", "--cladder_n", "0", "--pairs_file", "/kaggle/input/**/twin_sealed_r116.jsonl", "--pairs_sha", "a6eb1b33830fd48dbacde59db769e8bbd4fa730d21089f3f2ed0c323d7d3e323", "--saved_items", "/kaggle/input/**/alltrace_at_q3_local/items_big.csv*"))],
          "1": [("sealed_q3_direct", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--fmt", "direct", "--seed", "0", "--bs", "16", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_direct/adapter/adapter_config.json", "--cladder_n", "0", "--pairs_file", "/kaggle/input/**/twin_sealed_r116.jsonl", "--pairs_sha", "a6eb1b33830fd48dbacde59db769e8bbd4fa730d21089f3f2ed0c323d7d3e323", "--saved_items", "/kaggle/input/**/alltrace_at_q3_direct/items_big.csv*")),
                ("cl660_q3_local", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--fmt", "local", "--seed", "0", "--bs", "16", "--adapter_glob", "/kaggle/input/**/alltrace_at_q3_local/adapter/adapter_config.json", "--cladder_from", "440", "--cladder_n", "660"))]},
}""",
    "R116_llama": """{
    "g": {"0": [("sealed_llama_local", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--fmt", "local", "--seed", "0", "--bs", "16", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_local/adapter/adapter_config.json", "--cladder_n", "0", "--pairs_file", "/kaggle/input/**/twin_sealed_r116.jsonl", "--pairs_sha", "a6eb1b33830fd48dbacde59db769e8bbd4fa730d21089f3f2ed0c323d7d3e323", "--saved_items", "/kaggle/input/**/alltrace_at_llama_local/items_big.csv*"))],
          "1": [("sealed_llama_direct", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--fmt", "direct", "--seed", "0", "--bs", "16", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_direct/adapter/adapter_config.json", "--cladder_n", "0", "--pairs_file", "/kaggle/input/**/twin_sealed_r116.jsonl", "--pairs_sha", "a6eb1b33830fd48dbacde59db769e8bbd4fa730d21089f3f2ed0c323d7d3e323", "--saved_items", "/kaggle/input/**/alltrace_at_llama_direct/items_big.csv*")),
                ("cl660_llama_local", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace", ("--load_in_4bit", "--fmt", "local", "--seed", "0", "--bs", "16", "--adapter_glob", "/kaggle/input/**/alltrace_at_llama_local/adapter/adapter_config.json", "--cladder_from", "440", "--cladder_n", "660"))]},
}""",
    "R115_b": """{
    "g": {"0": [("at_q3_ans", "Qwen/Qwen3-8B", "alltrace", ("--load_in_4bit", "--fmt", "ans", "--seed", "0", "--n_train", "4400", "--n_methods", "600", "--header_n", "1000", "--train_hours", "2.4", "--cladder_n", "1100", "--bs", "24"))],
          "1": [("th_q3_twin", "Qwen/Qwen3-8B", "pcot", ("--load_in_4bit", "--twin", "--big_n", "50", "--thinking", "--max_new", "6000", "--bs", "8"))]},
}""",
    "R111_llama": """{
    "g": {"0": [("lt_llama_local_h", "NousResearch/Meta-Llama-3.1-8B-Instruct", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "1600", "--header_n", "480", "--train_hours", "1.8", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9102", "--gold_n", "75", "--bs", "24", "--fmt", "local"))],
          "1": [("lt_llama_line_h", "NousResearch/Meta-Llama-3.1-8B-Instruct", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "1600", "--header_n", "480", "--train_hours", "1.8", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9102", "--gold_n", "75", "--bs", "24", "--fmt", "line"))]},
}""",
    "R111_a": """{
    "g": {"0": [("lt_q3_local_h", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "1600", "--header_n", "480", "--train_hours", "1.8", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9102", "--gold_n", "75", "--bs", "24", "--fmt", "local"))],
          "1": [("lt_q3_line_h", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "1600", "--header_n", "480", "--train_hours", "1.8", "--e4a_n", "150", "--big_n", "150", "--big_seed", "9102", "--gold_n", "75", "--bs", "24", "--fmt", "line"))]},
}""",
    "R111_b": """{
    "g": {"0": [("lt_q3_local_r110", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--e4a_n", "0", "--cladder_n", "0", "--big_n", "150", "--big_seed", "9102", "--gold_n", "75", "--bs", "24", "--fmt", "local", "--adapter_glob", "/kaggle/input/**/localtrace_lt_q3_local/adapter/adapter_config.json"))],
          "1": [("lt_q3_line_r110", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--e4a_n", "0", "--cladder_n", "0", "--big_n", "150", "--big_seed", "9102", "--gold_n", "75", "--bs", "24", "--fmt", "line", "--adapter_glob", "/kaggle/input/**/localtrace_lt_q3_line/adapter/adapter_config.json"))]},
}""",
    "R110_a": """{
    "g": {"0": [("lt_q3_local", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "1600", "--e4a_n", "150", "--big_n", "60", "--bs", "24", "--fmt", "local"))],
          "1": [("lt_q3_line", "Qwen/Qwen3-8B", "localtrace", ("--load_in_4bit", "--pairs", "--n_train", "1600", "--e4a_n", "150", "--big_n", "60", "--bs", "24", "--fmt", "line"))]},
}""",
    "R106_a": """{
    "g": {"0": [("sa_q3_aug2", "Qwen/Qwen3-8B", "synaug", ("--load_in_4bit", "--arm", "aug2", "--epochs", "2", "--train_hours", "2.5"))],
          "1": [("sa_llama_aug2", "NousResearch/Meta-Llama-3.1-8B-Instruct", "synaug", ("--load_in_4bit", "--arm", "aug2", "--epochs", "2", "--train_hours", "2.5"))]},
}""",
    "R105_a": """{
    "g": {"0": [("sa_q3_aug", "Qwen/Qwen3-8B", "synaug", ("--load_in_4bit", "--arm", "aug"))],
          "1": [("sa_q3_noaug", "Qwen/Qwen3-8B", "synaug", ("--load_in_4bit", "--arm", "noaug"))]},
}""",
    "R105_b": """{
    "g": {"0": [("sa_llama_aug", "NousResearch/Meta-Llama-3.1-8B-Instruct", "synaug", ("--load_in_4bit", "--arm", "aug"))],
          "1": [("sa_llama_noaug", "NousResearch/Meta-Llama-3.1-8B-Instruct", "synaug", ("--load_in_4bit", "--arm", "noaug"))]},
}""",
    "R104_a": """{
    "g": {"0": [("syn_q3", "Qwen/Qwen3-8B", "syntax", ("--load_in_4bit", "--n_pairs", "120"))],
          "1": [("syn_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "syntax", ("--load_in_4bit", "--n_pairs", "120"))]},
}""",
    "R103_a": """{
    "g": {"0,1": [("m32_cei", "unsloth/Qwen3-32B-bnb-4bit", "calm", ("--load_in_4bit", "--subs", "CEI-0.2", "CEI-0.4", "CEI-0.6", "CEI-0.8", "--n_per", "15", "--n_demos", "2", "--max_new_reader", "1400", "--bs", "2"))]},
}""",
    "R103_b": """{
    "g": {"0,1": [("m32_bas", "unsloth/Qwen3-32B-bnb-4bit", "calm", ("--load_in_4bit", "--subs", "max-BAS", "min-BAS", "mix-BAS", "--n_per", "20", "--n_demos", "1", "--max_new_reader", "1000", "--bs", "2"))]},
}""",
    "R102_a": """{
    "g": {"0": [("rw0", "Qwen/Qwen3-8B", "rewrite", ("--load_in_4bit", "--n_pairs", "120", "--pair_offset", "500", "--n_shards", "2", "--shard", "0"))],
          "1": [("rw1", "Qwen/Qwen3-8B", "rewrite", ("--load_in_4bit", "--n_pairs", "120", "--pair_offset", "500", "--n_shards", "2", "--shard", "1"))]},
}""",
    "R101_c": """{
    "g": {"0": [("th8_cei", "Qwen/Qwen3-8B", "calm", ("--load_in_4bit", "--subs", "CEI-0.2", "CEI-0.4", "CEI-0.6", "CEI-0.8", "--n_per", "6", "--arms", "cot", "--thinking", "--max_new_cot", "8000", "--bs", "6"))],
          "1": [("th8_bas", "Qwen/Qwen3-8B", "calm", ("--load_in_4bit", "--subs", "max-BAS", "min-BAS", "mix-BAS", "--n_per", "8", "--arms", "cot", "--thinking", "--max_new_cot", "8000", "--bs", "6"))]},
}""",
    "R74_llama": """{
    "g": {"0,1": [("llama_confirm", "NousResearch/Meta-Llama-3.1-8B-Instruct", "ccl4", ("--set", "confirm", "--n", "1100", "--backend", "vllm",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R74_granite": """{
    "g": {"0,1": [("granite_confirm", "ibm-granite/granite-3.1-8b-instruct", "ccl4", ("--set", "confirm", "--n", "1100", "--backend", "vllm",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R73_llama0": """{
    "g": {"0,1": [("llama_dev0", "NousResearch/Meta-Llama-3.1-8B-Instruct", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "2", "--shard", "0",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R73_llama1": """{
    "g": {"0,1": [("llama_dev1", "NousResearch/Meta-Llama-3.1-8B-Instruct", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "2", "--shard", "1",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R73_granite0": """{
    "g": {"0,1": [("granite_dev0", "ibm-granite/granite-3.1-8b-instruct", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "2", "--shard", "0",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R73_granite1": """{
    "g": {"0,1": [("granite_dev1", "ibm-granite/granite-3.1-8b-instruct", "ccl4", ("--set", "dev", "--backend", "vllm", "--n_shards", "2", "--shard", "1",
                   "--arms", "plain_nothink", "demo_text", "ret1"))]},
}""",
    "R72_8b": """{
    "g": {"0,1": [("q3-8b_causci_sc", "Qwen/Qwen3-8B", "causci", ("--set", "report", "--backend", "vllm", "--arms", "pot_sc"))]},
}""",
    "R72_14b": """{
    "g": {"0,1": [("q3-14b_causci_sc", "Qwen/Qwen3-14B-AWQ", "causci", ("--set", "report", "--backend", "vllm", "--arms", "pot_sc"))]},
}""",
    "R71_probe": """{
    "g": {"0,1": [("q3-8b_probe", "Qwen/Qwen3-8B", "probex", ())]},
}""",
    "R70_pilot": """{
    "g": {"0,1": [("q3-8b_selfgen_pilot", "Qwen/Qwen3-8B", "sgen", ("--set", "pilot", "--backend", "vllm", "--with_baselines"))]},
}""",
    "R70_dev0": """{
    "g": {"0,1": [("q3-8b_selfgen_dev0", "Qwen/Qwen3-8B", "sgen", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "0"))]},
}""",
    "R70_dev1": """{
    "g": {"0,1": [("q3-8b_selfgen_dev1", "Qwen/Qwen3-8B", "sgen", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "1"))]},
}""",
    "R70_dev2": """{
    "g": {"0,1": [("q3-8b_selfgen_dev2", "Qwen/Qwen3-8B", "sgen", ("--set", "dev", "--backend", "vllm", "--n_shards", "3", "--shard", "2"))]},
}""",
    "R68_14b": """{
    "g": {"0,1": [("q3-14b_causci_report", "Qwen/Qwen3-14B-AWQ", "causci", ("--set", "report", "--backend", "vllm", "--arms", "pot", "spec"))]},
}""",
    "R66_pilot": """{
    "g": {"0,1": [("q3-8b_causci_dev", "Qwen/Qwen3-8B", "causci", ("--set", "dev", "--backend", "vllm", "--arms", "pot", "pot_demo", "spec"))]},
}""",
    "R61_pilot": """{
    "g": {"0,1": [("q3-8b_pilot", "Qwen/Qwen3-8B", "ccl4", ("--set", "pilot", "--backend", "vllm",
                   "--arms", "plain_nothink", "plain_think", "demo_text", "ret1", "retK", "--think_tokens", "6144", "--max_len", "10240"))]},
}"""
}

VLLM_NOTEBOOKS = ("R61", "R62", "R65", "R66", "R68", "R69", "R70", "R72", "R73", "R74", "R75", "R76", "R77", "R78", "R79", "R80", "R81", "R82", "R83", "R118", "R119_c", "R120", "R125P", "R129G")   # these install vllm (hgcd.cladder4 falls back to transformers when it does not start)


def r126():
    """Round 126: corrected opening-only targets. A = local seeds 0 and 1 with 30 development pairs; B = their scoring, local seed 2; C = direct3 seeds 0 and 1. Stage B reads the adapters of stage A of the same account through kernel_sources."""
    import hashlib, gzip
    sha = lambda f: hashlib.sha256(gzip.open(os.path.join(ROOT, "results", "synth", f + ".jsonl.gz"), "rb").read()).hexdigest() if os.path.exists(os.path.join(ROOT, "results", "synth", f + ".jsonl.gz")) else "missing"
    S, O = sha("twin_sealed_r126"), sha("twin_main_r117"); base = ("--load_in_4bit", "--bs", "16", "--cladder_n", "0"); out = {}
    for m, name in (("q3", "Qwen/Qwen3-8B"), ("llama", "NousResearch/Meta-Llama-3.1-8B-Instruct")):
        def train(arm, s, ev): return (f"at126_{m}_{arm}_s{s}", name, "alltrace", base + ("--seed", str(s), "--eval_n", str(ev), "--fmt") + (("local", "--train_hours", "3.6") if arm == "local" else ("direct", "--n_train", "4500", "--methods_add", "400", "--header_n", "1200", "--train_hours", "6.5")))
        def score(arm, s, tag, where, sets, old=False):
            d = f"{where}/alltrace_at126_{m}_{arm}_s{s}"; return (f"{'o126' if old else 's126'}_{m}_{arm}_s{s}{tag}", name, "alltrace", base + ("--seed", "0", "--fmt", "local" if arm == "local" else "direct", "--adapter_glob", d + "/adapter/adapter_config.json", "--saved_items", d + "/items_big.csv*", "--pairs_file", ("twin_main_r117" if old else "twin_sealed_r126") + ".jsonl", "--pairs_sha", O if old else S, "--sets", sets))
        I, W = "/kaggle/input/**", "/kaggle/working/results"
        out[f"R126A_{m}"] = {"g": {"0": [train("local", 0, 30)], "1": [train("local", 1, 30)]}}
        out[f"R126B_{m}"] = {"g": {"0": [score("local", 0, "a", I, "main,hard"), train("local", 2, 10), score("local", 2, "", W, "main,hard,agree"), score("local", 2, "", W, "main", True)],
                                   "1": [score("local", 1, "", I, "main,hard,agree"), score("local", 0, "b", I, "agree"), score("local", 0, "", I, "main", True), score("local", 1, "", I, "main", True)]}}
        out[f"R126C_{m}"] = {"g": {str(s): [train("direct3", s, 10), score("direct3", s, "", W, "main,hard,agree"), score("direct3", s, "", W, "main", True)] for s in (0, 1)}}
    return {k: repr(v) for k, v in out.items()}


NOTEBOOKS.update(r126())


def r127():
    """Round 127: the written search trained on questions chosen for its rare branches (`branch`) and on a control of the same cost (`length`), one arm on each GPU. A = seed 0, B = seed 1. Scored on the main and hard pairs of Round 126.
    Build with HGCD_MIN=alltrace,causalengine,causalengine2,cladder,cladder3,cladder4,cladder_cls,compress,distill,gsmprop,lm,localtrace,pairs,probedetect,r127data,r55_translations,reader,selftrain,synth,twopair,verbalize; without it the notebook has 1.5 MB and Kaggle refuses it."""
    import hashlib, gzip
    f = lambda n: os.path.join(ROOT, "results", "synth", n + ".jsonl.gz"); out = {}
    if not all(os.path.exists(f(n)) for n in ("twin_sealed_r126", "r127_train_branch", "r127_train_length")): return out
    sha = lambda n: hashlib.sha256(gzip.open(f(n), "rb").read()).hexdigest(); base = ("--load_in_4bit", "--bs", "16", "--cladder_n", "0", "--fmt", "local")
    for m, name in (("q3", "Qwen/Qwen3-8B"), ("llama", "NousResearch/Meta-Llama-3.1-8B-Instruct")):
        def jobs(arm, s):
            d = f"/kaggle/working/results/alltrace_t127_{m}_{arm}_s{s}"
            return [(f"t127_{m}_{arm}_s{s}", name, "alltrace", base + ("--seed", str(s), "--eval_n", "10", "--train_hours", "5.0", "--items_file", f"r127_train_{arm}.jsonl.gz", "--items_sha", sha(f"r127_train_{arm}"))),
                    (f"s127_{m}_{arm}_s{s}", name, "alltrace", base + ("--seed", "0", "--adapter_glob", d + "/adapter/adapter_config.json", "--saved_items", d + "/items_big.csv*", "--pairs_file", "twin_sealed_r126.jsonl", "--pairs_sha", sha("twin_sealed_r126"), "--sets", "main,hard"))]
        for k, s in (("A", 0), ("B", 1)): out[f"R127{k}_{m}"] = {"g": {"0": jobs("branch", s), "1": jobs("length", s)}}
    return {k: repr(v) for k, v in out.items()}


NOTEBOOKS.update(r127())


def r128():
    """Round 128: the corrected adapters of Round 126 on the question sets that Round 126 does not score, inference only. A = local seeds 0 and 1 (stage A of Round 126), B = local seed 2 (stage B), C = direct3 (stage C)."""
    import hashlib, gzip
    f = os.path.join(ROOT, "results", "synth", "twin_sealed_r117.jsonl.gz"); S = hashlib.sha256(gzip.open(f, "rb").read()).hexdigest() if os.path.exists(f) else "missing"; out = {}
    for m, name in (("q3", "Qwen/Qwen3-8B"), ("llama", "NousResearch/Meta-Llama-3.1-8B-Instruct")):
        def job(tag, arm, s, *extra):
            d = f"/kaggle/input/**/alltrace_at126_{m}_{arm}_s{s}"; return (f"{tag}_{m}_{arm}_s{s}", name, "alltrace", ("--load_in_4bit", "--bs", "16", "--seed", "0", "--fmt", "local" if arm == "local" else "direct", "--adapter_glob", d + "/adapter/adapter_config.json") + extra)
        P = lambda arm, s: ("--saved_items", f"/kaggle/input/**/alltrace_at126_{m}_{arm}_s{s}/items_big.csv*", "--pairs_file", "twin_sealed_r117.jsonl", "--pairs_sha", S); C = ("--cladder_from", "440", "--cladder_n", "660")
        sets = lambda arm, s: job("s128", arm, s, *P(arm, s), "--sets", "hard,agree", "--cladder_n", "0"); cl = lambda arm, s: job("c128", arm, s, *C); forced = lambda arm, s: job("f128", arm, s, "--forced", *P(arm, s), "--cladder_n", "0")
        for k, arm in (("A", "local"), ("C", "direct3")): out[f"R128{k}_{m}"] = {"g": {"0": [sets(arm, 0), cl(arm, 0), forced(arm, 0)], "1": [sets(arm, 1), cl(arm, 1)]}}
        out[f"R128B_{m}"] = {"g": {"0": [sets("local", 2)], "1": [cl("local", 2)]}}
    g = os.path.join(ROOT, "results", "synth", "twin_sealed_r126.jsonl.gz"); N = hashlib.sha256(gzip.open(g, "rb").read()).hexdigest() if os.path.exists(g) else "missing"
    for m, name, d in (("llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "alltrace_at_llama_ans"), ("q3", "Qwen/Qwen3-8B", "alltrace_at_q3_ans_s1")):          # the answer-only control, trained before and without the cut token, on the new pairs: 10 minutes each
        out["R128C_llama"]["g"]["1"].append((f"n128_{m}_ans", name, "alltrace", ("--load_in_4bit", "--seed", "0", "--bs", "24", "--fmt", "ans", "--adapter_glob", f"/kaggle/input/**/{d}/adapter/adapter_config.json", "--saved_items", f"/kaggle/input/**/{d}/items_big.csv*", "--pairs_file", "twin_sealed_r126.jsonl", "--pairs_sha", N, "--sets", "main,hard,agree", "--cladder_n", "0")))
    return {k: repr(v) for k, v in out.items()}


NOTEBOOKS.update(r128())
NOTEBOOKS["R125P"] = repr({"g": {"0,1": [(f"s125_{m}", n, "selfsample", ("--k", "8", "--first", "200", "--step", "50", "--hours", "0.7")) for m, n in (("llama", "NousResearch/Meta-Llama-3.1-8B-Instruct"), ("q3", "Qwen/Qwen3-8B"))]}})


for _m, _n in (("q3", "Qwen/Qwen3-8B"), ("llama", "NousResearch/Meta-Llama-3.1-8B-Instruct")):          # Round 129: the model writes its own general conversations
    NOTEBOOKS[f"R129G_{_m}"] = repr({"g": {"0,1": [(f"t129_{_m}", _n, "selftalk", ())]}})
    NOTEBOOKS[f"R129G2_{_m}"] = repr({"g": {"0,1": [(f"t129_{_m}", _n, "selftalk", ("--system", "auto", "--max_ask", "16000") if _m == "llama" else ("--system", "line"))]}})          # the second and last attempt, when the first fails the gate
NOTEBOOKS["R129G3_llama"] = repr({"g": {"0,1": [("t129_llama", "NousResearch/Meta-Llama-3.1-8B-Instruct", "selftalk", ("--saved", "/kaggle/input/**/selftalk_t129_llama/talk.jsonl.gz"))]}})          # the questions of R129G2_llama cut at the first newline, answers written again


def r129():
    """Round 129: the causal questions of `local` mixed 1:1 with the conversations of R129G. A = seeds 0 and 1 trained, seed 0 scored on MATH-500 and on the pairs of Round 126; B = seed 1 scored. Conversations and their sha from the gate (tools/r129_gate.py)."""
    import hashlib, gzip, json
    f, g = os.path.join(ROOT, "results", "synth", "twin_sealed_r126.jsonl.gz"), os.path.join(ROOT, "results", "synth", "r129_gate.json"); out = {}
    if not (os.path.exists(f) and os.path.exists(g)): return out
    P, G = hashlib.sha256(gzip.open(f, "rb").read()).hexdigest(), json.load(open(g)); base = ("--load_in_4bit", "--bs", "16", "--cladder_n", "0", "--fmt", "local")
    for m, name in (("q3", "Qwen/Qwen3-8B"), ("llama", "NousResearch/Meta-Llama-3.1-8B-Instruct")):
        if not G.get(m, {}).get("ok"): continue
        train = lambda s: (f"t129_{m}_mix_s{s}", name, "alltrace", base + ("--seed", str(s), "--eval_n", "10", "--train_hours", "5.5", "--mix_file", f"/kaggle/input/**/selftalk_t129_{m}/talk.jsonl.gz", "--mix_n", "2100", "--mix_sha", G[m]["sha"]))
        math = lambda s, w: (f"m129_{m}_mix_s{s}", name, "math500", ("--file", "math500.jsonl", "--adapter", f"{w}/alltrace_t129_{m}_mix_s{s}/adapter/adapter_config.json", "--hours", "4.6"))
        pairs = lambda s, w: (f"s129_{m}_mix_s{s}", name, "alltrace", base + ("--seed", "0", "--adapter_glob", f"{w}/alltrace_t129_{m}_mix_s{s}/adapter/adapter_config.json", "--saved_items", f"{w}/alltrace_t129_{m}_mix_s{s}/items_big.csv*", "--pairs_file", "twin_sealed_r126.jsonl", "--pairs_sha", P, "--sets", "main,hard,agree"))
        W, I = "/kaggle/working/results", "/kaggle/input/**"
        out[f"R129A_{m}"] = {"train": {"0": [train(0)], "1": [train(1)]}, "score": {"0": [math(0, W)], "1": [pairs(0, W)]}}; out[f"R129B_{m}"] = {"g": {"0": [math(1, I)], "1": [pairs(1, I)]}}
    return {k: repr(v) for k, v in out.items()}


NOTEBOOKS.update(r129())


def module_list():
    """HGCD_MIN=mod1,mod2 builds a notebook with only the modules the entries import at module level (a notebook above about 1.16 MB is refused by Kaggle);
    HGCD_SLIM=1 drops r55_translations; otherwise every module."""
    mn = os.environ.get("HGCD_MIN")
    if mn:
        import ast
        def top(mod):
            t = ast.parse(open(os.path.join(ROOT, "hgcd", f"{mod}.py")).read()); out = set()
            for n in t.body:
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                    continue
                for m in ast.walk(n):
                    if isinstance(m, ast.ImportFrom) and m.level == 1:
                        out |= {m.module.split(".")[0]} if m.module else {a.name for a in m.names}
            return {d for d in out if os.path.exists(os.path.join(ROOT, "hgcd", f"{d}.py"))}
        seen, st = set(), mn.split(",") + ["__init__"]
        while st:
            m = st.pop()
            if m not in seen:
                seen.add(m); st += list(top(m))
        return [x for x in MODULES if x in seen]
    return [x for x in MODULES if x != "r55_translations"] if os.environ.get("HGCD_SLIM") else MODULES


def build(names):
    for name in names:          # only the notebooks named: a rebuild of all would replace notebooks that are registered as committed
        build_one(name, NOTEBOOKS[name])


def build_one(name, phases):
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(INTRO),
             nbf.v4.new_code_cell("!pip -q uninstall -y torchao 2>/dev/null | tail -1\n"
                                  "!pip -q install -U \"transformers>=4.44\" accelerate scikit-learn peft bitsandbytes 2>/dev/null | tail -1\n"
                                  "!pip -q install y0==0.2.11 2>/dev/null | tail -1\n"
                                  + ("!pip -q install vllm 2>&1 | tail -2\n" if name.startswith(VLLM_NOTEBOOKS) else "") +
                                  ("!curl -sL https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl -o math500.jsonl; sha256sum math500.jsonl\n" if name.startswith(("R129A", "R129B")) else "") +
                                  "!nvidia-smi --query-gpu=name,memory.total --format=csv || true"),
             nbf.v4.new_code_cell("import os\nos.makedirs('hgcd', exist_ok=True)\n"
                                  "os.environ.setdefault('HGCD_DATA', os.path.abspath('hgcd_data'))")]
    if name.startswith("R127"):                                                # modules and data in one compressed cell, otherwise above the 1.16 MB limit
        import base64, gzip, lzma
        rd = lambda f: gzip.open(os.path.join(ROOT, "results", "synth", f), "rt").read()
        F = {f"hgcd/{m}.py": open(os.path.join(ROOT, "hgcd", f"{m}.py")).read() for m in module_list()}; F["twin_sealed_r126.jsonl"] = rd("twin_sealed_r126.jsonl.gz"); F["r127_chosen.json"] = lzma.decompress(open(os.path.join(ROOT, "results", "synth", "r127_chosen.json.xz"), "rb").read()).decode()
        blob = base64.b64encode(lzma.compress(json.dumps(F, ensure_ascii=False).encode(), preset=9 | lzma.PRESET_EXTREME)).decode()
        cells.append(nbf.v4.new_code_cell(f"import base64, json, lzma, subprocess, sys\nfor f, t in json.loads(lzma.decompress(base64.b64decode('{blob}'))).items():\n    open(f, 'w', encoding='utf-8', newline='').write(t)\nr = subprocess.run([sys.executable, '-m', 'hgcd.r127data', 'r127_chosen.json', '.'], capture_output=True, text=True); print(r.stdout, r.stderr[-2000:]); assert r.returncode == 0"))
    if name.startswith(("R128", "R129A", "R129B")):                                                # same reason: the modules and the pairs of Round 117 in one compressed cell
        import base64, gzip, lzma
        F = {f"hgcd/{m}.py": open(os.path.join(ROOT, "hgcd", f"{m}.py")).read() for m in module_list()}
        if name.startswith("R128"): F["twin_sealed_r117.jsonl"] = gzip.open(os.path.join(ROOT, "results", "synth", "twin_sealed_r117.jsonl.gz"), "rt").read()
        if name == "R128C_llama" or name.startswith("R129"): F["twin_sealed_r126.jsonl"] = gzip.open(os.path.join(ROOT, "results", "synth", "twin_sealed_r126.jsonl.gz"), "rt").read()
        blob = base64.b64encode(lzma.compress(json.dumps(F, ensure_ascii=False).encode(), preset=9 | lzma.PRESET_EXTREME)).decode()
        cells.append(nbf.v4.new_code_cell(f"import base64, json, lzma\nfor f, t in json.loads(lzma.decompress(base64.b64decode('{blob}'))).items():\n    open(f, 'w', encoding='utf-8', newline='').write(t)"))
    for m in ([] if name.startswith(("R127", "R128", "R129A", "R129B")) else module_list()):   # slim notebook for presets that do not import hgcd.cladder_cls (Kaggle refused a notebook just above 1.16 MB)
        src = open(os.path.join(ROOT, "hgcd", f"{m}.py")).read()
        cells.append(nbf.v4.new_code_cell(f"%%writefile hgcd/{m}.py\n{src}"))
    if name.startswith(("R66", "R68", "R72", "R119_c")):                      # the metadata of the tabular items (258 kB) goes along as a data file
        meta = open(os.path.join(ROOT, "data", "causci", "synthetic_input.json")).read()
        cells.append(nbf.v4.new_code_cell("import os\nos.makedirs('data/causci', exist_ok=True)\n"
                                          f"open('data/causci/synthetic_input.json', 'w').write({meta!r})"))
    if name.startswith(("R119_a", "R121", "R123", "R124")):                                    # the opened Round 117 pairs, unpacked next to the package
        import base64
        blob = base64.b64encode(open(os.path.join(ROOT, "results", "synth", "twin_sealed_r117.jsonl.gz"), "rb").read()).decode()
        cells.append(nbf.v4.new_code_cell(f"import base64, gzip\nopen('twin_sealed_r117.jsonl', 'wb').write(gzip.decompress(base64.b64decode('{blob}')))"))
    if name.startswith(("R126B", "R126C")):                                    # the new sealed pairs and the opened main pairs of Round 117
        import base64
        for f in ("twin_sealed_r126", "twin_main_r117"):
            blob = base64.b64encode(open(os.path.join(ROOT, "results", "synth", f"{f}.jsonl.gz"), "rb").read()).decode()
            cells.append(nbf.v4.new_code_cell(f"import base64, gzip\nopen('{f}.jsonl', 'wb').write(gzip.decompress(base64.b64decode('{blob}')))"))
    if name.startswith("R122"):                                                # pairs that need two adjustment variables
        import base64
        for f in (("r122b_train", "r122b_dev") if name == "R122_pilot2" else ("r122_pilot",)):
            blob = base64.b64encode(open(os.path.join(ROOT, "results", "synth", f"{f}.jsonl.gz"), "rb").read()).decode()
            cells.append(nbf.v4.new_code_cell(f"import base64, gzip\nopen('{f}.jsonl', 'wb').write(gzip.decompress(base64.b64decode('{blob}')))"))
    if name.startswith(("R118", "R120")):                                      # the opened Round 117 questions and the worked examples (150 kB)
        import base64
        blob = base64.b64encode(open(os.path.join(ROOT, "results", "synth", "r118_input.json.gz"), "rb").read()).decode()
        cells.append(nbf.v4.new_code_cell(f"import base64\nopen('r118_input.json.gz', 'wb').write(base64.b64decode('{blob}'))"))
        if name.startswith("R120"): cells.append(nbf.v4.new_code_cell("open('r120_end.json', 'w').write(" + repr(open(os.path.join(ROOT, "results", "synth", "r120_end.json")).read()) + ")"))
    cells.append(nbf.v4.new_code_cell(("import os\n" + CFG_TEMPLATE.format(name=name, phases=phases)).replace("MAX_START_HOURS = 8.5", "MAX_START_HOURS = 9.5" if name.startswith(("R123", "R126", "R127", "R129")) else "MAX_START_HOURS = 8.5")))
    cells.append(nbf.v4.new_markdown_cell("## Run (both GPUs)"))
    cells.append(nbf.v4.new_code_cell(RUN))
    cells.append(nbf.v4.new_markdown_cell("## Results"))
    if "report" in module_list():                                    # a slim notebook has no hgcd.report: the cell failed after all jobs and marked the kernel as an error
        cells.append(nbf.v4.new_code_cell(REPORT))
    cells.append(nbf.v4.new_code_cell(
        "import shutil\n"
        "shutil.make_archive(f'{OUT}_{NOTEBOOK}', 'zip', OUT)\n"
        "print('download:', f'{OUT}_{NOTEBOOK}.zip')"))
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    out = os.path.join(ROOT, "notebooks", f"run_{name}.ipynb")
    nbf.write(nb, out)
    print("wrote", out, len(cells), "cells")


if __name__ == "__main__":
    import sys
    assert sys.argv[1:], "usage: python3 tools/build_notebook.py NAME ..."; build(sys.argv[1:])

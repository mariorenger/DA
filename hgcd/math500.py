"""MATH-500 before and after fine-tuning (docs/VIEC_CAN_LAM.md C.5, the check of J. Chen et al., 2026). One process per condition, 4-bit as in every other run, greedy, no thinking.
Questions are taken in one fixed shuffled order and saved after every block, so that two conditions stopped early still share a random subset. Scored later by tools/score_math500.py."""
import argparse, glob, gzip, hashlib, json, os, random, time
SHA = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"; ASK = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--out", default=""); ap.add_argument("--outdir", default="", help="Round 129, run by the common notebook: the result goes to items.json.gz in this folder"); ap.add_argument("--file"); ap.add_argument("--adapter", default=""); ap.add_argument("--n", type=int, default=500); ap.add_argument("--skip", type=int, default=0, help="questions already answered in an earlier run, in the shuffled order"); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--block", type=int, default=64); ap.add_argument("--budget", type=int, default=2048); ap.add_argument("--hours", type=float, default=1.8); a = ap.parse_args(); T = time.time()
    if a.outdir: os.makedirs(a.outdir, exist_ok=True); a.out = f"{a.outdir}/items.json.gz"
    import torch
    from .lm import LM
    b = open(a.file, "rb").read(); assert hashlib.sha256(b).hexdigest() == SHA; P = [json.loads(l) for l in b.decode().splitlines()]; random.Random(500).shuffle(P); P = P[a.skip:a.n]
    lm = LM(a.model, load_in_4bit=True); path = ""
    if a.adapter:
        from peft import PeftModel
        g = glob.glob(a.adapter, recursive=True); assert len(g) == 1, g; path = os.path.dirname(g[0]); lm.model = PeftModel.from_pretrained(lm.model, path); lm.model.eval()
        w = sum(float(p.abs().sum()) for n, p in lm.model.named_parameters() if "lora_B" in n); assert w > 0; print("adapter", path, "sum of |B|", round(w, 1), flush=True)
    R, bs, worst = [], a.bs, 0.0
    for i in range(0, len(P), a.block):
        if (time.time() - T + worst) / 3600 > a.hours: print("stopped by the time limit after", len(R), flush=True); break
        t = time.time(); B = sorted(P[i:i + a.block], key=lambda p: len(p["problem"])); j = 0
        while j < len(B):
            pr = [lm.prompt([{"role": "user", "content": p["problem"] + ASK}]) for p in B[j:j + bs]]
            try: o = lm.generate(pr, max_new_tokens=a.budget, batch_size=bs, stop=lm.tok.eos_token)
            except torch.cuda.OutOfMemoryError:
                assert bs > 1; torch.cuda.empty_cache(); bs //= 2; print("out of memory, batch", bs, flush=True); continue
            R += [dict(id=p["unique_id"], gold=p["answer"], level=p["level"], subject=p["subject"], raw=x, tokens=len(lm.tok(x).input_ids)) for p, x in zip(B[j:j + bs], o)]; j += bs
        worst = max(worst, time.time() - t); gzip.open(a.out, "wt").write(json.dumps(dict(args=vars(a), adapter=path, items=R))); print(len(R), "questions", round((time.time() - T) / 60), "min", flush=True)

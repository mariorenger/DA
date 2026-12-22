"""Round 108, runs on Kaggle (2 T4, vLLM): K sampled specifications, one greedy, and for a thinking model one long greedy, per prompt. Saves raw text only."""
import base64, gc, gzip, json, os, random, sys, time

MODEL, THINK, OUT, T0 = os.environ["R108_MODEL"], os.environ.get("R108_THINK") == "1", "/kaggle/working/r108_raw.json", time.time()
log = lambda *a: print(f"[{(time.time() - T0) / 60:.1f} min]", *a, flush=True)


def main():
    from transformers import AutoTokenizer
    rows = json.loads(gzip.decompress(base64.b64decode(open("prompts.b64").read())))
    tok, llm = AutoTokenizer.from_pretrained(MODEL), None
    for a, (util, eager) in enumerate(((0.86, False), (0.82, True), (0.76, True))):
        try:
            os.environ["VLLM_PORT"], os.environ["MASTER_PORT"] = str(random.randint(20000, 45000)), str(random.randint(46000, 60000))
            from vllm import LLM
            llm = LLM(model=MODEL, dtype="half", tensor_parallel_size=2, max_model_len=14336, gpu_memory_utilization=util, enforce_eager=eager, seed=0)
            break
        except Exception as e:                                                          # noqa: BLE001
            log("vllm init failed", type(e).__name__, str(e)[:300])
            gc.collect()
            time.sleep(45)
    if llm is None:
        sys.exit(4)
    from vllm import SamplingParams
    has = "enable_thinking" in (tok.chat_template or "")
    text = lambda r, think: tok.apply_chat_template([{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}], tokenize=False, add_generation_prompt=True,
                                                    **({"enable_thinking": think} if has else {}))
    res = {r["id"]: dict(part=r["part"]) for r in rows}
    arms = [("sample", False, dict(n=8, temperature=0.7, top_p=0.95, max_tokens=1200, seed=0)), ("greedy", False, dict(n=1, temperature=0.0, max_tokens=1200))]
    if THINK and has:
        arms.append(("think", True, dict(n=1, temperature=0.0, max_tokens=6000)))
    for name, think, kw in arms:
        for part in ("dev", "test_sealed"):
            R = [r for r in rows if r["part"] == part]
            for s in range(0, len(R), 48):
                B = R[s:s + 48]
                P = [text(r, think) for r in B]
                for r, p, o in zip(B, P, llm.generate(P, SamplingParams(**kw), use_tqdm=False)):
                    res[r["id"]][name] = [[c.text, len(c.token_ids), c.finish_reason] for c in o.outputs]
                    res[r["id"]]["prompt_tokens"] = len(o.prompt_token_ids)
                json.dump(dict(model=MODEL, rows=res), open(OUT, "w"))
                log(name, part, s + len(B), "/", len(R))
    with open(OUT, "rb") as f, gzip.open(OUT + ".gz", "wb") as g:
        g.write(f.read())
    os.remove(OUT)
    log("done")


if __name__ == "__main__":
    main()

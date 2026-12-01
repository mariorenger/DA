"""Round 57 code-path check of hgcd.cladder3 on CPU with a stub LM that answers like a perfect translator and a plain
baseline that is cut in one third of the items. It checks the id hash, forced answers, every pipeline stage, the engine
dispatch and the summary; its numbers are NOT results.  python tools/smoke_r57_stub.py /tmp/r57_stub [arms...]"""
import json, sys
sys.path.insert(0, ".")
import hgcd.cladder3 as C
from hgcd.cladder import load
split = load("test-anticommonsense-v1.5.csv")
ev = split.sample(frac=1.0, random_state=0).head(300).reset_index(drop=True)
GOLD = {r.prompt: (r, C.demo_json3(r, split)) for _, r in ev.iterrows()}

class Tok: chat_template = "{{ enable_thinking }}"
class Stub:
    tok = Tok()
    def __init__(self, *a, **k): pass
    def prompt(self, msgs, thinking=False):
        return json.dumps(msgs[-1]["content"]) + ("<T>" if thinking else "")
    def generate(self, prompts, **k):
        out = []
        for p in prompts:
            q0 = p.replace("<T>", "")
            c, end = json.JSONDecoder().raw_decode(q0)
            if end < len(q0):                      # forced continuation after a cut chain
                out.append(" yes")
                continue
            q = next((q for q in GOLD if q in c), None)
            r, gj = GOLD[q] if q else (None, None)
            if c.startswith(C.QDEF):
                out.append("<think>hmm</think>\n" + r.query_type)
            elif c.startswith(C.INSTR3):
                out.append(json.dumps(gj) if gj else "{}")
            elif "greater" in c and "Translation" in c:
                out.append("<think>x</think> " + (gj or {}).get("yes_if", "greater") if gj else "</think> greater")
            else:
                out.append("<think>long" if r.id % 3 == 0 else "<think>ok</think> Answer: " + ("no" if r.label == "yes" else "yes"))
        return out
C.LM = Stub
sys.argv = ["x", "--model", "stub", "--outdir", sys.argv[1], "--arms", *(sys.argv[2:] or ["plain_think", "pipeline"])]
C.main()

"""Pack results/synth/{train,val}.jsonl.gz into hgcd/synth_data.py (base64) so that a Kaggle notebook, which carries only the python modules, can read them."""
import base64
out = "# Round 82 synthetic data (tools/make_synth_blob.py; generator hgcd/synth.py, seeds 100 and 200)\n"
for n in ("train", "val"):
    out += f"{n.upper()} = '" + base64.b64encode(open(f"results/synth/{n}.jsonl.gz", "rb").read()).decode() + "'\n"
open("hgcd/synth_data.py", "w").write(out)
print(len(out))

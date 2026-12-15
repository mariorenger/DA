"""Kiểm tra code hgcd/reader.py trên CPU với bộ sinh giả (không GPU): các prompt đúng cấu trúc, cột đầu ra có mặt."""
import sys, types
sys.path.insert(0, "/home/user/DA")
import hgcd.reader as R
class FakeGen:
    def __init__(self, *a, **k): pass
    def prompt(self, m, thinking=False): return m[-1]["content"]
    def generate(self, prompts, max_new, **k):
        assert all("engine" in p for p in prompts)
        return [[("The engine says so. Answer: " + ("yes" if "Answer: yes" in p else "no"), 10)] for p in prompts]
R.Gen = FakeGen
sys.argv = ["reader", "--model", "x", "--tag", "nemo", "--outdir", "/tmp/r76smoke", "--n", "60"]
R.main()
import pandas as pd
d = pd.read_csv("/tmp/r76smoke/items.csv"); print(d.columns.tolist()); print((d.read_full == d.verdict).mean(), d.read_value.isna().mean(), d.evidence.notna().sum())

R.TAIL_CHECK = True
sys.argv = ["reader", "--model", "x", "--tag", "phi4", "--outdir", "/tmp/r78smoke", "--n", "80", "--arms", "read_partial"]
R.main()
d = pd.read_csv("/tmp/r78smoke/items.csv"); print("partial items", d.evidence.notna().sum(), d.read_partial.notna().sum())

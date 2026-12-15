"""Đóng gói bản dịch đã lưu (JSON đặc tả của arm Engine) và câu trả lời Suy luận ngắn của bốn mô hình trên 1100 câu chưa dùng
thành hgcd/r76_inputs.py (gzip + base64), để kernel Kaggle của Round 76 đọc lại mà không sinh lại bản dịch.
Chạy một lần, lưu, dùng lại (CLAUDE.md mục 3e)."""
import base64, gzip, json, sys
import pandas as pd
SRC = {"q3-8b": "results/cladder4/confirm_q3-8b/items.csv", "llama": "results/cladder4/confirm_llama/items.csv",
       "granite": "results/cladder4/confirm_granite/items.csv", "nemo": "results/cladder4/confirm_nemo/items.csv", "phi4": "results/cladder4/confirm_phi4/items.csv"}
ids = set(pd.read_csv(SRC["llama"]).id.astype(str))
out = {}
for tag, p in SRC.items():
    d = pd.read_csv(p).drop_duplicates("id")
    d = d[d.id.astype(str).isin(ids)]
    rec = {}
    for r in d.itertuples():
        j0 = None
        try:
            j0 = json.loads(r.ret1_info).get("j0")
        except Exception:
            pass
        rec[str(r.id)] = [j0, r.plain_nothink if isinstance(r.plain_nothink, str) else None, r.label]
    out[tag] = rec
    print(tag, len(rec), sum(v[0] is not None for v in rec.values()))
blob = base64.b64encode(gzip.compress(json.dumps(out).encode(), 9)).decode()
open("hgcd/r76_inputs.py", "w").write("# Round 76 inputs: saved translations and plain-CoT answers (tools/make_r76_inputs.py)\nBLOB = '" + blob + "'\n")
print("bytes", len(blob))

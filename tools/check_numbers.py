"""Kiểm số trong Bảng kết quả chính của báo cáo với các file kết quả đã lưu (chống lệch số giữa bảng và kết quả).
Chạy: python3 tools/check_numbers.py   In OK hoặc LỆCH cho từng số. Lớp quy ước lấy từ results/*/analysis, không tính lại ở đây."""
import re, os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tex = open(f"{R}/paper/report/sec/07_results.tex").read()
fmt = lambda x: f"{x*100:.1f}".replace(".", ",")
def acc(path, col):
    d = pd.read_csv(f"{R}/results/{path}")
    return d[col].mean()
rows = {
    "Suy luận ngắn": [("cladder4/final_q3-8b/merged_items.csv", "plain_nothink_ok"), ("cladder4/dev_q3-8b_all/merged_items.csv", "plain_nothink_ok"), ("cladder4/confirm_q3-8b/items.csv", None), ("cladder4/final_q3-14b/merged_items.csv", "plain_nothink_ok")],
    "Suy nghĩ đầy đủ": [("cladder4/final_q3-8b/merged_items.csv", "plain_think_ok"), ("cladder4/dev_q3-8b_all/merged_items.csv", "plain_think_ok"), None, ("cladder4/final_q3-14b/merged_items.csv", "plain_think_ok")],
    "Suy nghĩ giới hạn": [("cladder4/final_q3-8b/merged_items.csv", "think_cap_ok"), ("cladder4/dev_q3-8b_all/merged_items.csv", "think_cap_ok"), None, ("cladder4/final_q3-14b/merged_items.csv", "think_cap_ok")],
    "Lời giải mẫu văn bản": [("cladder4/final_q3-8b/merged_items.csv", "demo_text_ok"), ("cladder4/dev_q3-8b_all/merged_items.csv", "demo_text_ok"), ("cladder4/confirm_q3-8b/items.csv", "demo_text_ok"), ("cladder4/final_q3-14b/merged_items.csv", "demo_text_ok")],
    "Engine": [("cladder4/final_q3-8b/merged_items.csv", "ret1_ok"), ("cladder4/dev_q3-8b_all/merged_items.csv", "ret1_ok"), ("cladder4/confirm_q3-8b/items.csv", "ret1_ok"), ("cladder4/final_q3-14b/merged_items.csv", "ret1_ok")],
}
bad = 0
for name, cells in rows.items():
    line = [l for l in tex.split("\n") if l.strip().replace("\\textbf{", "").startswith(name)][0]
    nums = re.findall(r"\d+,\d", line.replace("\\textbf{", "").replace("}", ""))
    got = []
    for c in cells:
        if c is None: got.append("--"); continue
        p, col = c
        if col is None: col = "plain_nothink_ok"
        d = pd.read_csv(f"{R}/results/{p}")
        if col not in d:
            col2 = col.replace("_ok", ""); d[col] = (d[col2] == d.label).astype(float) if col2 in d else np.nan
        got.append(fmt(d[col].mean()))
    want = [g for g in got if g != "--"]
    ok = want == nums[:len(want)]
    bad += not ok
    print(("OK   " if ok else "LỆCH "), name, "bảng:", nums[:4], "kết quả:", want)
print("tổng lệch:", bad)

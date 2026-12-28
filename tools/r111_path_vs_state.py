"""Hai cách viết phép tìm kiếm, Round 111 (Qwen3-8B, một lần huấn luyện, 150 cặp phát triển 7 đến 10 biến): ghi từng trạng thái (local) và liệt kê đường gây nhiễu (line)."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from hgcd.localtrace import big_pairs, n_paths
R = "results/localtrace_r111/localtrace_lt_q3_"
def boot(v, n=10000):
    v = np.asarray(v, float); m = v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(1)
    return f"{100*v.mean():5.1f} [{100*np.quantile(m,.025):.1f}; {100*np.quantile(m,.975):.1f}] n={len(v)}"
def boot_graph(v):      # E4a chỉ có 10 đồ thị gốc nên lấy mẫu lại theo đồ thị
    from hgcd.pairs import get_e4a
    g = np.array([str(p["graph_id"]) for p in get_e4a()[:150]]); v = np.asarray(v, float); I = [np.where(g == u)[0] for u in np.unique(g)]
    t = np.array([v[i].sum() for i in I]); c = np.array([len(i) for i in I]); j = np.random.default_rng(0).integers(0, len(I), (10000, len(I))); m = t[j].sum(1) / c[j].sum(1)
    return f"{100*v.mean():5.1f} [{100*np.quantile(m,.025):.1f}; {100*np.quantile(m,.975):.1f}] n={len(v)}, {len(I)} đồ thị"
def pair(m, s):
    b = pd.read_csv(f"{R}{m}_h/items_{s}.csv.gz").ok.to_numpy(bool); k = len(b) // 2; return b[:k] & b[k:]
for s, name in (("e4a", "đồ thị 4 đến 6 biến (E4a)"), ("big", "đồ thị 7 đến 10 biến"), ("gold", "7 đến 10 biến, đồ thị chép sẵn đúng")):
    a, b = pair("local", s), pair("line", s); B = boot_graph if s == "e4a" else boot; print(name); print("  ghi trạng thái ", B(a)); print("  liệt kê đường  ", B(b)); print("  hiệu           ", B(a * 1. - b * 1.))
P = big_pairs(150, 9102); a, b = pair("local", "big"), pair("line", "big"); k = np.array([max(n_paths(p["prompt_a"]), n_paths(p["prompt_b"])) for p in P])
for lo, hi in ((0, 1), (2, 3), (4, 99)):
    i = (k >= lo) & (k <= hi)
    if i.sum(): print(f"số đường gây nhiễu nhiều nhất trong cặp {lo}-{hi}: trạng thái {boot(a[i])}, liệt kê {boot(b[i])}")

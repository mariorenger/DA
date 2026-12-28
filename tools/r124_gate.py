"""Cổng CPU của Round 124: lời giải liệt kê đường (paths) phải cho cùng kết luận với lời giải ghi trạng thái (local) và không dài quá giới hạn."""
import sys; sys.path.insert(0, ".")
import json, gzip, numpy as np
from hgcd import alltrace as A
def both(f):
    s = A.search; a = f(); A.search = A.path_list
    try: b = f()
    finally: A.search = s
    return a, b
P, Q = both(lambda: A.twins(120, 777, (7, 8, 9), True, 2)); S, U = both(lambda: A.generate(1500, 778)); M, N = both(lambda: A.methods(200, 779))
assert not any("Queue:" in x["local"] for I in (U, N) for x in I) and not any("Path 1:" in x["local"] for I in (S, M) for x in I)      # no state format left in the paths arm, in any type of question
one = lambda P: [p[k] for p in P for k in "ab"]
for name, a, b in (("cặp 7 đến 9 biến", one(P), one(Q)), ("câu huấn luyện", S, U), ("câu chọn phương pháp", M, N)):
    assert len(a) == len(b); same = np.mean([x["prompt"] == y["prompt"] and x["label"] == y["label"] and x["rule"] == y["rule"] and x["direct"] == y["direct"] for x, y in zip(a, b)])
    la, lb = [np.array([len(x["local"]) for x in I]) for I in (a, b)]; print(f"{name}: n {len(a)}, cùng đề, công thức và đáp án {100*same:.1f}%; ký tự trung vị {np.median(la):.0f} và {np.median(lb):.0f}, phân vị 95 {np.quantile(la,.95):.0f} và {np.quantile(lb,.95):.0f}, dài nhất {la.max()} và {lb.max()}")
if len(sys.argv) > 1: x, y = one(P)[int(sys.argv[1])], one(Q)[int(sys.argv[1])]; print(x["local"], "\n-----\n", y["local"])

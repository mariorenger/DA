"""Round 67: định tuyến đáp án dự phòng theo cờ từ chối của engine (CPU, đã đăng ký trong REVIEW.md)."""
import sys, numpy as np, pandas as pd
rng = np.random.default_rng(0)
def run(path):
    d = pd.read_csv(path).dropna(subset=["plain_think_ok", "ret1_ok"]).reset_index(drop=True)
    ans = d.ret1_raw.notna().values
    m1 = d.ret1_ok.values.astype(float)
    b2 = d.plain_think_ok.values.astype(float)
    routed = np.where(ans, m1, b2)
    n = len(d); diff = routed - m1
    # bootstrap theo câu và theo cụm câu chuyện
    bi = [rng.integers(0, n, n) for _ in range(3000)]
    ci_item = np.percentile([diff[i].mean() for i in bi], [2.5, 97.5]) * 100
    g = {s: np.where(d.story_id.values == s)[0] for s in d.story_id.unique()}
    keys = list(g)
    cl = []
    for _ in range(3000):
        pick = rng.choice(len(keys), len(keys)); idx = np.concatenate([g[keys[p]] for p in pick]); cl.append(diff[idx].mean())
    ci_cl = np.percentile(cl, [2.5, 97.5]) * 100
    # định tuyến ngẫu nhiên cùng tỷ lệ
    k = int((~ans).sum()); rs = []
    for _ in range(1000):
        sel = rng.choice(n, k, replace=False); r = m1.copy(); r[sel] = b2[sel]; rs.append(r.mean())
    tok_m1 = d.tok_ret1.mean(); tok_b2 = d.tok_plain_think.mean()
    tok_route = (d.tok_ret1 + np.where(ans, 0, d.tok_plain_think)).mean()
    print(f"{path}: n={n}, engine trả lời {ans.mean()*100:.1f}%")
    print(f"  M1 {m1.mean()*100:.2f}  routed {routed.mean()*100:.2f}  hiệu {diff.mean()*100:+.2f}  CI theo câu [{ci_item[0]:+.2f},{ci_item[1]:+.2f}]  CI theo cụm [{ci_cl[0]:+.2f},{ci_cl[1]:+.2f}]")
    print(f"  cặp lệch: B2 đúng B1/M1 sai {(diff>0).sum()}, ngược lại {(diff<0).sum()}")
    print(f"  ngẫu nhiên cùng tỷ lệ: {np.mean(rs)*100:.2f}  routed trừ ngẫu nhiên {(routed.mean()-np.mean(rs))*100:+.2f}")
    print(f"  token: M1 {tok_m1:.0f}, B2 {tok_b2:.0f}, routed {tok_route:.0f} ({tok_route/tok_b2:.2f} của B2)")
for p in sys.argv[1:]: run(p)

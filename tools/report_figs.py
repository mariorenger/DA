"""Các hình dữ liệu của báo cáo (vector PDF), vẽ từ các file kết quả đã lưu. Chạy: python3 tools/report_figs.py
Quy tắc (xem paper/report/FIGURES.md): kích thước in thật (toàn trang 16,9 cm, nửa trang 8,2 cm), phông Latin Modern như văn bản,
cỡ chữ 7 đến 8 pt, một màu cố định cho mỗi hệ thống (tools/figstyle.py), không để chữ giải thích trong hình."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import figstyle as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(R, "paper", "report", "figs")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
FULL, HALF = F.W_FULL, F.W_HALF - 0.02 / 2.54      # 16,9 cm và 8,2 cm trừ một chút để vừa minipage 0,485


def ci(x, B=4000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    m = rng.choice(x, (B, len(x))).mean(1)
    return x.mean() * 100, np.percentile(m, 2.5) * 100, np.percentile(m, 97.5) * 100


def load(p):
    return pd.read_csv(os.path.join(R, "results", "cladder4", p, "merged_items.csv"))


def save(fig, name):
    import figstyle; figstyle.save_pdf(fig, f"{OUT}/{name}.pdf"); plt.close(fig)


ARMS = [("plain_nothink", "Suy luận ngắn"), ("think_cap", "Suy nghĩ giới hạn"), ("plain_think", "Suy nghĩ đầy đủ"), ("demo_text", "Lời giải mẫu văn bản"), ("ret1", "Engine")]
col = F.SYSTEM_COLOR

# Hình: độ đúng theo token, hai mô hình
fig, ax = plt.subplots(1, 2, figsize=(FULL, 6.2 / 2.54), sharey=True)
for a, (path, title) in zip(ax, [("final_q3-8b", "Qwen3-8B, 1319 câu"), ("final_q3-14b", "Qwen3-14B AWQ, 440 câu")]):
    d = load(path)
    for k, lab in ARMS:
        if f"{k}_ok" not in d or f"tok_{k}" not in d: continue
        m, lo, hi = ci(d[f"{k}_ok"]); t = d[f"tok_{k}"].mean()
        a.errorbar(t, m, yerr=[[m - lo], [hi - m]], fmt="o", color=col[lab], ms=4.5, capsize=2, lw=1.0, label=lab)
    a.set_title(title, fontsize=F.FS, color=F.NAVY); a.set_xlabel("Token sinh ra mỗi câu"); a.grid(alpha=.6)
ax[0].set_ylabel("Độ đúng (%)"); ax[0].set_xlim(300, 2900); ax[1].set_xlim(300, 1900)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(.5, -0.01), handletextpad=0.2, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.09, 1, 1)); save(fig, "acc_vs_tokens")

# Hình: theo loại truy vấn, 8B
d = load("final_q3-8b")
types = [t for t in ["backadj", "collider_bias", "ett", "nie", "det-counterfactual", "nde", "marginal", "correlation", "exp_away", "ate"] if t in set(d.query_type)]
fig, ax = plt.subplots(figsize=(FULL, 6.0 / 2.54)); w = 0.2
for i, (k, lab) in enumerate([a for a in ARMS if a[0] in ("plain_nothink", "plain_think", "demo_text", "ret1")]):
    v = [d[d.query_type == t][f"{k}_ok"].mean() * 100 for t in types]
    ax.bar(np.arange(len(types)) + (i - 1.5) * w, v, w, label=lab, color=col[lab])
ax.set_xticks(range(len(types))); ax.set_xticklabels([t.replace("_", "\n").replace("det-counterfactual", "det-\ncounterf.") for t in types])
ax.set_ylabel("Độ đúng (%)"); ax.set_ylim(30, 105); ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.2))
ax.grid(axis="y", alpha=.6); fig.tight_layout(); save(fig, "by_query_type")

# Hình: theo câu chuyện, engine trừ suy nghĩ đầy đủ
d = d.dropna(subset=["plain_think_ok", "ret1_ok"]).copy(); d["diff"] = (d.ret1_ok - d.plain_think_ok) * 100
g = d.groupby("story_id")["diff"].agg(["mean", "size", "std"]).sort_values("mean")
se = g["std"] / np.sqrt(g["size"]); tot = d["diff"].mean()
grp = {s: v["diff"].values for s, v in d.groupby("story_id")}
bs = [np.concatenate([grp[s] for s in rng.choice(list(grp), len(grp))]).mean() for _ in range(3000)]
lo, hi = np.percentile(bs, [2.5, 97.5])
fig, ax = plt.subplots(figsize=(HALF, 9.0 / 2.54)); y = np.arange(len(g))
ax.axvspan(lo, hi, color=F.BLUE_F, lw=0); ax.axvline(tot, color=F.NAVY, lw=1.0); ax.axvline(0, color=F.MID, lw=.7)
ax.errorbar(g["mean"], y, xerr=1.96 * se, fmt="none", ecolor=F.GREY, lw=.8)
ax.scatter(g["mean"], y, s=6 + g["size"] * .35, c=[F.LEAF if v > 0 else F.RUST for v in g["mean"]], zorder=3)
ax.set_yticks(y); ax.set_yticklabels(g.index, fontsize=F.FS_MIN); ax.set_xlabel("Engine trừ suy nghĩ đầy đủ (điểm)")
ax.grid(axis="x", alpha=.6); fig.tight_layout(); save(fig, "story_forest")
print(f"forest: tổng {tot:+.2f}, khoảng theo cụm [{lo:+.2f}, {hi:+.2f}]")

# Hình: đường cong số lời giải mẫu
dd = pd.read_csv(os.path.join(R, "results", "cladder4", "dev_q3-8b_s2_demos", "items.csv"))
fig, ax = plt.subplots(figsize=(HALF, 5.6 / 2.54)); xs, ms, los, his = [], [], [], []
for k, n in [("ret_d0", 0), ("ret_d1", 1), ("ret_d2", 2)]:
    m, lo_, hi_ = ci(dd[f"{k}_ok"]); xs.append(n); ms.append(m); los.append(m - lo_); his.append(hi_ - m)
ax.errorbar(xs, ms, yerr=[los, his], fmt="o-", color=F.NAVY, capsize=3, lw=1.2, ms=4)
b = ci(dd["plain_nothink_ok"])[0]; ax.axhline(b, color=F.GREY, ls="--", lw=.9)
ax.set_xticks([0, 1, 2]); ax.set_xlim(-0.2, 2.2); ax.set_xlabel("Số lời giải mẫu có chú thích"); ax.set_ylabel("Độ đúng (%)"); ax.grid(alpha=.6)
ax.text(0.5, b - .5, "Suy luận ngắn", fontsize=F.FS_MIN, color=F.MID, ha="center", va="top"); fig.tight_layout(); save(fig, "demo_curve")

# Hình: thành phần sai đầu tiên của bản dịch (79 câu sai trên 874 câu)
fig, ax = plt.subplots(figsize=(HALF, 5.6 / 2.54))
lab = ["Đồ thị", "Loại truy vấn", "Chiều", "Xác suất", "Không sai"]; val = [38, 14, 5, 5, 17]
ax.barh(lab[::-1], val[::-1], color=[F.GREY, F.RUST, F.RUST, F.RUST, F.NAVY], height=0.65)
for i, v in enumerate(val[::-1]): ax.text(v + .6, i, str(v), va="center", fontsize=F.FS_MIN)
ax.set_xlabel("Số câu trong 79 câu sai"); ax.set_xlim(0, 44); fig.tight_layout(); save(fig, "error_components")

# Hình: trần của bộ ước lượng và sàn, CauSciBench
meth = ["ols", "rdd", "matching", "did", "iv", "front-door"]; n = [20, 20, 20, 31, 37, 15]; ok = [20, 19, 19, 28, 23, 1]; fl = [70, 0, 15, 25.8, 27, 0]
fig, ax = plt.subplots(figsize=(HALF, 5.8 / 2.54)); x = np.arange(len(meth))
ax.bar(x - .2, [o / m * 100 for o, m in zip(ok, n)], .38, color=F.NAVY, label="Trần: đặc tả đúng")
ax.bar(x + .2, fl, .38, color=F.SAND_F, edgecolor=F.RUST, lw=.8, label="Sàn: hiệu hai nhóm")
ax.set_xticks(x); ax.set_xticklabels([f"{m}\n{o}/{k}" for m, o, k in zip(meth, ok, n)])
ax.set_ylabel("Đúng trong 5% (%)"); ax.set_ylim(0, 120); ax.legend(frameon=False, ncol=2, loc="upper center"); ax.grid(axis="y", alpha=.6)
fig.tight_layout(); save(fig, "causci_ceiling")

# Hình: dữ liệu bảng theo phương pháp (results/causci/report_q3-8b)
dd = pd.read_csv(os.path.join(R, "results", "causci", "report_q3-8b", "items.csv.gz"))
meths = ["ols", "matching", "rdd", "did", "iv", "frontdoor"]; labs = ["ols", "matching", "rdd", "did", "iv", "front-door"]
fig, ax = plt.subplots(figsize=(FULL, 5.4 / 2.54)); x = np.arange(len(meths)); w = .26
for i, (k, lab) in enumerate([("pot", "Chương trình một mẫu"), ("spec", "Đặc tả và engine"), ("spec_v", "Đặc tả, bộ kiểm và engine")]):
    v = [dd[dd.method == m][f"{k}_ok"].astype(float).mean() * 100 for m in meths]
    ax.bar(x + (i - 1) * w, v, w, label=lab, color=col[lab])
ax.set_xticks(x); ax.set_xticklabels([f"{l}, {(dd.method == m).sum()} mục" for l, m in zip(labs, meths)])
ax.set_ylabel("Đúng trong 5% (%)"); ax.set_ylim(0, 118); ax.legend(frameon=False, ncol=3, loc="upper center"); ax.grid(axis="y", alpha=.6)
fig.tight_layout(); save(fig, "causci_r68")

# Hình: probe theo lớp
lay = [12, 16, 20, 24, 28, 32, 36]; acc = [51.7, 52.7, 53.5, 58.5, 62.3, 63.4, 61.1]
fig, ax = plt.subplots(figsize=(HALF, 5.6 / 2.54))
ax.plot(lay, acc, "o-", color=F.NAVY, lw=1.2, ms=3.5)
for y_, lab, c_, va_, dy in [(54.4, "Đáp án nói ra", F.GREY, "bottom", .7), (75.4, "Bộ phân loại bề mặt", F.GOLD, "top", -.7), (78.3, "Suy nghĩ đầy đủ", F.SLATE, "bottom", .7), (85.2, "Engine", F.LEAF, "bottom", .7)]:
    ax.axhline(y_, color=c_, ls="--", lw=.8); ax.text(11.6, y_ + dy, lab, fontsize=F.FS_MIN, color=c_, va=va_, ha="left")
ax.text(36.4, 63.4 - 1.2, "Probe", fontsize=F.FS_MIN, color=F.NAVY, ha="left", va="top")
ax.set_xlim(11, 40); ax.set_xticks(lay); ax.set_xlabel("Lớp của Qwen3-8B"); ax.set_ylabel("Độ đúng trên dev (%)"); ax.set_ylim(48, 90); ax.grid(alpha=.6)
fig.tight_layout(); save(fig, "probe_layers")
print("ok")

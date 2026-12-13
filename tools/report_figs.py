"""Vẽ các hình dữ liệu của báo cáo chi tiết (vector PDF) từ các file kết quả đã lưu.
Chạy: python3 tools/report_figs.py  (CPU, vài giây). Hai hình lấy số từ REVIEW.md được ghi rõ nguồn."""
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(R, "paper", "report", "figs")
os.makedirs(OUT, exist_ok=True)
NAVY, RUST, LEAF, GREY, SKY, SAND, MID = "#1F3A5F", "#9A3412", "#2F6B3A", "#9CA3AF", "#DCE7F3", "#FBEAD9", "#6B7280"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MID, "axes.labelcolor": "#1F2937", "xtick.color": MID, "ytick.color": MID,
                     "mathtext.fontset": "cm", "pdf.fonttype": 42})
rng = np.random.default_rng(0)

def ci(x, B=4000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    m = rng.choice(x, (B, len(x))).mean(1)
    return x.mean() * 100, np.percentile(m, 2.5) * 100, np.percentile(m, 97.5) * 100

def load(p):
    return pd.read_csv(os.path.join(R, "results", "cladder4", p, "merged_items.csv"))

ARMS = [("plain_nothink", "CoT không thinking", GREY), ("think_cap", "Thinking cùng chi phí", "#B8860B"),
        ("plain_think", "Thinking", MID), ("demo_text", "Lời giải mẫu văn bản", RUST), ("ret1", "Engine, một bản dịch", NAVY)]

# Hình 1: độ đúng theo token, hai mô hình
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for a, (path, title) in zip(ax, [("final_q3-8b", "Qwen3-8B, 1319 câu"), ("final_q3-14b", "Qwen3-14B AWQ, 440 câu")]):
    d = load(path)
    for k, lab, c in ARMS:
        if f"{k}_ok" not in d or f"tok_{k}" not in d: continue
        m, lo, hi = ci(d[f"{k}_ok"]); t = d[f"tok_{k}"].mean()
        a.errorbar(t, m, yerr=[[m - lo], [hi - m]], fmt="o", color=c, ms=6, capsize=2, lw=1.2)
        a.errorbar([], [], fmt="o", color=c, label=lab, ms=6) if a is ax[0] else None
    a.set_title(title, fontsize=9, color=NAVY); a.set_xlabel("Token sinh ra mỗi câu"); a.grid(alpha=.25, lw=.5)
ax[0].set_ylabel("Độ đúng (%)"); ax[0].set_xlim(300, 2900); ax[1].set_xlim(300, 1900)
h, l = ax[0].get_legend_handles_labels(); h = [x[0] if isinstance(x, tuple) else x for x in h]
fig.legend(h, l, ncol=5, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(.5, -0.01), handletextpad=0.2, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{OUT}/acc_vs_tokens.pdf"); plt.close(fig)

# Hình 2: theo loại truy vấn, 8B
d = load("final_q3-8b")
order = d.groupby("query_type")["ret1_ok"].size().sort_values(ascending=False).index
types = ["backadj", "collider_bias", "ett", "nie", "det-counterfactual", "nde", "marginal", "correlation", "exp_away", "ate"]
types = [t for t in types if t in set(d.query_type)]
fig, ax = plt.subplots(figsize=(7.2, 3.1)); w = 0.2
for i, (k, lab, c) in enumerate([a for a in ARMS if a[0] in ("plain_nothink", "plain_think", "demo_text", "ret1")]):
    v = [d[d.query_type == t][f"{k}_ok"].mean() * 100 for t in types]
    ax.bar(np.arange(len(types)) + (i - 1.5) * w, v, w, label=lab, color=c)
ax.set_xticks(range(len(types))); ax.set_xticklabels([t.replace("_", "\n").replace("det-counterfactual", "det-\ncounterf.") for t in types], fontsize=7)
ax.set_ylabel("Độ đúng (%)"); ax.set_ylim(30, 105); ax.legend(ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.18))
ax.grid(axis="y", alpha=.25, lw=.5); fig.tight_layout(); fig.savefig(f"{OUT}/by_query_type.pdf"); plt.close(fig)

# Hình 3: rừng theo câu chuyện, engine trừ thinking, CI bootstrap theo cụm câu chuyện cho giá trị tổng
d = d.dropna(subset=["plain_think_ok", "ret1_ok"]).copy(); d["diff"] = (d.ret1_ok - d.plain_think_ok) * 100
g = d.groupby("story_id")["diff"].agg(["mean", "size", "std"]).sort_values("mean")
se = g["std"] / np.sqrt(g["size"])
stories = d.story_id.unique()
tot = d["diff"].mean()
bsamp = []
grp = {s: v["diff"].values for s, v in d.groupby("story_id")}
for _ in range(3000):
    pick = rng.choice(list(grp), len(grp)); bsamp.append(np.concatenate([grp[s] for s in pick]).mean())
lo, hi = np.percentile(bsamp, [2.5, 97.5])
fig, ax = plt.subplots(figsize=(5.6, 4.4))
y = np.arange(len(g))
ax.axvspan(lo, hi, color=SKY, alpha=.8, lw=0); ax.axvline(tot, color=NAVY, lw=1.2); ax.axvline(0, color=MID, lw=.8)
ax.errorbar(g["mean"], y, xerr=1.96 * se, fmt="none", ecolor=GREY, lw=1)
ax.scatter(g["mean"], y, s=10 + g["size"] * .5, c=[LEAF if v > 0 else RUST for v in g["mean"]], zorder=3)
ax.set_yticks(y); ax.set_yticklabels(g.index, fontsize=7); ax.set_xlabel("Engine trừ thinking (điểm phần trăm)")
ax.text(0.98, 0.04, f"tổng {tot:+.1f}\nkhoảng theo cụm [{lo:+.1f}, {hi:+.1f}]", fontsize=7, color=NAVY, va="bottom", ha="right", transform=ax.transAxes)
ax.grid(axis="x", alpha=.25, lw=.5); fig.tight_layout(); fig.savefig(f"{OUT}/story_forest.pdf"); plt.close(fig)

# Hình 4: đường cong lượng lời giải mẫu
dd = pd.read_csv(os.path.join(R, "results", "cladder4", "dev_q3-8b_s2_demos", "items.csv"))
fig, ax = plt.subplots(figsize=(3.6, 2.8)); xs, ms, los, his = [], [], [], []
for k, n in [("ret_d0", 0), ("ret_d1", 1), ("ret_d2", 2)]:
    m, lo_, hi_ = ci(dd[f"{k}_ok"]); xs.append(n); ms.append(m); los.append(m - lo_); his.append(hi_ - m)
ax.errorbar(xs, ms, yerr=[los, his], fmt="o-", color=NAVY, capsize=3, lw=1.4)
ax.axhline(ci(dd["plain_nothink_ok"])[0], color=GREY, ls="--", lw=1); ax.text(2.3, ci(dd["plain_nothink_ok"])[0] + .5, "CoT không thinking", fontsize=7, color=MID, ha="right"); ax.set_xlim(-0.2, 2.35)
ax.set_xticks([0, 1, 2]); ax.set_xlabel("Số lời giải mẫu có chú thích"); ax.set_ylabel("Độ đúng (%)"); ax.grid(alpha=.25, lw=.5)
fig.tight_layout(); fig.savefig(f"{OUT}/demo_curve.pdf"); plt.close(fig)

# Hình 5: thành phần sai đầu tiên của bản dịch (REVIEW.md, phân tích lỗi bước dịch, 79 câu sai trên 874 câu)
fig, ax = plt.subplots(figsize=(3.8, 2.4))
lab = ["Đồ thị", "Loại truy vấn", "Chiều", "Xác suất", "Không sai\n(khoảng trống engine)"]; val = [38, 14, 5, 5, 17]
ax.barh(lab[::-1], val[::-1], color=[GREY, RUST, RUST, RUST, NAVY]); [ax.text(v + .6, i, str(v), va="center", fontsize=8) for i, v in enumerate(val[::-1])]
ax.set_xlabel("Số câu trong 79 câu sai"); fig.tight_layout(); fig.savefig(f"{OUT}/error_components.pdf"); plt.close(fig)

# Hình 6: trần engine và sàn trên CauSciBench synthetic (worklog 12/12; tools/case_study/ceil_causci.py, floor_causci.py)
meth = ["ols", "rdd", "matching", "did", "iv", "front-door"]; n = [20, 20, 20, 31, 37, 15]; ok = [20, 19, 19, 28, 23, 1]
fl = [70, 0, 15, 25.8, 27, 0]
fig, ax = plt.subplots(figsize=(4.6, 2.8)); x = np.arange(len(meth))
ax.bar(x - .2, [o / m * 100 for o, m in zip(ok, n)], .4, color=NAVY, label="Trần: đặc tả đúng, engine")
ax.bar(x + .2, fl, .4, color=SAND, edgecolor=RUST, label="Sàn: hiệu hai nhóm")
ax.set_xticks(x); ax.set_xticklabels([f"{m}\n{o}/{k}" for m, o, k in zip(meth, ok, n)], fontsize=7)
ax.set_ylabel("Đúng trong 5% (%)"); ax.set_ylim(0, 118); ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center"); ax.grid(axis="y", alpha=.25, lw=.5)
fig.tight_layout(); fig.savefig(f"{OUT}/causci_ceiling.pdf"); plt.close(fig)
print("ok", os.listdir(OUT))

# Hình 7: kết quả R68 theo phương pháp (results/causci/report_q3-8b/items.csv.gz)
import gzip
dd = pd.read_csv(os.path.join(R, "results", "causci", "report_q3-8b", "items.csv.gz"))
meths = ["ols", "matching", "rdd", "did", "iv", "frontdoor"]; labs = ["ols", "matching", "rdd", "did", "iv", "front-door"]
fig, ax = plt.subplots(figsize=(6.4, 3.0)); x = np.arange(len(meths)); w = .26
for i, (k, lab, c) in enumerate([("pot", "Program-of-Thought", GREY), ("spec", "Đặc tả rồi engine", "#7B93B5"), ("spec_v", "Đặc tả, bộ kiểm, engine", NAVY)]):
    v = [dd[dd.method == m][f"{k}_ok"].astype(float).mean() * 100 for m in meths]
    ax.bar(x + (i - 1) * w, v, w, label=lab, color=c)
ax.set_xticks(x); ax.set_xticklabels([f"{l}\n{(dd.method == m).sum()} mục" for l, m in zip(labs, meths)], fontsize=7)
ax.set_ylabel("Đúng trong 5% (%)"); ax.set_ylim(0, 118); ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center"); ax.grid(axis="y", alpha=.25, lw=.5)
fig.tight_layout(); fig.savefig(f"{OUT}/causci_r68.pdf"); plt.close(fig)

# Hình 8: probe theo lớp (results/probe/q3-8b/analysis.txt)
lay = [12, 16, 20, 24, 28, 32, 36]; acc = [51.7, 52.7, 53.5, 58.5, 62.3, 63.4, 61.1]
fig, ax = plt.subplots(figsize=(5.6, 3.0))
ax.plot(lay, acc, "o-", color=NAVY, lw=1.6, label="Probe trên hidden state")
for y_, lab, c_ in [(54.4, "Đáp án nói ra", GREY), (75.4, "Bộ phân loại bề mặt", "#B8860B"), (78.3, "Suy nghĩ đầy đủ", MID), (85.2, "Engine", LEAF)]:
    ax.axhline(y_, color=c_, ls="--", lw=1); ax.text(36.4, y_, lab, fontsize=7, color=c_, va="center", ha="left")
ax.set_xlim(11, 44); ax.set_xticks(lay); ax.set_xlabel("Lớp của Qwen3-8B"); ax.set_ylabel("Độ đúng trên dev (%)"); ax.set_ylim(48, 90)
ax.legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(0.78, 0.02)); ax.grid(alpha=.25, lw=.5)
fig.tight_layout(); fig.savefig(f"{OUT}/probe_layers.pdf"); plt.close(fig)

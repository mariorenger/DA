"""Draw the result figures as TikZ from the saved numbers, so that no value is typed by hand.
fig_c_ketqua: pair accuracy from results/master.csv. fig_c_babuoc: the three steps, from tools/r118_steps.py on the main pairs.
Usage: python3 tools/make_figs.py"""
import csv, re, subprocess, sys; sys.path[:0] = ["tools", "."]
import stage3_runs as S3
NEW = S3.which() == "new"      # corrected runs: the new sealed pairs (results/sealed_r126.csv), all trainings together in the three steps
O = "slides/figs/"; M = {"q3": "Qwen3-8B", "llama": "Llama-3.1-8B"}; vn = lambda v, k=0: f"{v:.{k}f}".replace(".", "{,}")
A = [("local", "viết tìm kiếm", "hMH"), ("direct3", "nêu thẳng công thức", "hSai"), ("ans", "chỉ đáp án", "hXam"), ("cot", "chưa fine-tune", "hMuc")]
def dot(x, lo, hi, y, c, X, dy=0): return (f"\\draw[{c}, line width=1.3pt] ({X(lo):.2f},{y})--({X(hi):.2f},{y}); " if lo is not None else "") + f"\\fill[white] ({X(x):.2f},{y}) circle[radius=0.125]; \\fill[{c}] ({X(x):.2f},{y}) circle[radius=0.095]; "
T = {(r["model"], r["method"] + (f"_s{r['seed']}" if NEW and r["seed"] not in ("", "0") else ""), r["dataset"]): r for r in csv.DictReader(open("results/sealed_r126.csv" if NEW else "results/master.csv"))}
if NEW: A = A[:3]
L = ["% Sinh bởi tools/make_figs.py từ " + ("results/sealed_r126.csv" if NEW else "results/master.csv") + ". Không sửa tay.", "\\begin{tikzpicture}[hinh]"]
use = A; RUNS = dict(local=("local", "local_s1", "local_s2"), direct3=("direct3", "direct3_s1")); low = 0; inner, gap = 0.31, 0.5   # one line per training run
for p, (d, t) in enumerate((("main", "(a) Cặp chính"), ("hard", "(b) Cặp khó"))):
    x0 = 4.75 + p * 6.15; X = lambda v: x0 + v * 0.0535; y = 0.0; body = []
    for m in M:
        if not p: body.append(f"\\node[anchor=west, inner sep=0pt] at (0,{y - 1.7:.2f}) {{\\textbf{{{M[m]}}}}};")
        for a, n, c in use:
            K = RUNS.get(a, (a,)); y0 = y
            for i, k in enumerate(K):
                r = T[m, k, d]; v, lo, hi = (float(r[q]) for q in ("value", "low", "high")); y = y0 - inner * i
                body.append(dot(v, lo, hi, round(y, 2), c, X) + f"\\node[anchor=west, font=\\hc\\bfseries, inner sep=1.5pt, fill=white] at ({X(hi) + 0.08:.2f},{y:.2f}) {{{vn(v)}}};")
            if not p: body.append(f"\\node[anchor=east, font=\\hcn, inner sep=0pt] at (4.6,{(y0 + y) / 2:.2f}) {{{n}}};")
            y -= gap
        y -= 0.42
    low = y + 0.6
    L.append(f"\\node[de] at ({x0},0.75) {{{t}{', bộ xác nhận' if NEW else ''}}};"); L += [f"\\draw[hNhat, line width=0.7pt] ({X(v):.2f},0.35)--({X(v):.2f},{low:.2f}); \\node[phu, below] at ({X(v):.2f},{low:.2f}) {{{v}}};" for v in (0, 50, 100)]
    if NEW: c = float(T["q3", "chooser", d]["value"]); L.append(f"\\draw[hMuc, densely dotted, line width=0.9pt] ({X(c):.2f},0.35)--({X(c):.2f},{low:.2f}); \\node[phu, below] at ({X(c):.2f},{low:.2f}) {{bộ chọn\\\\[-2pt]{vn(c)}}};")
    L.append(f"\\draw[hXam, dashed, line width=0.6pt] ({X(25):.2f},0.35)--({X(25):.2f},{low:.2f}); \\node[phu, below] at ({X(25):.2f},{low:.2f}) {{ngẫu nhiên\\\\[-2pt]25}};"); L += body
open(O + "fig_c_ketqua.tex", "w").write("\n".join(L + ["\\end{tikzpicture}"]) + "\n")
# the first set of r118_steps.py: main, or sealed_main for the corrected runs
s = subprocess.run([sys.executable, "tools/r118_steps.py"], capture_output=True, text=True).stdout.split("hard, 200")[0]; F = r"([\d.]+) \[([\d.]+), ([\d.]+)\]"
G = {}
for l in s.split("\n"):
    k = re.match(r"\s*(q3|llama) (direct3|local) " + ("all" if NEW else "s0") + r"\b", l)
    if k: v = [tuple(map(float, z)) for z in re.findall(F, l)]; G[k[1], k[2]] = (v[0], v[2], v[3])
L = ["% Sinh bởi tools/make_figs.py từ tools/r118_steps.py, cặp chính" + (" niêm phong của Round 126, mọi lần huấn luyện gộp" if NEW else "") + ". Không sửa tay.", "\\begin{tikzpicture}[hinh]"]; Y = lambda v: (v - 40) * 0.055; use = A[:2]
for p, m in enumerate(M):
    x0 = 0.9 + p * 8.4; L.append(f"\\node[de] at ({x0 - 0.9},4.05) {{({'ab'[p]}) {M[m]}}};")
    L += [f"\\draw[hNhat, line width=0.7pt] ({x0:.2f},{Y(v):.2f})--({x0 + 7.0:.2f},{Y(v):.2f}); \\node[phu, anchor=east] at ({x0:.2f},{Y(v):.2f}) {{{v}}};" for v in (40, 60, 80, 100)]
    for i, t in enumerate(("đọc đồ thị", "chọn công thức", "tính toán")): L.append(f"\\node[anchor=north] at ({x0 + 1.2 + 2.3 * i:.2f},-0.2) {{{t}}};")
    for a, n, c in reversed(use):
        s = -0.16 if a == "local" else 0.16; P = [(x0 + 1.2 + 2.3 * i + s, v) for i, v in enumerate(G[m, a])]
        for i, (x, v) in enumerate(P):
            L.append(f"\\draw[{c}, line width=1.3pt] ({x:.2f},{Y(v[1]):.2f})--({x:.2f},{Y(v[2]):.2f}); \\fill[white] ({x:.2f},{Y(v[0]):.2f}) circle[radius=0.125]; \\fill[{c}] ({x:.2f},{Y(v[0]):.2f}) circle[radius=0.095];")
            L.append(f"\\node[anchor={'east' if a == 'local' else 'west'}, align={'right' if a == 'local' else 'left'}, inner sep=5pt] at ({x:.2f},{Y(v[0]):.2f}) {{\\hcn{'\\bfseries' if i == 1 else ''} {vn(v[0], 1)}}};")
L.append("\\begin{scope}[shift={(8.35,-1.05)}]" + "".join(f"\\fill[{c}] ({x},0) circle[radius=0.095]; \\node[anchor=west, font=\\hcn] at ({x + 0.12},0) {{{n}}};" for (a, n, c), x in zip(use, (-2.6, 0.3))) + "\\end{scope}")
open(O + "fig_c_babuoc.tex", "w").write("\n".join(L + ["\\end{tikzpicture}"]) + "\n")
print(G)

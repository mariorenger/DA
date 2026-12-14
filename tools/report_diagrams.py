"""Các sơ đồ kiến trúc và minh hoạ của báo cáo. Chạy: python3 tools/report_diagrams.py [tên ...]
Mỗi sơ đồ ghi paper/report/figs/<tên>.pdf, có kiểm tra chữ tràn, chữ chồng, mũi tên cắt chữ (xem tools/diag.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from diag import *

OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "report", "figs")
os.makedirs(OUT, exist_ok=True)
FIGS = {}


def fig(f):
    FIGS[f.__name__] = f
    return f


def badge(c, x, y, n):
    c.node(x, y, str(n), rad=0.3, fc="white", ec=NAVY, fs=7)


# ------------------------------------------------------------------ kiến trúc tổng thể

@fig
def fig_scm():
    c = Canvas(16.4, 6.6, "fig_scm")
    xs = [1.4, 4.6, 7.8, 11.0, 14.2]
    yc = 3.5
    Q = c.node(xs[0], yc, "Q"); Hn = [c.node(x, yc, f"$H_{i+1}$") for i, x in enumerate(xs[1:4])]; A = c.node(xs[4], yc, "A")
    P = [c.node(x, 5.7, f"$P_{i+1}$", fc=GREEN_F, ec=LEAF) for i, x in enumerate(xs[1:4])]
    Pd = c.node(xs[4], 5.7, "$P_d$", fc=SAND_F, ec=RUST)
    c.edge(Q, Hn[0]); c.edge(Hn[0], Hn[1]); c.edge(Hn[1], Hn[2]); c.edge(Hn[2], A)
    for p_, h in zip(P, Hn):
        c.edge(p_, h)
    c.edge(Pd, A, color=RUST, ls=":", lw=1.1)
    # hai đường tắt đi dọc hai trục ngang, mỗi trục vào A tại một điểm riêng
    ax1, ax2 = xs[4] - 0.22, xs[4] + 0.22
    y1, y2 = 2.0, 1.1
    for h in Hn[:2]:
        c.arrow([(h["c"][0], yc - 0.45), (h["c"][0], y1)], color=MID, ls="--", lw=0.9, head=False)
    c.arrow([(Hn[0]["c"][0], y1), (ax1, y1), (ax1, yc - 0.4)], color=MID, ls="--", lw=0.9)
    c.arrow([(Q["c"][0], yc - 0.45), (Q["c"][0], y2), (ax2, y2), (ax2, yc - 0.4)], color=MID, ls="--", lw=0.9)
    for p_, t in zip(P, ["đoạn ngữ cảnh 1", "đoạn ngữ cảnh 2", "đoạn ngữ cảnh 3"]):
        c.text(p_["c"][0], 6.4, t, fs=7, color=LEAF)
    c.text(xs[4], 6.4, "đoạn gây nhiễu", fs=7, color=RUST)
    c.text(xs[0], 4.2, "câu hỏi", fs=7, color=MID)
    c.text(xs[4] + 0.8, 3.0, "đáp án", fs=7, color=MID, ha="left")
    c.text(8.0, 1.5, "mọi bước đều góp vào đáp án", fs=7, color=MID, ha="left")
    c.text(5.2, 0.7, "đường tắt từ tri thức có sẵn của mô hình", fs=7, color=MID, ha="left")
    return c


def _g(c, ox, oy, nodes, edges, label, w=4.6):
    N = {}
    for k, (x, y, kw) in nodes.items():
        N[k] = c.node(ox + x, oy + y, k.rstrip("'"), **kw)
    for a, b, kw in edges:
        c.edge(N[a], N[b], **kw)
    c.text(ox + w / 2 - 0.2, oy - 0.95, label, fs=7.5, color=MID)
    return N


@fig
def fig_graphs():
    c = Canvas(16.4, 8.0, "fig_graphs")
    LAT = dict(fc=GREY_F, ec=MID, ls="--")
    D = dict(color=MID, ls="--")
    cols = [0.4, 5.7, 11.0]; rows = [4.9, 1.2]
    _g(c, cols[0], rows[0], {"V": (1.9, 1.9, {}), "X": (0.5, 0, {}), "Y": (3.3, 0, {})}, [("V", "X", {}), ("V", "Y", {}), ("X", "Y", {})], "chạc ba", 3.8)
    _g(c, cols[1], rows[0], {"X": (0.5, 0, {}), "M": (1.9, 1.9, {}), "Y": (3.3, 0, {})}, [("X", "M", {}), ("M", "Y", {}), ("X", "Y", {})], "trung gian", 3.8)
    _g(c, cols[2], rows[0], {"X": (0.4, 0.95, {}), "A": (1.9, 1.9, {}), "B": (1.9, 0, {}), "Y": (3.4, 0.95, {})},
       [("X", "A", {}), ("X", "B", {}), ("A", "Y", {}), ("B", "Y", {})], "kim cương", 3.8)
    _g(c, cols[0], rows[1], {"Z": (0.4, 0.6, {}), "X": (1.9, 0.6, {}), "Y": (3.4, 0.6, {}), "U": (2.65, 2.0, LAT)},
       [("Z", "X", {}), ("X", "Y", {}), ("U", "X", D), ("U", "Y", D)], "biến công cụ, U là biến ẩn", 3.8)
    _g(c, cols[1], rows[1], {"X": (0.4, 0.95, {}), "M": (1.9, 1.9, {}), "Y": (3.4, 0.95, {}), "W": (1.9, 0, {})},
       [("X", "M", {}), ("M", "Y", {}), ("W", "M", {}), ("W", "Y", {})], "đầu mũi tên", 3.8)
    _g(c, cols[2], rows[1], {"X": (0.5, 0, {}), "C": (1.9, 1.9, {}), "Y": (3.3, 0, {})}, [("X", "C", {}), ("Y", "C", {})], "va chạm", 3.8)
    return c



@fig
def fig_decomp():
    c = Canvas(16.4, 4.6, "fig_decomp")
    L, Wd = 0.5, 15.4
    pa, acc_a, acc_b = 0.846, 0.929, 0.729
    x_a = L + Wd * pa
    c.text(0.0, 4.25, "Tỷ lệ câu theo nhánh", fs=8, ha="left", weight="bold")
    c.box(L, 3.0, Wd * pa - 0.05, 1.0, "engine trả lời: 84,6%", GREEN_F, LEAF, fs=8)
    c.box(x_a, 3.0, Wd * (1 - pa), 1.0, "dự phòng 15,4%", SAND_F, RUST, fs=7)
    c.text(0.0, 2.45, "Đúng và sai trong từng nhánh", fs=8, ha="left", weight="bold")
    y = 1.2
    ca = Wd * pa * acc_a
    c.box(L, y, ca - 0.05, 1.0, "đúng 78,6%", "#CFE5D3", LEAF, fs=8)
    c.box(L + ca, y, Wd * pa - ca - 0.05, 1.0, "", "white", LEAF); c.text(L + ca + (Wd * pa - ca) / 2, 0.9, "sai 6,0%", fs=7, color=LEAF)
    cb = Wd * (1 - pa) * acc_b
    c.box(x_a, y, cb - 0.05, 1.0, "đúng 11,2%", "#F1D9BE", RUST, fs=7)
    c.box(x_a + cb, y, Wd * (1 - pa) - cb, 1.0, "", "white", RUST); c.text(x_a + cb + (Wd * (1 - pa) - cb) / 2 + 0.3, 0.9, "sai 4,2%", fs=7, color=RUST)
    c.text(L, 0.2, "độ đúng khi engine trả lời 92,9%", fs=7.5, color=LEAF, ha="left")
    c.text(L + Wd, 0.2, "độ đúng nhánh dự phòng 72,9%", fs=7.5, color=RUST, ha="right")
    return c


@fig
def fig_engine():
    c = Canvas(16.4, 11.4, "fig_engine")
    J = c.box(0.0, 9.6, 3.2, 1.4, "", GREY_F, MID, title="Đặc tả J", fs=8.5)
    G = c.box(4.2, 9.6, 5.0, 1.4, "đồ thị có hướng không chu trình\nbiến ẩn thành cạnh hai chiều", GREEN_F, LEAF, title="Dựng đồ thị G", fs=8.5)
    R = c.box(10.2, 9.6, 6.2, 1.4, "theo trường query của J", GREEN_F, LEAF, title="Bộ định tuyến", fs=8.5)
    c.arrow([J["r"], G["l"]]); c.arrow([G["r"], R["l"]])
    cols = [("marginal", "và correlation:\ntra oracle P(Y) hoặc\nP(Y|1) − P(Y|0)"),
            ("ate", "không có X→Y: 0\ncửa sau Z nếu có;\nkhông thì ID hoặc\nWald (có công cụ)"),
            ("ett, nde, nie", "công thức trung gian\ntrọng số P(z | X=1)"),
            ("backadj", "so hai tập biến\ntheo tiêu chí cửa sau"),
            ("counterfactual", "tất định, exp_away,\ncollider: giải hệ\nlogic dưới do hoặc\nđiều kiện trên\nhiệu ứng chung")]
    w, g = 3.0, 0.35
    bx = []
    for i, (t, s) in enumerate(cols):
        b = c.box(i * (w + g), 5.0, w, 3.6, s, BLUE_F, NAVY, title=t, fs=7.6)
        bx.append(b)
    c.ax.plot([R["c"][0], R["c"][0]], [9.6, 9.15], color=NAVY, lw=1.0, zorder=1)
    c.ax.plot([bx[0]["c"][0], bx[4]["c"][0]], [9.15, 9.15], color=NAVY, lw=1.0, zorder=1)
    for b in bx:
        c.arrow([(b["c"][0], 9.15), (b["c"][0], 8.6)], ms=6)

    def mini3(cx, cy, kind):
        r = 0.22
        pos = {"tri_conf": [("V", 0, 0.45), ("X", -0.5, -0.3), ("Y", 0.5, -0.3)], "tri_med": [("X", -0.5, -0.3), ("M", 0, 0.45), ("Y", 0.5, -0.3)],
               "one": [("Y", 0, 0.0)], "col": [("X", -0.5, -0.3), ("C", 0, 0.45), ("Y", 0.5, -0.3)]}[kind]
        N = {n: c.node(cx + dx, cy + dy, n, rad=r, fs=6) for n, dx, dy in pos}
        E = {"tri_conf": [("V", "X"), ("V", "Y"), ("X", "Y")], "tri_med": [("X", "M"), ("M", "Y"), ("X", "Y")], "one": [], "col": [("X", "C"), ("Y", "C")]}[kind]
        for a_, b_ in E:
            c.edge(N[a_], N[b_], ms=4, lw=0.8, z=2.5, check=False)
    for b, k in zip(bx, ["one", "tri_conf", "tri_med", "tri_conf", "col"]):
        mini3(b["c"][0], 5.5, k)
    O = c.box(0.0, 2.2, 16.4, 2.0, "tra bảng xác suất cho trước · lấy phần bù · bỏ biến điều kiện độc lập theo d-phân cách\nquy tắc chuỗi · tỷ số xác suất đồng thời · lấy tổng theo các cha của biến, giới hạn độ sâu", GREEN_F, LEAF,
              title="Oracle xác suất O(A | C), tính đệ quy", fs=8)
    for b in bx:
        c.arrow([(b["c"][0], 5.0), (b["c"][0], 4.2)], ms=6)
    T = c.box(0.0, 0.0, 5.4, 1.4, "", GREY_F, MID, title="Giá trị τ hoặc từ chối", fs=8.5)
    Dc = c.box(6.6, 0.0, 5.0, 1.4, "yes khi (τ > θ) khớp yes_if", GREEN_F, LEAF, title="Quyết định", fs=8.5)
    Out = c.box(12.8, 0.0, 3.6, 1.4, "", GREY_F, MID, title="yes, no hoặc ⊥", fs=8.5)
    c.arrow([T["r"], Dc["l"]]); c.arrow([Dc["r"], Out["l"]])
    c.arrow([(2.7, 2.2), (2.7, 1.4)], ms=6)
    return c


@fig
def fig_tab():
    c = Canvas(16.4, 5.6, "fig_tab")
    y0 = 3.6
    Dt = c.box(0.0, y0, 3.3, 2.0, "các cột, mô tả biến,\ncâu hỏi về hiệu ứng", GREY_F, MID, title="Bảng dữ liệu", fs=8)
    L = c.box(4.2, y0, 4.0, 2.0, "phương pháp, $T$, $Y$,\nkiểm soát, công cụ,\nbiến chạy, thời gian", BLUE_F, NAVY, title="Mô hình sinh đặc tả", fs=8)
    V = c.box(9.1, y0, 3.2, 2.0, "rút lại đặc tả khi dữ\nliệu mâu thuẫn rõ", GREEN_F, LEAF, title="Bộ kiểm thiết kế", fs=8)
    E = c.box(13.2, y0, 3.2, 2.0, "OLS, 2SLS, DiD\nTWFE, RDD, PSM\nIPW, cửa trước", GREEN_F, LEAF, title="Bộ ước lượng", fs=8)
    c.arrow([Dt["r"], L["l"]]); c.arrow([L["r"], V["l"]]); c.arrow([V["r"], E["l"]])
    R = c.box(13.2, 0.4, 3.2, 1.7, "so với hiệu ứng đúng,\nchấp nhận sai lệch 5%", GREY_F, MID, title="Chấm điểm", fs=8)
    c.arrow([E["b"], R["t"]])
    r1 = c.box(9.1, 0.2, 3.2, 1.9, "nhị phân là bậc thang\ncủa một cột số,\nđủ 30 mức", SAND_F, RUST, title="Quy tắc R1", fs=7.5)
    r2 = c.box(4.2, 0.2, 4.0, 1.9, "DiD mà thời gian chỉ có\nhai giá trị: bỏ biến đơn vị", SAND_F, RUST, title="Quy tắc R2", fs=7.5)
    yb = 2.85
    c.arrow([V["b"], (V["c"][0], yb), (r2["c"][0], yb), (r2["c"][0], 2.1)], color=RUST, ls="--", head=False)
    c.arrow([(V["c"][0], yb), (V["c"][0], 2.1)], color=RUST, ls="--", head=False)
    return c


@fig
def fig_overview():
    """Hình 1: hệ thống và một câu hỏi thật của CLadder đi qua bảy bước. Nội dung từng khung là nội dung thật của câu 3529."""
    c = Canvas(16.9, 19.2, "fig_overview")
    LW, CX, CW, RX = 2.7, 3.1, 10.4, 13.8
    # chú giải màu
    lx = 0.0
    for fc, ec, lab in [(GREY_F, MID, "dữ liệu"), (BLUE_F, NAVY, "mô hình ngôn ngữ"), (GREEN_F, LEAF, "thành phần xác định"), (SAND_F, RUST, "nhánh dự phòng")]:
        c.rect(lx, 18.75, 0.4, 0.32, fc=fc, ec=ec, ls="-", lw=0.8, r=0.05, z=2)
        c.text(lx + 0.55, 18.91, lab, fs=7.5, ha="left")
        lx += 0.55 + 0.17 * len(lab) + 0.45
    rows = [
        ("1  Câu hỏi", "dữ liệu CLadder", GREY_F, MID, 3.2),
        ("2  Truy hồi", "xác định", GREEN_F, LEAF, 1.3),
        ("3  Bước dịch", "mô hình ngôn ngữ", BLUE_F, NAVY, 3.0),
        ("4  Kiểm lược đồ", "xác định", GREEN_F, LEAF, 1.2),
        ("5  Engine", "xác định", GREEN_F, LEAF, 2.9),
        ("6  Quyết định", "xác định", GREEN_F, LEAF, 0.95),
        ("7  Diễn đạt", "xác định", GREEN_F, LEAF, 1.9),
    ]
    gap = 0.4
    y = 18.4
    ys = []
    for lab, who, fc, ec, h in rows:
        y -= h
        ys.append((y, h))
        c.box(0.0, y, LW, h, who, fc, ec, title=lab, fs=7.5, ha="left")
        y -= gap
    for (yy, h), (lab, who, fc, ec, _) in zip(ys, rows):
        c.box(CX, yy, CW, h, "", "white", ec, lw=0.9)
    for (y0, h0), (y1, h1) in zip(ys[:-1], ys[1:]):
        c.arrow([(LW / 2, y0), (LW / 2, y1 + h1)], ms=6)
    # 1 câu hỏi
    y1, h1 = ys[0]
    import textwrap
    q = ("Imagine a self-contained, hypothetical world with only the following conditions. Gender has a direct effect on treatment and recovery. "
         "Treatment has a direct effect on recovery. For patients who are not male and not receiving treatment, the probability of recovery is 4%. "
         "... not male and receiving treatment ... 25%. ... male and not receiving treatment ... 76%. ... male and receiving treatment ... 97%. "
         "The overall probability of male gender is 43%. Will receives treatment increase the chance of recovery?")
    lines = textwrap.wrap(q, 78)
    c.text(CX + 0.2, y1 + h1 - 0.18, "\n".join(lines), fs=7, ha="left", va="top")
    c.text(RX + 0.1, y1 + h1 / 2, "câu 3529, loại ate,\nnhãn đúng: yes", fs=7, color=MID, ha="left")
    # 2 truy hồi
    y2, h2 = ys[1]
    c.text(CX + 0.2, y2 + h2 - 0.2, 'Khung câu hỏi: "Will V V increase the chance of V?"', fs=7.5, ha="left", va="top")
    c.text(CX + 0.2, y2 + h2 - 0.75, "lấy 4 lời giải mẫu có khung gần nhất, mỗi mẫu gồm câu hỏi và đặc tả đúng", fs=7.5, ha="left", va="top")
    kho = c.box(RX + 0.1, y2 + 0.15, 2.3, h2 - 0.3, "5491 lời giải mẫu", GREY_F, MID, fs=7, r=0.1)
    c.arrow([(CX + CW, y2 + h2 / 2), (RX, y2 + h2 / 2)], color=MID, ms=5)
    # 3 bước dịch
    y3, h3 = ys[2]
    j = ['{"variables": {"V1": "gender", "X": "treatment", "Y": "recovery"},',
         ' "edges": [["V1","X"], ["V1","Y"], ["X","Y"]], "unobserved": [],',
         ' "query": "ate", "treatment": "X", "outcome": "Y",',
         ' "probabilities": [',
         '   {"event": {"Y":1}, "given": {"V1":0,"X":0}, "p": 0.04},',
         '   {"event": {"Y":1}, "given": {"V1":0,"X":1}, "p": 0.25}, ...,',
         '   {"event": {"V1":1}, "given": {}, "p": 0.43}],',
         ' "yes_if": "greater"}']
    c.text(CX + 0.2, y3 + h3 - 0.18, "\n".join(j), fs=7, ha="left", va="top", family=MONO)

    def mini(ox, oy, hl=False):
        v = c.node(ox + 1.0, oy + 1.1, "$V_1$", rad=0.34, fs=7, fc=("#F1D9BE" if hl else BLUE_F), ec=(RUST if hl else NAVY))
        x = c.node(ox + 0.3, oy + 0.1, "$X$", rad=0.34, fs=7); yv = c.node(ox + 1.7, oy + 0.1, "$Y$", rad=0.34, fs=7)
        c.edge(v, x, ms=5); c.edge(v, yv, ms=5); c.edge(x, yv, ms=5)
    mini(RX + 0.1, y3 + 1.3)
    c.text(RX + 1.1, y3 + 0.55, "đồ thị trong đặc tả", fs=7, color=MID)
    # 4 kiểm lược đồ
    y4, h4 = ys[3]
    c.text(CX + 0.2, y4 + h4 / 2, "• JSON phân tích được      • đồ thị không có chu trình\n• mọi biến trong bảng xác suất đã khai báo", fs=7.5, ha="left", color=LEAF)
    c.text(RX, y4 + h4 / 2, "đạt, sang engine", fs=7, color=MID, ha="left")
    # 5 engine
    y5, h5 = ys[4]
    c.text(CX + 0.2, y5 + h5 - 0.2, "Có đường có hướng $X \\rightarrow Y$. Tìm tập $Z$ không chứa hậu duệ của $X$ và chặn đường\n$X \\leftarrow V_1 \\rightarrow Y$. Tập $Z=\\{V_1\\}$ thỏa tiêu chí cửa sau.", fs=7.5, ha="left", va="top")
    c.text(CX + 0.2, y5 + h5 - 1.1, r"$\tau=\sum_{v}P(v)\,[P(y\mid 1,v)-P(y\mid 0,v)]$", fs=8.5, ha="left", va="top")
    c.text(CX + 0.2, y5 + h5 - 1.85, r"$=0{,}57\,(0{,}25-0{,}04)+0{,}43\,(0{,}97-0{,}76)=0{,}1197+0{,}0903=0{,}210$", fs=8, ha="left", va="top")
    mini(RX + 0.1, y5 + 1.2, hl=True)
    c.text(RX + 1.1, y5 + 0.5, "tập điều chỉnh $Z$", fs=7, color=RUST)
    # 6 quyết định
    y6, h6 = ys[5]
    c.text(CX + 0.2, y6 + h6 / 2, r"$\tau=0{,}210>0$ và yes_if là greater, nên đáp án là yes", fs=8, ha="left")
    c.text(RX, y6 + h6 / 2, "khớp nhãn", fs=7, color=LEAF, ha="left")
    # 7 diễn đạt
    y7, h7 = ys[6]
    t7 = ["Cấu trúc: giới tính ảnh hưởng đến điều trị và hồi phục; điều trị",
          "ảnh hưởng hồi phục. Đại lượng được hỏi: hiệu ứng nhân quả trung bình",
          "của điều trị. Tập điều chỉnh: giới tính. Giá trị tính được: +0,210.",
          "Đáp án: yes."]
    c.text(CX + 0.2, y7 + h7 - 0.18, "\n".join(t7), fs=7.5, ha="left", va="top")
    c.text(RX + 0.1, y7 + h7 / 2, "dựng từ vết\ncủa engine", fs=7, color=MID, ha="left")
    # nhánh dự phòng
    fb = c.box(CX, 0.0, CW, 0.95, "suy luận dài của chính mô hình, khi engine từ chối hoặc đặc tả không hợp lệ", SAND_F, RUST, title="Nhánh dự phòng", fs=7.5)
    xr = 16.0
    c.arrow([(CX + CW, y5 + 0.12), (xr, y5 + 0.12), (xr, fb["y"] + fb["h"] / 2), (CX + CW, fb["y"] + fb["h"] / 2)], color=RUST, ls="--", lw=0.9)
    c.text(xr + 0.25, (y5 + fb["y"]) / 2, "từ chối", fs=7, color=RUST, rotation=90)
    return c


# ------------------------------------------------------------------ main
@fig
def fig_arch():
    """Kiến trúc thật của các mô hình đã dùng: ngăn xếp giải mã, một khối giải mã với chỗ khác nhau giữa các họ, chạy song song hai T4."""
    W, H = 16.9, 18.8
    Y0 = 4.1                                                    # dải chú giải ở dưới
    c = Canvas(W, H, "fig_arch")
    TAG, TAGF = "#B45309", "#FEF3C7"
    B = lambda x, y, w, h, s="", fc=BLUE_F, ec=NAVY, **kw: c.box(x, y + Y0, w, h, s, fc, ec, **kw)
    def tag(x, y, n):
        c.node(x, y + Y0, str(n), rad=0.27, fc=TAGF, ec=TAG, fs=7, color=TAG)
    def A(pts, **kw):
        kw.setdefault("lw", 0.9); kw.setdefault("ms", 6)
        c.arrow([(x, y + Y0) for x, y in pts], **kw)
    top = H - 0.2
    # ---------------- (a) ngăn xếp
    c.text(0.0, top, "(a) Ngăn xếp giải mã", fs=8.5, weight="bold", ha="left")
    xa, wa = 0.0, 4.0; xm = xa + wa / 2
    for y, h, t, sub, fc, ec in [(0.6, 1.0, "Chuỗi đầu vào", "mã số token", GREY_F, MID), (2.1, 1.15, "Nhúng token", "bảng $V\\times d$", BLUE_F, NAVY),
                                 (3.75, 1.5, "N khối giải mã", "cùng cấu trúc,\ntham số riêng", BLUE_F, NAVY), (5.75, 0.75, "Chuẩn hoá RMS", "", BLUE_F, NAVY),
                                 (7.0, 1.15, "Đầu ngôn ngữ", "$d\\times V$", BLUE_F, NAVY), (8.65, 1.15, "Phân phối token kế", "chọn tham lam", GREEN_F, LEAF)]:
        B(xa, y, wa, h, sub, fc, ec, title=t, fs=8)
    for y0, y1 in [(1.6, 2.1), (3.25, 3.75), (5.25, 5.75), (6.5, 7.0), (8.15, 8.65)]:
        A([(xm, y0), (xm, y1)])
    A([(xa + wa, 9.2), (xa + wa + 0.5, 9.2), (xa + wa + 0.5, 1.1), (xa + wa, 1.1)], color=RUST, ls="--", lw=0.8)
    c.text(xa + wa + 0.8, 5.2 + Y0, "nối token vừa chọn vào ngữ cảnh", fs=7, color=RUST).set_rotation(90)
    c.text(xa, 12.4 + Y0, "Mỗi token sinh ra là một lượt chạy qua\nngăn xếp. Khoá và giá trị của các token\ncũ nằm trong bộ nhớ đệm KV.", fs=7.5, color=MID, ha="left", va="top")
    # ---------------- (b) một khối
    xb, wb = 5.95, 5.7
    c.text(xb - 0.3, top, "(b) Một khối giải mã", fs=8.5, weight="bold", ha="left")
    c.rect(xb - 0.7, 0.05 + Y0, wb + 1.95, H - Y0 - 0.75, ec=LIGHT, ls=":")
    xcen = xb + wb / 2
    g = 0.15; wq, wk = wb * 0.40, wb * 0.30; wv = wb - wq - wk
    qx, kx, vx = xb + (wq - g) / 2, xb + wq + (wk - g) / 2, xb + wq + wk + wv / 2
    B(xb + 0.6, 0.75, wb - 1.2, 0.6, "", title="Chuẩn hoá RMS", fs=8)
    B(xb, 2.0, wq - g, 0.6, "", title="$W_Q$", fs=8)
    B(xb + wq, 2.0, wk - g, 0.6, "", title="$W_K$", fs=8)
    B(xb + wq + wk, 2.0, wv, 0.6, "", title="$W_V$", fs=8)
    B(xb, 3.15, wq + wk - g, 0.55, "", SAND_F, RUST, title="RMS từng đầu q, k", fs=7.5, ls="--")
    B(xb, 4.25, wq + wk - g, 0.55, "", title="RoPE trên q, k", fs=8)
    B(xb, 5.35, wb, 1.5, "$\\mathrm{softmax}(qk^{\\top}/\\sqrt{d_h}+M)\\,v$\n$h/h_{kv}$ đầu q dùng chung một khoá", title="Chú ý nhân quả nhóm", fs=8)
    B(xb + 1.2, 7.4, wb - 2.4, 0.55, "", title="$W_O$", fs=8)
    yA1, yA2 = 8.6, 13.5
    c.node(xcen, yA1 + Y0, "+", rad=0.3, fc="white", ec=NAVY, fs=9)
    B(xb + 0.6, 9.25, wb - 1.2, 0.6, "", title="Chuẩn hoá RMS", fs=8)
    B(xb, 10.35, wb, 1.5, "$\\mathrm{SiLU}(W_{\\mathrm{gate}}x)\\odot(W_{\\mathrm{up}}x)$", title="Truyền thẳng có cổng", fs=8)
    B(xb + 1.2, 12.2, wb - 2.4, 0.6, "", title="$W_{\\mathrm{down}}$, $d_{ff}\\to d$", fs=8)
    c.node(xcen, yA2 + Y0, "+", rad=0.3, fc="white", ec=NAVY, fs=9)
    c.text(xcen + 0.2, yA2 + 0.55 + Y0, "$x'$ vào khối kế tiếp", fs=7.5, color=MID, ha="left")
    c.text(xcen + 0.15, 0.3 + Y0 - 0.2, "$x$", fs=8, color=MID, ha="left")
    xs = xb - 0.38; xs2 = xb + wb + 0.4
    A([(xcen, 0.12), (xcen, 0.75)])
    A([(xcen, 0.4), (xs, 0.4), (xs, yA1), (xcen - 0.3, yA1)], lw=0.8, color=MID)
    for xx in (qx, kx, vx):
        A([(xcen, 1.35), (xcen, 1.65), (xx, 1.65), (xx, 2.0)])
    for xx in (qx, kx):
        A([(xx, 2.6), (xx, 3.15)]); A([(xx, 3.7), (xx, 4.25)]); A([(xx, 4.8), (xx, 5.35)])
    A([(vx, 2.6), (vx, 5.35)])
    A([(xcen, 6.85), (xcen, 7.4)]); A([(xcen, 7.95), (xcen, yA1 - 0.3)]); A([(xcen, yA1 + 0.3), (xcen, 9.25)])
    A([(xcen, 9.85), (xcen, 10.35)]); A([(xcen, 11.85), (xcen, 12.2)]); A([(xcen, 12.8), (xcen, yA2 - 0.3)])
    A([(xcen, yA2 + 0.3), (xcen, yA2 + 0.55)])
    A([(xcen, yA1 + 0.45), (xs2, yA1 + 0.45), (xs2, yA2), (xcen + 0.3, yA2)], lw=0.8, color=MID)
    # thẻ khác biệt giữa các mô hình
    tag(xb + wq + wk - g + 0.45, 3.42, 1)
    tag(xb + wq + wk - g + 0.45, 4.52, 4)
    tag(xb + wb + 0.38, 6.1, 5)
    tag(xb + wb + 0.88, 11.1, 3)
    tag(xb + wb + 0.38, 2.3, 3)
    tag(wa - 0.4, 3.25 - 0.3, 2); tag(wa - 0.4, 8.15 - 0.3, 2)
    # ---------------- (c) hai T4
    xt, wt = 13.05, 3.85
    c.text(xt - 0.3, top, "(c) Chạy trên hai T4", fs=8.5, weight="bold", ha="left")
    c.rect(xt - 0.3, 0.05 + Y0, wt + 0.6, H - Y0 - 0.75, ec=LIGHT, ls=":")
    gw = (wt - 0.2) / 2
    for i, name in enumerate(["T4 số 0", "T4 số 1"]):
        x0 = xt + i * (gw + 0.2)
        B(x0, 1.7, gw, 10.9, "", GREEN_F, LEAF)
        c.text(x0 + gw / 2, 12.2 + Y0, name, fs=8, weight="bold")
        c.text(x0 + gw / 2, 4.6 + Y0, "Chú ý\n½ số đầu\nq và kv", fs=7.5)
        c.text(x0 + gw / 2, 10.8 + Y0, "Truyền thẳng\n½ chiều $d_{ff}$", fs=7.5)
    for yy in (yA1, yA2 - 0.1):
        B(xt - 0.1, yy - 0.3, wt + 0.2, 0.6, "all-reduce, cộng phần dư", "white", LEAF, fs=7.5)
    c.text(xt + wt / 2, 0.95 + Y0, "mỗi T4 giữ một nửa trọng số\n$\\mathrm{tensor\\_parallel\\_size}=2$", fs=7.5, color=MID)
    # ---------------- chú giải
    c.text(0.0, 3.75, "Khác biệt giữa các mô hình (thẻ ở hình a và b)", fs=8.5, weight="bold", ha="left")
    rows = [("1", "Qwen3-8B, 14B: chuẩn hoá RMS riêng cho từng đầu của q và k, đặt trước RoPE."),
            ("2", "Granite-3.1-8B: hằng số nhân vào nhúng (12), phần dư (0,22) và logit (chia 16); điểm chú ý chia cho $d_h=128$\nthay vì $\\sqrt{d_h}$; nhúng và đầu ngôn ngữ dùng chung trọng số."),
            ("3", "Phi-4: phép chiếu q, k, v gộp thành một ma trận, và cổng với lên của truyền thẳng cũng gộp thành một ma trận."),
            ("4", "Llama-3.1-8B: RoPE với $\\theta=5\\cdot10^{5}$ và co giãn tần số kiểu llama3, ngữ cảnh 131072."),
            ("5", "Mistral-Nemo-12B: $d_h=128$ khác $d/h=160$, nên $W_Q$ ánh xạ $d=5120$ lên $32\\times128$.")]
    yy = 3.15
    for n, t in rows:
        lines = t.split("\n")
        c.node(0.3, yy - 0.2 * (len(lines) - 1), n, rad=0.27, fc=TAGF, ec=TAG, fs=7, color=TAG)
        for j, ln in enumerate(lines):
            c.text(0.8, yy - j * 0.5, ln, fs=7.5, ha="left")
        yy -= 0.58 + 0.5 * (len(lines) - 1)
    return c

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    bad = 0
    for n in names:
        cv = FIGS[n]()
        bad += cv.save(os.path.join(OUT, n + ".pdf"))
        print("ok", n)
    print("tổng cảnh báo:", bad)

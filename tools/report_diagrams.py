"""Các sơ đồ kiến trúc và minh hoạ của báo cáo. Chạy: python3 tools/report_diagrams.py [tên ...]
Mỗi sơ đồ ghi paper/report/figs/<tên>.pdf, có kiểm tra chữ tràn, chữ chồng, mũi tên cắt chữ (xem tools/diag.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from diag import *

OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "report", "figs")
os.makedirs(OUT, exist_ok=True)
MONO = "DejaVu Sans Mono"
FIGS = {}


def fig(f):
    FIGS[f.__name__] = f
    return f


def badge(c, x, y, n):
    c.node(x, y, str(n), rad=0.3, fc="white", ec=NAVY, fs=7)


# ------------------------------------------------------------------ kiến trúc tổng thể
@fig
def fig_arch():
    c = Canvas(16.4, 12.6, "fig_arch")
    lx = 0.0
    for fc, ec, lab in [(BLUE_F, NAVY, "mô hình ngôn ngữ"), (GREEN_F, LEAF, "thành phần xác định"), (SAND_F, RUST, "nhánh dự phòng"), (GREY_F, MID, "dữ liệu")]:
        c.rect(lx, 12.1, 0.45, 0.35, fc=fc, ec=ec, ls="-", lw=0.8, r=0.05, z=2)
        c.text(lx + 0.6, 12.28, lab, fs=7, ha="left")
        lx += 0.6 + 0.145 * len(lab) + 0.5
    y1, h1 = 8.3, 2.3
    Q = c.box(0.0, y1, 3.1, h1, "câu chuyện,\nxác suất cho trước,\ncâu hỏi yes/no", GREY_F, MID, title="Câu hỏi q", fs=8.5)
    K = c.box(4.9, 10.85, 3.0, 1.15, "mẫu có đặc tả đúng", GREY_F, MID, title="Kho lời giải mẫu", fs=8)
    R = c.box(4.0, y1, 3.1, h1, "giữ khung câu hỏi\nTF-IDF, cosin\ntop-4 lời giải mẫu", GREEN_F, LEAF, title="Truy hồi", fs=8.5)
    P = c.box(8.0, y1, 3.0, h1, "chỉ dẫn lược đồ\n4 lời giải mẫu\ncâu hỏi q", GREEN_F, LEAF, title="Ghép lời nhắc", fs=8.5)
    L = c.box(11.9, y1, 4.5, h1, "Qwen3-8B hoặc 14B\ntrọng số giữ nguyên\ngiải mã tham lam", BLUE_F, NAVY, title="Bước dịch", fs=8.5)
    for b, n in [(Q, 1), (R, 2), (P, 3), (L, 4)]:
        badge(c, b["x"] + 0.3, b["y"] + b["h"] + 0.38, n)
    c.arrow([Q["r"], R["l"]]); c.arrow([R["r"], P["l"]]); c.arrow([P["r"], L["l"]])
    c.arrow([(6.4, 10.85), (6.4, y1 + h1)], color=MID)
    c.arrow([(Q["c"][0], Q["y"]), (Q["c"][0], 7.5), (P["c"][0], 7.5), (P["c"][0], y1)], color=MID,
            label="câu hỏi q đi thẳng vào lời nhắc", lpos=0.5, loff=(0, 0.3), lfs=7, lcolor=MID)
    y2, h2 = 4.3, 2.4
    J = c.box(12.2, y2, 4.2, h2, '{"edges": [...],\n "query": "ate",\n "treatment": "X",\n "probabilities": [...]}', GREY_F, MID, title="Đặc tả J", fs=7.8, family=MONO, ha="left")
    V = c.box(8.5, y2, 3.0, h2, "JSON hợp lệ\nkhông có chu trình\nbiến khai báo đủ", GREEN_F, LEAF, title="Kiểm lược đồ", fs=8.5)
    E = c.box(4.6, y2, 3.2, h2, "thuật toán ID (y0)\noracle xác suất\ntính đại lượng τ", GREEN_F, LEAF, title="Engine định danh", fs=8.5)
    D = c.box(0.0, y2, 3.9, h2, "so τ với ngưỡng\ntheo chiều yes_if\nsuy ra yes hoặc no", GREEN_F, LEAF, title="Quy tắc quyết định", fs=8.5)
    for b, n in [(J, 5), (V, 6), (E, 7), (D, 8)]:
        badge(c, b["x"] + 0.3, b["y"] + b["h"] + 0.38, n)
    c.arrow([(14.3, y1), (14.3, y2 + h2)])
    c.arrow([J["l"], V["r"]]); c.arrow([V["l"], E["r"]]); c.arrow([E["l"], D["r"]])
    y3, h3 = 0.4, 2.3
    A = c.box(0.0, y3, 3.9, h3, "dựng văn bản từ vết\ncờ chế độ gắn kèm", GREEN_F, LEAF, title="Bộ diễn đạt", fs=8.5)
    Ans = c.box(4.6, y3, 4.3, h3, "cấu trúc, đại lượng, giá trị τ\nkết luận yes/no, cờ chế độ", GREY_F, MID, title="Câu trả lời có vết", fs=8.5)
    F = c.box(10.0, y3, 6.4, h3, "suy luận dài của chính mô hình\ncó tính token", SAND_F, RUST, title="Dự phòng", fs=8.5)
    badge(c, A["x"] + 0.3, A["y"] + A["h"] + 0.38, 9)
    c.arrow([D["b"], A["t"]]); c.arrow([A["r"], Ans["l"]])
    yb = 3.5
    c.arrow([(E["c"][0], y2), (E["c"][0], yb), (13.2, yb), (13.2, y3 + h3)], color=RUST, ls="--")
    c.arrow([(V["c"][0], y2), (V["c"][0], yb)], color=RUST, ls="--", head=False)
    c.text(6.2, yb - 0.3, "engine từ chối hoặc đặc tả không hợp lệ", fs=7, color=RUST, ha="left")
    c.arrow([F["l"], Ans["r"]], color=RUST)
    return c


# ------------------------------------------------------------------ cấu trúc mô hình ngôn ngữ
@fig
def fig_llm():
    c = Canvas(16.4, 12.4, "fig_llm")
    c.text(0.0, 12.0, "(a) Mô hình chỉ giải mã", fs=8.5, weight="bold", ha="left")
    xa, wa = 0.7, 3.6
    xm0 = xa + wa / 2
    c.box(xa, 0.4, wa, 1.0, "mã số token, độ dài n", GREY_F, MID, title="Chuỗi đầu vào", fs=8)
    c.box(xa, 2.0, wa, 1.1, "ma trận 151936 × d", BLUE_F, NAVY, title="Nhúng token", fs=8)
    c.box(xa, 3.8, wa, 0.75, "", BLUE_F, NAVY, title="Lớp giải mã 1", fs=8)
    c.text(xm0, 4.95, "⋮", fs=11, color=MID)
    c.box(xa, 5.3, wa, 0.75, "", BLUE_F, NAVY, title="Lớp giải mã N − 1", fs=8)
    c.box(xa, 6.2, wa, 0.75, "", BLUE_F, NAVY, title="Lớp giải mã N", fs=8)
    c.rect(xa - 0.2, 3.6, wa + 0.4, 3.55, ec=NAVY, ls=":", lw=0.8)
    c.box(xa, 7.7, wa, 0.8, "", BLUE_F, NAVY, title="Chuẩn hoá RMS", fs=8)
    c.box(xa, 8.9, wa, 1.1, "ma trận d × 151936", BLUE_F, NAVY, title="Đầu ngôn ngữ", fs=8)
    c.box(xa, 10.4, wa, 1.25, "softmax trên từ vựng", GREEN_F, LEAF, title="Phân phối token kế", fs=8)
    for (y0, y1) in [(1.4, 2.0), (3.1, 3.6), (7.15, 7.7), (8.5, 8.9), (10.0, 10.4)]:
        c.arrow([(xm0, y0), (xm0, y1)])
    c.arrow([(xa, 10.9), (0.25, 10.9), (0.25, 0.9), (xa, 0.9)], color=RUST, ls="--", lw=0.9)
    c.text(0.0, 5.9, "nối token vừa chọn vào ngữ cảnh", fs=6.5, color=RUST, rotation=90)
    xb0 = 6.3
    c.text(xb0 - 0.7, 12.0, "(b) Một lớp giải mã", fs=8.5, weight="bold", ha="left")
    xc, wb = xb0, 4.4
    xm = xc + wb / 2
    c.text(xm, 0.22, "x, luồng phần dư d chiều", fs=7.5, color=MID)
    c.box(xc, 1.1, wb, 0.8, "", BLUE_F, NAVY, title="Chuẩn hoá RMS", fs=8)
    c.box(xc, 2.5, wb, 1.8, "32 đầu truy vấn, 8 đầu khoá\nvà giá trị, RoPE\nmặt nạ nhân quả", BLUE_F, NAVY, title="Chú ý truy vấn nhóm", fs=8)
    c.node(xm, 5.0, "+", rad=0.32, fc="white", fs=11)
    c.box(xc, 6.2, wb, 0.8, "", BLUE_F, NAVY, title="Chuẩn hoá RMS", fs=8)
    c.box(xc, 7.6, wb, 2.0, "SiLU(W_cổng x) ⊙ (W_lên x)\nrồi W_xuống: d → d_ff → d", BLUE_F, NAVY, title="Truyền thẳng có cổng", fs=8)
    c.node(xm, 10.0, "+", rad=0.32, fc="white", fs=11)
    for (y0, y1) in [(0.55, 1.1), (1.9, 2.5), (4.3, 4.68), (5.32, 6.2), (7.0, 7.6), (9.6, 9.68), (10.32, 10.95)]:
        c.arrow([(xm, y0), (xm, y1)])
    xr1, xr2 = xc + wb + 0.45, xc + wb + 0.95
    c.ax.plot([xm], [0.8], "o", color=MID, ms=3, zorder=4); c.ax.plot([xm], [5.76], "o", color=MID, ms=3, zorder=4)
    c.arrow([(xm, 0.8), (xr1, 0.8), (xr1, 5.0), (xm + 0.32, 5.0)], color=MID, lw=0.9)
    c.arrow([(xm, 5.76), (xr2, 5.76), (xr2, 10.0), (xm + 0.32, 10.0)], color=MID, lw=0.9)
    c.text(xm, 11.4, "x' vào lớp kế tiếp", fs=7.5, color=MID)
    c.line((xa + wa + 0.2, 7.15), (xb0 - 0.4, 11.0), color=LIGHT, ls=":")
    c.line((xa + wa + 0.2, 3.6), (xb0 - 0.4, 0.2), color=LIGHT, ls=":")
    xt = 12.6
    c.text(xt, 12.0, "(c) Thông số", fs=8.5, weight="bold", ha="left")
    rows = [("", "8B", "14B"), ("số lớp N", "36", "40"), ("chiều ẩn d", "4096", "5120"), ("đầu truy vấn", "32", "40"),
            ("đầu khoá, giá trị", "8", "8"), ("chiều mỗi đầu", "128", "128"), ("chiều d_ff", "12288", "17408"),
            ("từ vựng", "151936", "151936"), ("ngữ cảnh", "40960", "40960"), ("RoPE θ", "10⁶", "10⁶"),
            ("kích hoạt", "SiLU", "SiLU")]
    y = 11.2
    c.line((xt, y + 0.4), (16.4, y + 0.4), color=INK, lw=0.9)
    for i, (a, b, d) in enumerate(rows):
        w = "bold" if i == 0 else "normal"
        c.text(xt, y, a, fs=7, ha="left", weight=w); c.text(15.0, y, b, fs=7, ha="right", weight=w); c.text(16.4, y, d, fs=7, ha="right", weight=w)
        y -= 0.62
        if i == 0:
            c.line((xt, y + 0.3), (16.4, y + 0.3), color=INK, lw=0.6)
    c.line((xt, y + 0.3), (16.4, y + 0.3), color=INK, lw=0.9)
    c.text(xt, y - 0.2, "Theo thẻ mô hình. Bản 14B chạy ở\nlượng tử hoá AWQ 4 bit, cấu trúc\ngiữ nguyên.", fs=6.5, color=MID, ha="left", va="top")
    return c


@fig
def fig_attn():
    c = Canvas(16.4, 8.2, "fig_attn")
    c.text(0.0, 7.9, "(a) Một khối chú ý truy vấn nhóm", fs=8.5, weight="bold", ha="left")
    H = c.box(0.0, 4.9, 1.5, 1.6, "n × d", GREY_F, MID, title="h", fs=8)
    Wq = c.box(2.4, 6.45, 2.2, 1.0, "d → 32 × 128", BLUE_F, NAVY, title="W_q", fs=7.5)
    Wk = c.box(2.4, 5.3, 2.2, 1.0, "d → 8 × 128", BLUE_F, NAVY, title="W_k", fs=7.5)
    Wv = c.box(2.4, 4.15, 2.2, 1.0, "d → 8 × 128", BLUE_F, NAVY, title="W_v", fs=7.5)
    c.arrow([(1.5, 5.7), (1.95, 5.7), (1.95, 6.95), (2.4, 6.95)]); c.arrow([(1.95, 5.82), (2.4, 5.82)])
    c.arrow([(1.95, 5.7), (1.95, 4.65), (2.4, 4.65)])
    N = c.box(5.3, 5.5, 2.6, 1.85, "RoPE trên q và k", BLUE_F, NAVY, title="Chuẩn hoá q, k", fs=7.5)
    c.arrow([Wq["r"], (5.3, 6.95)]); c.arrow([Wk["r"], (5.3, 5.8)])
    S = c.box(8.6, 4.3, 3.0, 3.05, "QKᵀ/√128 + M\nsoftmax từng hàng\nnhân với V\ntừng đầu riêng", GREEN_F, LEAF, title="Điểm chú ý", fs=7.5)
    c.arrow([(7.9, 6.7), (8.6, 6.7)]); c.arrow([(4.6, 4.65), (8.6, 4.65)])
    O = c.box(12.3, 5.0, 1.7, 1.6, "d × d", BLUE_F, NAVY, title="W_o", fs=7.5)
    c.arrow([(11.6, 5.8), (12.3, 5.8)])
    Y = c.box(14.7, 5.0, 1.7, 1.6, "n × d", GREY_F, MID, title="đầu ra", fs=7.5)
    c.arrow([(14.0, 5.8), (14.7, 5.8)])
    c.text(13.15, 4.6, "ghép 32 đầu", fs=6.5, color=MID)
    c.text(0.0, 3.35, "(b) Nhóm đầu truy vấn", fs=8.5, weight="bold", ha="left")
    for g in range(8):
        xg = 0.55 + g * 1.12
        c.ax.add_patch(Rectangle((xg - 0.32, 0.3), 0.64, 0.5, fc=GREEN_F, ec=LEAF, lw=0.8, zorder=2))
        c.text(xg, 0.55, f"KV{g+1}", fs=5.8)
        for dx, dy in [(-0.2, 2.2), (0.2, 2.2), (-0.2, 1.65), (0.2, 1.65)]:
            c.ax.add_patch(Circle((xg + dx, dy), 0.15, fc=BLUE_F, ec=NAVY, lw=0.7, zorder=3))
        c.ax.plot([xg, xg], [0.8, 1.45], color=MID, lw=0.7, zorder=1)
        c.ax.plot([xg - 0.2, xg, xg + 0.2], [1.5, 1.45, 1.5], color=MID, lw=0.7, zorder=1)
    c.text(4.9, 2.85, "32 đầu truy vấn, 8 nhóm bốn đầu, mỗi nhóm một cặp khoá, giá trị", fs=7, color=NAVY)
    c.text(4.9, -0.12, "Với 14B có 40 đầu truy vấn, mỗi nhóm năm đầu", fs=6.5, color=MID)
    xg0, yg0, cs = 11.4, 0.1, 0.36
    c.text(10.8, 3.35, "(c) Mặt nạ nhân quả", fs=8.5, weight="bold", ha="left")
    for i in range(8):
        for j in range(8):
            ok = j <= i
            c.ax.add_patch(Rectangle((xg0 + j * cs, yg0 + (7 - i) * cs), cs, cs, fc=("#B9CBE0" if ok else "white"), ec=LIGHT, lw=0.5, zorder=2))
    c.text(xg0 + 8 * cs + 0.2, yg0 + 4 * cs, "hàng i: token i\ncột j: token j\ntô màu khi j ≤ i", fs=6.5, ha="left", color=MID)
    return c


@fig
def fig_prompt():
    c = Canvas(16.4, 6.4, "fig_prompt")
    segs = [("Chỉ dẫn lược đồ", 3.0, GREY_F, MID), ("Mẫu 4", 2.5, "#EEF3F9", NAVY), ("Mẫu 3", 2.5, "#DCE7F3", NAVY),
            ("Mẫu 2", 2.5, "#C9DAEC", NAVY), ("Mẫu 1", 2.5, "#B5CBE3", NAVY), ("Câu hỏi q", 3.4, GREEN_F, LEAF)]
    x = 0.0
    c.text(0.0, 5.95, "Lời nhắc, đọc từ trái sang phải", fs=8.5, weight="bold", ha="left")
    xs = {}
    for lab, w, fc, ec in segs:
        b = c.box(x, 4.2, w - 0.12, 1.25, "", fc, ec, title=lab, fs=7.8)
        xs[lab] = b
        x += w
    c.text(8.05, 3.65, "mỗi mẫu gồm câu hỏi và đặc tả đúng, mẫu gần nhất với q nằm sát cuối", fs=7, color=MID)
    c.ax.plot([3.0, 12.88], [3.95, 3.95], color=NAVY, lw=0.8)
    q = xs["Câu hỏi q"]
    c.arrow([(q["c"][0], 4.2), (q["c"][0], 2.55)], label="giải mã tự hồi quy", lpos=0.55, loff=(-0.1, 0.0), lha="right", lfs=7)
    J = c.box(6.6, 0.35, 9.8, 2.2, '{"variables": {...}, "edges": [["V1","X"], ...],\n "unobserved": [], "query": "ate", "treatment": "X",\n "outcome": "Y", "probabilities": [...], "yes_if": "less"}',
              GREEN_F, LEAF, title="Đặc tả J, sinh từng token", fs=6.8, family=MONO, ha="left")
    V = c.box(0.0, 0.35, 5.0, 2.2, "json.loads thành công\nđồ thị không có chu trình\nbiến trong xác suất đã khai báo", SAND_F, RUST, title="Điều kiện chấp nhận", fs=7.8)
    c.arrow([J["l"], V["r"]], color=RUST, label="không đạt", lpos=0.5, loff=(0, -0.4), lfs=6.5, lcolor=RUST)
    return c


@fig
def fig_mach():
    c = Canvas(16.4, 4.4, "fig_mach")
    w, g = 3.4, 0.933
    spec = [("Giai đoạn một", "chuỗi suy luận\nlà chất trung gian\nnhân quả hay không", GREY_F, MID, "đo bằng can thiệp\ncó đáp án biết trước"),
            ("Chẩn đoán", "mô hình nhỏ đọc\nchuỗi, không suy luận\nqua chuỗi", BLUE_F, NAVY, "can thiệp ở bước đọc\nkhông cứu được kết quả"),
            ("Chuyển hướng", "đưa suy luận nhân\nquả ra khỏi mô hình", SAND_F, RUST, "phép hợp thành do\nbộ xác định thực hiện"),
            ("Giai đoạn hai", "engine định danh\nthay vai trò của\nkho văn bản", GREEN_F, LEAF, "mô hình lớn hơn 7B\nCLadder và dữ liệu bảng")]
    bx = []
    for i, (t, s, fc, ec, cap) in enumerate(spec):
        b = c.box(i * (w + g), 1.5, w, 2.3, s, fc, ec, title=t, fs=8.5)
        c.text(b["c"][0], 0.75, cap, fs=7, color=MID)
        bx.append(b)
    for a, b in zip(bx[:-1], bx[1:]):
        c.arrow([a["r"], b["l"]])
    return c


SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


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


@fig
def fig_mask():
    c = Canvas(16.4, 5.6, "fig_mask")
    rows = [("Chuỗi gốc", GREY_F, MID, "Bước 1: đạo diễn phim X là ... ⇒ Y", GREY_F, MID, "Bước 2: vợ của Y là ... ⇒ Z"),
            ("Che đơn lẻ", SAND_F, RUST, "Bước 1: [MASKED]", GREY_F, MID, "Bước 2: vợ của Y là ... ⇒ Z"),
            ("Che kèm phụ thuộc", SAND_F, RUST, "Bước 1: [MASKED]", SAND_F, RUST, "Bước 2: vợ của [MASKED] là ... ⇒ [MASKED]")]
    y = 4.0
    for lab, f1, e1, t1, f2, e2, t2 in rows:
        c.text(0.0, y + 0.6, lab, fs=8, ha="left", weight="bold")
        a = c.box(3.6, y, 5.0, 1.2, t1, f1, e1, fs=7.8)
        b = c.box(9.6, y, 6.8, 1.2, t2, f2, e2, fs=7.8)
        c.arrow([a["r"], b["l"]])
        y -= 1.9
    c.text(10.2, 3.55 - 1.9 + 0.0, "", fs=1)
    return c


@fig
def fig_prop():
    c = Canvas(16.4, 5.4, "fig_prop")
    xs = [1.0, 3.4, 5.8, 8.2, 10.6]
    vals = [3, 8, 11, 14, 20]
    N = [c.node(x, 1.2, f"$s_{i+1}$") for i, x in enumerate(xs)]
    for i in range(4):
        c.edge(N[i], N[i + 1])
    for x, v in zip(xs, vals):
        c.text(x, 0.4, str(v), fs=7.5, color=MID)
    iv = [15, 18, 24]
    M = [c.node(xs[i + 2], 3.9, f"$s_{i+3}'$", fc=SAND_F, ec=RUST) for i in range(3)]
    for i in range(2):
        c.edge(M[i], M[i + 1], color=RUST)
    for m, v in zip(M, iv):
        c.text(m["c"][0], 4.75, str(v), fs=7.5, color=RUST)
    c.text(xs[2] - 1.8, 3.9, "$do(s_3=15)$", fs=7.5, color=RUST, ha="center")
    c.box(12.4, 3.25, 4.0, 1.3, "đáp án = a* = 24", GREEN_F, LEAF, title="Lan truyền", fs=8)
    c.box(12.4, 0.55, 4.0, 1.3, "đáp án = a = 20", GREY_F, MID, title="Sửa lại", fs=8)
    c.arrow([(11.15, 3.9), (12.4, 3.9)], color=RUST)
    c.arrow([(11.15, 1.2), (12.4, 1.2)])
    return c


@fig
def fig_backdoor():
    c = Canvas(16.4, 5.9, "fig_backdoor")
    def tri(ox, cut):
        v = c.node(ox + 1.7, 3.8, "V₁"); x = c.node(ox + 0.4, 1.5, "X"); y = c.node(ox + 3.0, 1.5, "Y")
        c.edge(v, y); c.edge(x, y)
        if cut:
            c.edge(v, x, color=RUST, ls="--", head=False)
        else:
            c.edge(v, x)
        c.text(ox + 1.7, 4.55, "giới tính", fs=7, color=MID); c.text(ox + 0.4, 0.55, "anh trai", fs=7, color=MID); c.text(ox + 3.0, 0.55, "hồi phục", fs=7, color=MID)
    tri(0.2, False); tri(5.4, True)
    c.text(1.9, 5.65, "đồ thị của câu hỏi", fs=8, weight="bold"); c.text(7.1, 5.65, "sau can thiệp lên X", fs=8, weight="bold")
    c.text(1.9, -0.05, "", fs=1)
    c.text(7.1, -0.05, "", fs=1)
    c.text(11.3, 4.0, "Điều kiện hoá trên V₁ chặn đường\nX ← V₁ → Y, nên", fs=8, ha="left")
    c.text(11.3, 2.55, r"$P(y\mid do(x))=\sum_v P(y\mid x,v)\,P(v)$", fs=8, ha="left")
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
def fig_gate():
    c = Canvas(16.4, 7.6, "fig_gate")
    w, g = 3.5, 0.8
    xs = [i * (w + g) for i in range(4)]
    A = c.box(xs[0], 4.0, w, 1.8, "ý tưởng cần thử", GREY_F, MID, title="Hướng mới", fs=8.5)
    B = c.box(xs[1], 4.0, w, 1.8, "đo trần hoặc đo\nphân biệt bằng CPU,\ncó ngưỡng", BLUE_F, NAVY, title="Cổng CPU", fs=8.5)
    C = c.box(xs[2], 4.0, w, 1.8, "giả thuyết và ngưỡng\nghi trước khi chạy", BLUE_F, NAVY, title="Đăng ký", fs=8.5)
    D = c.box(xs[3], 4.0, w, 1.8, "tối đa hai giờ GPU\ntrên tập phát triển", GREEN_F, LEAF, title="Thăm dò", fs=8.5)
    E = c.box(xs[3], 1.0, w, 1.8, "sinh K ứng viên một lần\nlưu nguyên văn, nén", GREEN_F, LEAF, title="Sinh một lần", fs=8.5)
    F = c.box(xs[2], 1.0, w, 1.8, "ablation, placebo,\nbộ chọn, chạy lại\ntrên ứng viên đã lưu", BLUE_F, NAVY, title="Phân tích trên CPU", fs=8.5)
    G = c.box(xs[1], 1.0, w, 1.8, "ghi kết luận kể cả\nkhi kết quả âm", GREY_F, MID, title="Phán quyết", fs=8.5)
    X = c.box(xs[1], 6.5, w, 1.1, "bỏ hướng, ghi lý do", SAND_F, RUST, title="Cổng hỏng", fs=8.5)
    c.arrow([A["r"], B["l"]]); c.arrow([B["r"], C["l"]]); c.arrow([C["r"], D["l"]]); c.arrow([D["b"], E["t"]])
    c.arrow([E["l"], F["r"]]); c.arrow([F["l"], G["r"]])
    c.arrow([B["t"], X["b"]], color=RUST)
    return c


@fig
def fig_decomp():
    c = Canvas(16.4, 6.6, "fig_decomp")
    L, Wd = 0.5, 15.4
    pa, acc_a, acc_b = 0.846, 0.929, 0.729
    x_a = L + Wd * pa
    c.text(0.0, 6.2, "Tỷ lệ câu theo nhánh", fs=8, ha="left", weight="bold")
    c.box(L, 4.9, Wd * pa - 0.05, 1.0, "engine trả lời: 84,6%", GREEN_F, LEAF, fs=8)
    c.box(x_a, 4.9, Wd * (1 - pa), 1.0, "dự phòng 15,4%", SAND_F, RUST, fs=7.5)
    c.text(0.0, 3.7, "Đúng và sai trong từng nhánh", fs=8, ha="left", weight="bold")
    y = 2.4
    ca = Wd * pa * acc_a
    c.box(L, y, ca - 0.05, 1.0, "đúng 78,6%", "#CFE5D3", LEAF, fs=8)
    c.box(L + ca, y, Wd * pa - ca - 0.05, 1.0, "", "white", LEAF); c.text(L + ca + (Wd * pa - ca) / 2, 2.1, "sai 6,0%", fs=7, color=LEAF)
    cb = Wd * (1 - pa) * acc_b
    c.box(x_a, y, cb - 0.05, 1.0, "đúng 11,2%", "#F1D9BE", RUST, fs=6.5)
    c.box(x_a + cb, y, Wd * (1 - pa) - cb, 1.0, "", "white", RUST); c.text(x_a + cb + (Wd * (1 - pa) - cb) / 2 + 0.3, 2.1, "sai 4,2%", fs=7, color=RUST)
    c.text(L, 1.4, "độ đúng khi engine trả lời 92,9%", fs=7.5, color=LEAF, ha="left")
    c.text(L + Wd - 0.0, 1.4, "độ đúng nhánh dự phòng 72,9%", fs=7.5, color=RUST, ha="right")
    c.text(L, 0.7, "Tổng độ đúng = 0,846 × 0,929 + 0,154 × 0,729 = 0,786 + 0,112 = 0,898", fs=8.5, ha="left", weight="bold")
    return c


@fig
def fig_engine():
    c = Canvas(16.4, 11.4, "fig_engine")
    J = c.box(0.0, 9.6, 3.2, 1.4, "", GREY_F, MID, title="Đặc tả J", fs=8.5)
    G = c.box(4.2, 9.6, 5.0, 1.4, "đồ thị có hướng không chu trình\nbiến ẩn thành cạnh hai chiều", GREEN_F, LEAF, title="Dựng đồ thị G", fs=8.5)
    R = c.box(10.2, 9.6, 6.2, 1.4, "theo trường query của J", GREEN_F, LEAF, title="Bộ định tuyến", fs=8.5)
    c.arrow([J["r"], G["l"]]); c.arrow([G["r"], R["l"]])
    cols = [("marginal", "và correlation:\ntra oracle P(Y) hoặc\nP(Y|1) − P(Y|0)"),
            ("ate", "nếu không có X→Y: 0\ntìm tập cửa sau Z\nnếu không có Z: ID\nhoặc Wald, có công cụ"),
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
    c = Canvas(16.4, 8.4, "fig_tab")
    Dt = c.box(0.0, 5.6, 3.3, 2.0, "các cột, mô tả biến,\ncâu hỏi về hiệu ứng", GREY_F, MID, title="Bảng dữ liệu", fs=8.5)
    L = c.box(4.2, 5.6, 4.0, 2.0, "method, T, Y, kiểm soát\ncông cụ, biến chạy,\nthời gian", BLUE_F, NAVY, title="Mô hình sinh đặc tả", fs=8.5)
    V = c.box(9.1, 5.6, 3.2, 2.0, "rút lại đặc tả khi dữ\nliệu mâu thuẫn rõ", GREEN_F, LEAF, title="Bộ kiểm thiết kế", fs=8.5)
    E = c.box(13.2, 5.6, 3.2, 2.0, "OLS, 2SLS, DiD, TWFE\nRDD, PSM, IPW\ncửa trước", GREEN_F, LEAF, title="Bộ ước lượng", fs=8.0)
    c.arrow([Dt["r"], L["l"]]); c.arrow([L["r"], V["l"]]); c.arrow([V["r"], E["l"]])
    R = c.box(13.2, 2.6, 3.2, 1.5, "so với hiệu ứng đúng,\nchấp nhận sai lệch 5%", GREY_F, MID, title="Chấm điểm", fs=8.0)
    c.arrow([E["b"], R["t"]])
    r1 = c.box(9.1, 2.2, 3.2, 1.9, "nhị phân là bậc thang\ncủa một cột số,\nđủ 30 mức", SAND_F, RUST, title="Quy tắc R1", fs=7.3)
    r2 = c.box(4.2, 2.2, 4.0, 1.9, "DiD mà thời gian chỉ có\nhai giá trị: bỏ biến đơn vị", SAND_F, RUST, title="Quy tắc R2", fs=7.3)
    c.arrow([V["b"], (V["c"][0], 4.6), (r2["c"][0], 4.6), (r2["c"][0], 4.1)], color=RUST, ls="--", head=False); c.arrow([(V["c"][0], 4.6), (V["c"][0], 4.1)], color=RUST, ls="--", head=False)
    c.text(0.0, 1.5, "Trần của hệ: với đặc tả đúng do người gán, bộ ước lượng đạt 110 trên 143 mục (76,9%).", fs=8, ha="left")
    c.text(0.0, 0.7, "Đợt thăm dò trên tập phát triển: chọn đúng phương pháp ở 56,2% mục, trong khi biến T và Y đúng ở 96,9%.", fs=8, ha="left")
    return c


@fig
def fig_example():
    c = Canvas(16.4, 15.9, "fig_example")
    LW, CX, CW, RX = 2.8, 3.2, 10.4, 13.9
    rows = [
        ("1  Câu hỏi q", "dữ liệu CLadder", GREY_F, MID, 2.3),
        ("2  Truy hồi", "xác định", GREEN_F, LEAF, 1.4),
        ("3  Bước dịch", "mô hình ngôn ngữ", BLUE_F, NAVY, 3.0),
        ("4  Kiểm lược đồ", "xác định", GREEN_F, LEAF, 1.3),
        ("5  Engine", "xác định", GREEN_F, LEAF, 3.0),
        ("6  Quyết định", "xác định", GREEN_F, LEAF, 1.0),
        ("7  Bộ diễn đạt", "xác định", GREEN_F, LEAF, 1.7),
    ]
    gap = 0.42
    y = 15.9
    ys = []
    for lab, who, fc, ec, h in rows:
        y -= h
        ys.append((y, h))
        c.box(0.0, y, LW, h, who, fc, ec, title=lab, fs=7.6, ha="left")
        y -= gap
    for (yy, h), (lab, who, fc, ec, _) in zip(ys, rows):
        c.box(CX, yy, CW, h, "", "white", ec, lw=0.9)
    for (y0, h0), (y1, h1) in zip(ys[:-1], ys[1:]):
        c.arrow([(LW / 2, y0), (LW / 2, y1 + h1)], ms=6)
    y1, h1 = ys[0]
    lines = ["Imagine a self-contained, hypothetical world with only the following",
             "conditions. Gender has a direct effect on treatment and recovery. Treatment",
             "has a direct effect on recovery. For patients who are not male and not",
             "receiving treatment, the probability of recovery is 4%. ... not male and",
             "receiving treatment ... 25%. ... male and not receiving treatment ... 76%.",
             "... male and receiving treatment ... 97%. The overall probability of male",
             "gender is 43%. Will receives treatment increase the chance of recovery?"]
    c.text(CX + 0.2, y1 + h1 - 0.2, "\n".join(lines), fs=6.2, ha="left", va="top")
    c.text(RX, y1 + h1 / 2, "câu 3529, loại ate,\nnhãn đúng: yes", fs=6.8, color=MID, ha="left")
    y2, h2 = ys[1]
    c.text(CX + 0.2, y2 + h2 - 0.25, 'Khung câu hỏi: "Will V V increase the chance of V?"', fs=7, ha="left", va="top")
    c.text(CX + 0.2, y2 + h2 - 0.8, "lấy 4 lời giải mẫu có khung gần nhất, mỗi mẫu gồm câu hỏi và đặc tả đúng", fs=6.8, ha="left", va="top")
    c.text(RX, y2 + h2 / 2, "lời nhắc: chỉ dẫn,\n4 mẫu, câu hỏi", fs=6.8, color=MID, ha="left")
    y3, h3 = ys[2]
    j = ['{"variables": {"V1": "gender", "X": "treatment", "Y": "recovery"},',
         ' "edges": [["V1","X"], ["V1","Y"], ["X","Y"]], "unobserved": [],',
         ' "query": "ate", "treatment": "X", "outcome": "Y",',
         ' "probabilities": [',
         '   {"event": {"Y":1}, "given": {"V1":0,"X":0}, "p": 0.04},',
         '   {"event": {"Y":1}, "given": {"V1":0,"X":1}, "p": 0.25}, ...,',
         '   {"event": {"V1":1}, "given": {}, "p": 0.43}],',
         ' "yes_if": "greater"}']
    c.text(CX + 0.2, y3 + h3 - 0.2, "\n".join(j), fs=5.9, ha="left", va="top", family=MONO)

    def mini(ox, oy, hl=False):
        v = c.node(ox + 1.0, oy + 1.1, "V₁", rad=0.34, fs=6.8, fc=("#F1D9BE" if hl else BLUE_F), ec=(RUST if hl else NAVY))
        x = c.node(ox + 0.3, oy + 0.1, "X", rad=0.34, fs=6.8); yv = c.node(ox + 1.7, oy + 0.1, "Y", rad=0.34, fs=6.8)
        c.edge(v, x, ms=5); c.edge(v, yv, ms=5); c.edge(x, yv, ms=5)
    mini(RX + 0.1, y3 + 1.25)
    c.text(RX + 1.1, y3 + 0.55, "đồ thị trong đặc tả", fs=6.5, color=MID)
    y4, h4 = ys[3]
    c.text(CX + 0.2, y4 + h4 / 2, "✓ JSON phân tích được      ✓ đồ thị không có chu trình\n✓ mọi biến trong bảng xác suất đã khai báo", fs=7, ha="left", color=LEAF)
    c.text(RX, y4 + h4 / 2, "đạt, sang engine", fs=6.8, color=MID, ha="left")
    y5, h5 = ys[4]
    c.text(CX + 0.2, y5 + h5 - 0.22, "Có đường có hướng X → Y. Tìm tập Z không chứa hậu duệ của X\nvà chặn đường X ← V₁ → Y. Z = {V₁} thỏa tiêu chí cửa sau.", fs=6.9, ha="left", va="top")
    c.text(CX + 0.2, y5 + h5 - 1.15, r"$\tau=\sum_{v}P(v)\,[P(y\mid 1,v)-P(y\mid 0,v)]$", fs=8, ha="left", va="top")
    c.text(CX + 0.2, y5 + h5 - 1.95, r"$=0{,}57\,(0{,}25-0{,}04)+0{,}43\,(0{,}97-0{,}76)=0{,}1197+0{,}0903=0{,}210$", fs=7.6, ha="left", va="top")
    mini(RX + 0.1, y5 + 1.2, hl=True)
    c.text(RX + 1.1, y5 + 0.5, "tập điều chỉnh Z", fs=6.5, color=RUST)
    y6, h6 = ys[5]
    c.text(CX + 0.2, y6 + h6 / 2, r"$\tau=0{,}210>0$ và yes_if là greater, nên đáp án là yes", fs=7.6, ha="left")
    c.text(RX, y6 + h6 / 2, "khớp nhãn", fs=6.8, color=LEAF, ha="left")
    y7, h7 = ys[6]
    t7 = ["Cấu trúc: giới tính ảnh hưởng đến điều trị và hồi phục;",
          "điều trị ảnh hưởng đến hồi phục.",
          "Đại lượng được hỏi: hiệu ứng nhân quả trung bình của điều trị.",
          "Tập điều chỉnh: giới tính. Giá trị tính được: +0,210. Đáp án: yes."]
    c.text(CX + 0.2, y7 + h7 - 0.2, "\n".join(t7), fs=6.8, ha="left", va="top")
    c.text(RX, y7 + h7 / 2, "dựng từ vết\ncủa engine", fs=6.8, color=MID, ha="left")
    return c


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    bad = 0
    for n in names:
        cv = FIGS[n]()
        bad += cv.save(os.path.join(OUT, n + ".pdf"))
        print("ok", n)
    print("tổng cảnh báo:", bad)

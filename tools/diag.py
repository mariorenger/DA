"""Thư viện vẽ sơ đồ cho báo cáo (matplotlib, vector PDF). Đơn vị toạ độ là cm, trục y hướng lên.
Có kiểm tra tự động: chữ tràn khỏi khung, hai khối chữ chồng nhau, mũi tên cắt ngang chữ."""
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import figstyle
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
from matplotlib.path import Path
from matplotlib.transforms import Bbox

from figstyle import serif_at, NAVY, RUST, LEAF, MID, INK, LIGHT, BLUE_F, GREEN_F, SAND_F, GREY_F, SERIF, MONO


_MATH = {"θ": r"$\theta$", "τ": r"$\tau$", "ᵀ": r"$^{\top}$", "⁶": r"$^{6}$", "⇒": r"$\Rightarrow$", "≤": r"$\leq$", "⊙": r"$\odot$", "⊥": r"$\bot$",
         "⋮": r"$\vdots$", "✓": "•"}
_MATH.update({c: f"$_{{{i}}}$" for i, c in enumerate("₀₁₂₃₄₅₆₇₈₉")})


def fix_text(s):
    """Ký tự toán không có trong Latin Modern Roman được đổi sang mathtext (phông Computer Modern, cùng họ)."""
    return "".join(_MATH.get(ch, ch) for ch in s) if isinstance(s, str) and "$" not in s else s


class Canvas:
    def __init__(self, W, H, name="", pad=0.25):
        self.W, self.H, self.name, self.pad = W, H, name, pad
        self.fig = plt.figure(figsize=((W + 2 * pad) / 2.54, (H + 2 * pad) / 2.54))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(-pad, W + pad); self.ax.set_ylim(-pad, H + pad); self.ax.axis("off")
        self.boxes = []
        self.texts = []      # (Text, owner_box_bbox or None)
        self.arrows = []     # list of polylines in data coords
        self.warn = []

    # ---------- khối cơ bản ----------
    def text(self, x, y, s, fs=8, color=INK, ha="center", va="center", weight="normal", style="normal", family=None, **kw):
        s = fix_text(s); fs = max(fs, figstyle.FS_MIN)
        t = self.ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style,
                         family=family or serif_at(fs), linespacing=1.25, zorder=5, **kw)
        self.texts.append((t, None))
        return t

    def box(self, x, y, w, h, s="", fc=BLUE_F, ec=NAVY, fs=8, lw=0.8, color=INK, ha="center", weight="normal",
            r=0.15, ls="-", title=None, pad=0.18, family=None):
        """(x,y) là góc trái dưới. Nếu có title thì dòng đầu in đậm ở trên, phần s bên dưới."""
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)
        self.ax.add_patch(p)
        s, title = fix_text(s), fix_text(title); fs = max(fs, figstyle.FS_MIN)
        bb = Bbox([[x, y], [x + w, y + h]])
        self.boxes.append(bb)
        tx = x + w / 2 if ha == "center" else x + pad
        if title and s:
            t1 = self.ax.text(tx, y + h - pad, title, fontsize=fs, color=color, ha=ha, va="top", fontweight="bold", zorder=5, family=serif_at(fs))
            t2 = self.ax.text(tx, y + h - pad - fs * 0.0353 * 1.55, s, fontsize=max(fs - 0.5, figstyle.FS_MIN), color=color, ha=ha, va="top", zorder=5,
                              linespacing=1.3, family=family or serif_at(max(fs - 0.5, figstyle.FS_MIN)))
            self.texts += [(t1, bb), (t2, bb)]
        elif title:
            t = self.ax.text(tx, y + h / 2, title, fontsize=fs, color=color, ha=ha, va="center", fontweight="bold", zorder=5, family=serif_at(fs))
            self.texts.append((t, bb))
        elif s:
            t = self.ax.text(tx, y + h / 2, s, fontsize=fs, color=color, ha=ha, va="center", fontweight=weight, zorder=5,
                             linespacing=1.3, family=family or serif_at(fs))
            self.texts.append((t, bb))
        return dict(x=x, y=y, w=w, h=h, l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y + h), b=(x + w / 2, y),
                    c=(x + w / 2, y + h / 2), bb=bb)

    def node(self, x, y, s, rad=0.45, fc=BLUE_F, ec=NAVY, ls="-", fs=8.5, color=INK):
        self.ax.add_patch(Circle((x, y), rad, fc=fc, ec=ec, lw=0.9, ls=ls, zorder=3))
        t = self.ax.text(x, y, fix_text(s), fontsize=max(fs, figstyle.FS_MIN), ha="center", va="center", color=color, zorder=5, family=serif_at(max(fs, figstyle.FS_MIN)))
        self.texts.append((t, Bbox([[x - rad, y - rad], [x + rad, y + rad]])))
        return dict(c=(x, y), rad=rad)

    def arrow(self, pts, color=NAVY, lw=1.0, ls="-", head=True, ms=7, label=None, lpos=0.5, loff=(0, 0.28), lfs=7, lcolor=None,
              lha="center", shrink=0.0):
        """pts: danh sách điểm (đường gấp khúc trực giao hoặc thẳng). Mũi tên ở điểm cuối."""
        pts = [tuple(map(float, p)) for p in pts]
        xs, ys = zip(*pts)
        # thân
        if len(pts) > 2:
            self.ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=1, solid_capstyle="butt")
        a = FancyArrowPatch(pts[-2], pts[-1], arrowstyle=f"-|>,head_length={ms/10:.2f},head_width={ms/22:.2f}" if head else "-",
                            color=color, lw=lw, ls=ls, zorder=1, shrinkA=0, shrinkB=0, mutation_scale=10)
        self.ax.add_patch(a)
        self.arrows.append(np.array(pts))
        if label:
            seg = self._point_at(pts, lpos)
            t = self.text(seg[0] + loff[0], seg[1] + loff[1], label, fs=lfs, color=lcolor or color, ha=lha)
        return pts

    def _point_at(self, pts, f):
        P = np.array(pts); d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        s = f * d[-1]; i = min(np.searchsorted(d, s, side="right") - 1, len(P) - 2)
        u = (s - d[i]) / max(d[i + 1] - d[i], 1e-9)
        return P[i] + u * (P[i + 1] - P[i])

    def edge(self, a, b, color=NAVY, lw=1.0, ls="-", curve=0.0, ms=7, head=True, z=1, check=True):
        """Cạnh giữa hai nút tròn (từ node()), rút ngắn theo bán kính. curve>0 uốn sang trái hướng đi."""
        (x0, y0), (x1, y1) = a["c"], b["c"]
        d = np.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / d, (y1 - y0) / d
        sa, sb = a["rad"] * 28.35 + 1.0, b["rad"] * 28.35 + 1.5
        p = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=f"-|>,head_length={ms/10:.2f},head_width={ms/22:.2f}" if head else "-",
                            color=color, lw=lw, ls=ls, zorder=z, shrinkA=sa, shrinkB=sb, mutation_scale=10,
                            connectionstyle=f"arc3,rad={curve}")
        self.ax.add_patch(p)
        # xấp xỉ đường để kiểm tra va chạm
        mx, my = (x0 + x1) / 2 - uy * curve * d / 2 * -1 * 0, (y0 + y1) / 2
        px, py = (x0 + x1) / 2 + (y1 - y0) * (-curve) * 0.5 * -1, (y0 + y1) / 2 - (x1 - x0) * (-curve) * 0.5 * -1
        if check: self.arrows.append(np.array([(x0 + ux * a["rad"], y0 + uy * a["rad"]), (px, py), (x1 - ux * b["rad"], y1 - uy * b["rad"])]))
        return p

    def line(self, p0, p1, color=LIGHT, lw=0.8, ls="-"):
        self.ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=lw, ls=ls, zorder=1)

    def rect(self, x, y, w, h, fc="none", ec=LIGHT, lw=0.8, ls="--", r=0.2, z=0):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    # ---------- kiểm tra và lưu ----------
    def check(self):
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        inv = self.ax.transData.inverted()
        boxes = []
        for t, owner in self.texts:
            if not t.get_text().strip():
                continue
            bb = t.get_window_extent(r)
            d = Bbox(inv.transform(bb.get_points()))
            dw = 0.03 * (d.x1 - d.x0); d = Bbox([[d.x0 - dw, d.y0], [d.x1 + dw, d.y1]])   # LaTeX sắp chữ rộng hơn số đo Agg khoảng 3%
            boxes.append((t, d, owner))
            if owner is not None:
                if d.x0 < owner.x0 + 0.02 or d.x1 > owner.x1 - 0.02 or d.y0 < owner.y0 + 0.02 or d.y1 > owner.y1 - 0.02:
                    self.warn.append(f"[{self.name}] chữ tràn khung: {t.get_text()[:40]!r} ({d.x0:.2f},{d.y0:.2f},{d.x1:.2f},{d.y1:.2f}) khung {owner.bounds}")
            if d.x0 < -self.pad or d.x1 > self.W + self.pad or d.y0 < -self.pad or d.y1 > self.H + self.pad:
                self.warn.append(f"[{self.name}] chữ ngoài canvas: {t.get_text()[:40]!r}")
        for (t1, d1, o1), (t2, d2, o2) in itertools.combinations(boxes, 2):
            if d1.overlaps(d2):
                ix = min(d1.x1, d2.x1) - max(d1.x0, d2.x0); iy = min(d1.y1, d2.y1) - max(d1.y0, d2.y0)
                if ix > 0.03 and iy > 0.03:
                    self.warn.append(f"[{self.name}] chữ chồng: {t1.get_text()[:25]!r} và {t2.get_text()[:25]!r}")
        # mũi tên cắt ngang khung không phải điểm đầu hoặc cuối của nó
        for P in self.arrows:
            for bb in self.boxes:
                for a, b in zip(P[:-1], P[1:]):
                    n = 40
                    pts = [a + (b - a) * t for t in np.linspace(0, 1, n)]
                    inside = [bb.x0 + 0.05 < q[0] < bb.x1 - 0.05 and bb.y0 + 0.05 < q[1] < bb.y1 - 0.05 for q in pts]
                    if any(inside):
                        self.warn.append(f"[{self.name}] mũi tên đi xuyên khung {bb.bounds}")
                        break
        # hai mũi tên cắt nhau (bỏ qua chạm ở đầu mút hoặc chữ T)
        def seg_x(p1, p2, p3, p4):
            d = lambda a, b, c: (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
            d1, d2, d3, d4 = d(p3, p4, p1), d(p3, p4, p2), d(p1, p2, p3), d(p1, p2, p4)
            return d1 * d2 < -1e-9 and d3 * d4 < -1e-9
        for i, P in enumerate(self.arrows):
            for Q in self.arrows[i + 1:]:
                for a, b in zip(P[:-1], P[1:]):
                    for c_, d_ in zip(Q[:-1], Q[1:]):
                        if seg_x(a, b, c_, d_):
                            self.warn.append(f"[{self.name}] hai mũi tên cắt nhau gần {tuple(np.round(a,1))}")
        for P in self.arrows:
            path = Path(P)
            for t, d, o in boxes:
                shrink = Bbox([[d.x0 - 0.08, d.y0 - 0.08], [d.x1 + 0.08, d.y1 + 0.08]])
                if path.intersects_bbox(shrink, filled=False):
                    self.warn.append(f"[{self.name}] mũi tên cắt chữ: {t.get_text()[:30]!r}")
        return self.warn

    def save(self, path):
        w = self.check()
        for x in w:
            print("CẢNH BÁO", x)
        svgdir = os.path.join(os.path.dirname(path), "svg"); os.makedirs(svgdir, exist_ok=True)
        matplotlib.rcParams["svg.fonttype"] = "none"                      # chữ giữ dạng văn bản để sửa tay trong Inkscape hoặc draw.io
        self.fig.savefig(os.path.join(svgdir, os.path.basename(path).replace(".pdf", ".svg")), format="svg", facecolor="white")
        os.makedirs("/tmp/diagpng", exist_ok=True)
        self.fig.savefig("/tmp/diagpng/" + os.path.basename(path).replace(".pdf", ".png"), format="png", dpi=110, facecolor="white")
        figstyle.save_pdf(self.fig, path)
        plt.close(self.fig)
        return len(w)

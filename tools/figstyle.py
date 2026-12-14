"""Kiểu dùng chung cho mọi hình của báo cáo (xem paper/report/FIGURES.md).
Phông: Latin Modern Roman và Latin Modern Mono, cùng phông với văn bản LaTeX, đã kiểm có đủ chữ cái tiếng Việt.
Kích thước: hình vẽ đúng kích thước in (toàn trang 16,9 cm bằng chiều rộng văn bản, nửa trang 8,2 cm), chèn vào LaTeX không co giãn.
Cỡ chữ: 8 pt cho nội dung, 7 pt tối thiểu. Một màu cố định cho mỗi hệ thống."""
import matplotlib
from matplotlib import font_manager as fm

LM = "/usr/share/texmf/fonts/opentype/public/lm/"
for f in ("lmroman7-regular.otf","lmroman7-bold.otf","lmroman7-italic.otf","lmroman8-regular.otf","lmroman8-bold.otf","lmroman8-italic.otf","lmroman9-regular.otf","lmroman9-bold.otf","lmroman9-italic.otf","lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf", "lmroman10-bolditalic.otf", "lmmono10-regular.otf", "lmmono10-italic.otf"):
    fm.fontManager.addfont(LM + f)
SERIF, MONO = "Latin Modern Roman", "Latin Modern Mono"


def serif_at(fs):
    """Họ LM Roman theo cỡ quang học mà lmodern chọn ở cỡ chữ fs (chữ cỡ nhỏ rộng hơn), để số đo khi kiểm khớp với bản in bằng LaTeX."""
    return "LM Roman " + ("10" if fs >= 9.5 else "9" if fs >= 8.25 else "8" if fs >= 7.75 else "7")
CM = 1 / 2.54
W_FULL, W_HALF = 16.9 * CM, 8.2 * CM            # inch
FS, FS_MIN = 8.0, 7.0

# bảng màu: xanh đậm là hệ đề xuất, các màu còn lại cho baseline, tông nhạt cho nền khối
INK, MID, GRID, LIGHT = "#1F2937", "#6B7280", "#E5E7EB", "#D1D5DB"
NAVY, RUST, LEAF, GOLD, GREY, SLATE = "#1F3A5F", "#9A3412", "#2F6B3A", "#B8860B", "#9CA3AF", "#6B7280"
BLUE_F, GREEN_F, SAND_F, GREY_F = "#E6EEF7", "#E4F0E6", "#F8EEE2", "#F3F4F6"
SYSTEM_COLOR = {                      # tên hệ thống đúng như trong chú giải của báo cáo
    "Suy luận ngắn": GREY, "Suy nghĩ giới hạn": GOLD, "Suy nghĩ đầy đủ": SLATE, "Lời giải mẫu văn bản": RUST, "Engine": NAVY,
    "Chương trình một mẫu": GREY, "Chương trình tự nhất quán": GOLD, "Đặc tả và engine": "#7B93B5", "Đặc tả, bộ kiểm và engine": NAVY,
}


def apply():
    matplotlib.rcParams.update({
        "font.family": SERIF, "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS_MIN, "ytick.labelsize": FS_MIN, "legend.fontsize": FS_MIN,
        "mathtext.fontset": "cm", "pdf.fonttype": 3, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MID,
        "axes.labelcolor": INK, "xtick.color": MID, "ytick.color": MID, "axes.linewidth": 0.6, "grid.color": GRID, "grid.linewidth": 0.5,
    })


PGF_PREAMBLE = (r"\usepackage[utf8]{inputenc}\usepackage[T5]{fontenc}\usepackage{lmodern}\usepackage{amsmath,amssymb}" +
                r"\DeclareUnicodeCharacter{221A}{\ensuremath{\surd}}\DeclareUnicodeCharacter{2192}{\ensuremath{\rightarrow}}\DeclareUnicodeCharacter{2190}{\ensuremath{\leftarrow}}\DeclareUnicodeCharacter{2248}{\ensuremath{\approx}}\DeclareUnicodeCharacter{2260}{\ensuremath{\neq}}\DeclareUnicodeCharacter{2208}{\ensuremath{\in}}\DeclareUnicodeCharacter{2211}{\ensuremath{\sum}}\DeclareUnicodeCharacter{03C4}{\ensuremath{\tau}}\DeclareUnicodeCharacter{03B8}{\ensuremath{\theta}}\DeclareUnicodeCharacter{2299}{\ensuremath{\odot}}\DeclareUnicodeCharacter{22A5}{\ensuremath{\bot}}\DeclareUnicodeCharacter{22C5}{\ensuremath{\cdot}}\DeclareUnicodeCharacter{00B7}{\ensuremath{\cdot}}\DeclareUnicodeCharacter{2223}{\ensuremath{\mid}}\DeclareUnicodeCharacter{03B1}{\ensuremath{\alpha}}\DeclareUnicodeCharacter{03B2}{\ensuremath{\beta}}\DeclareUnicodeCharacter{03BC}{\ensuremath{\mu}}\DeclareUnicodeCharacter{2193}{\ensuremath{\downarrow}}\DeclareUnicodeCharacter{2191}{\ensuremath{\uparrow}}\DeclareUnicodeCharacter{21D2}{\ensuremath{\Rightarrow}}\DeclareUnicodeCharacter{2282}{\ensuremath{\subset}}\DeclareUnicodeCharacter{2286}{\ensuremath{\subseteq}}\DeclareUnicodeCharacter{2264}{\ensuremath{\leq}}\DeclareUnicodeCharacter{2265}{\ensuremath{\geq}}\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}\DeclareUnicodeCharacter{00B1}{\ensuremath{\pm}}\DeclareUnicodeCharacter{2212}{\ensuremath{-}}\DeclareUnicodeCharacter{00BD}{\ensuremath{\tfrac12}}\DeclareUnicodeCharacter{1D40}{\ensuremath{^{\top}}}\DeclareUnicodeCharacter{2026}{\ldots{}}\DeclareUnicodeCharacter{2022}{\textbullet{}}")


def save_pdf(fig, path):
    """PDF do chính LaTeX sắp chữ (backend pgf, pdflatex, gói lmodern với T5): phông trong hình là phông Type 1 của văn bản, cùng họ và cùng
    kích thước danh nghĩa với thân bài. Layout đã kiểm bằng backend Agg với cùng phông OpenType nên số đo gần như trùng."""
    matplotlib.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "pgf.preamble": PGF_PREAMBLE})
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_fontfamily() and MONO in t.get_fontfamily():
            t.set_family("monospace")
            if "$" not in t.get_text():
                t.set_text(t.get_text().replace("{", r"\{").replace("}", r"\}"))
    import re
    for t in fig.findobj(matplotlib.text.Text):
        if "$" in t.get_text():
            t.set_text(re.sub(r"\$([^$]+)\$", lambda m: "$\\textstyle " + m.group(1) + "$", t.get_text()))     # công thức trong chữ dùng cỡ chữ thường, không phải displaystyle
    fig.savefig(path, backend="pgf", facecolor="white")


apply()

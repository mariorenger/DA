"""Kiểu dùng chung cho mọi hình của báo cáo (xem paper/report/FIGURES.md).
Phông: Latin Modern Roman và Latin Modern Mono, cùng phông với văn bản LaTeX, đã kiểm có đủ chữ cái tiếng Việt.
Kích thước: hình vẽ đúng kích thước in (toàn trang 16,9 cm bằng chiều rộng văn bản, nửa trang 8,2 cm), chèn vào LaTeX không co giãn.
Cỡ chữ: 8 pt cho nội dung, 7 pt tối thiểu. Một màu cố định cho mỗi hệ thống."""
import matplotlib
from matplotlib import font_manager as fm

LM = "/usr/share/texmf/fonts/opentype/public/lm/"
for f in ("lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf", "lmroman10-bolditalic.otf", "lmmono10-regular.otf", "lmmono10-italic.otf"):
    fm.fontManager.addfont(LM + f)
SERIF, MONO = "Latin Modern Roman", "Latin Modern Mono"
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


apply()

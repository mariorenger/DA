"""Sơ đồ kiến trúc để review: hệ engine (đã chạy) và hướng chưng cất có IIT (đề xuất). Ghi docs/figures/arch_review.png"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"] = "DejaVu Sans"
C = dict(llm="#dbe9f6", eng="#f6dcc8", data="#e5e5e5", loss="#e3f1d9", edge="#33415c", txt="#1b1b1b")
fig, ax = plt.subplots(figsize=(15, 9.6)); ax.set_xlim(0, 150); ax.set_ylim(0, 96); ax.axis("off")
def box(x, y, w, h, t, fc, fs=9.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=C["edge"], lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=C["txt"], fontweight="bold" if bold else "normal", linespacing=1.35)
def arr(x1, y1, x2, y2, t=None, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, lw=1.3, color=C["edge"], linestyle=ls))
    if t: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.6, t, ha="center", fontsize=8, color=C["edge"])
# Panel A
ax.text(2, 93, "A. Hệ engine (đã chạy, Rounds 61 đến 81): logic nhân quả là TÍNH TOÁN tất định", fontsize=12, fontweight="bold", color=C["edge"])
box(2, 70, 24, 16, "Câu hỏi\n(đồ thị và số nêu trong lời)\n+ 4 ví dụ có chú thích\n(truy hồi TF-IDF)", C["data"])
box(33, 70, 28, 16, "LLM dịch (chỉ đọc hiểu)\nsinh JSON: biến, cạnh,\ntruy vấn, bảng xác suất", C["llm"])
box(68, 70, 34, 16, "Engine tất định (không phải LLM)\nthuật toán định danh (do-calculus,\nback-door, front-door, ID)\n+ tính ước lượng từ bảng", C["eng"], bold=True)
box(109, 70, 18, 16, "Kết luận\nđược KHÓA\n(yes/no, công thức)", C["loss"])
box(132, 70, 16, 16, "LLM viết\nlời giải thích\ntừ báo cáo\ncủa engine", C["llm"])
for a, b in [(26, 33), (61, 68), (102, 109), (127, 132)]: arr(a, 78, b, 78)
ax.text(2, 64, "Kết quả 1100 câu CLadder chưa thấy (Qwen3-8B): 90,3 so với CoT 73,7 (+16,6) và RAG tự nhất quán 75,1 (+15,2), token thấp hơn. Engine sai khi LLM dịch sai: Phi-4 (dịch 43% đúng) không hơn CoT.", fontsize=9, color=C["txt"])
# Panel B
ax.text(2, 57, "B. Hướng chưng cất vào trọng số (đề xuất, IIT chế độ chỉ đáp án): logic nhân quả nằm TRONG LLM, như CoT nhưng được huấn luyện", fontsize=12, fontweight="bold", color=C["edge"])
ax.text(2, 53, "Huấn luyện (offline, 2×T4, QLoRA)", fontsize=10, fontweight="bold", color=C["txt"])
box(2, 35, 27, 14, "Bộ sinh v3\nđồ thị ngẫu nhiên 4 đến 7 nút\ncâu ghép, nhiều cách diễn đạt\n(không đẳng cấu CLadder)", C["data"], fs=8.6)
box(34, 35, 33, 14, "Engine = giáo viên và bộ kiểm\nnhãn đúng, tập hiệu chỉnh\nV1: có đường back-door mở\nV2: tập Z hợp lệ", C["eng"], fs=8.8, bold=True)
box(72, 35, 28, 14, "Cặp phản thực: khác\nđúng MỘT cạnh (đáp án đổi,\nvăn bản gần như giữ)\n+ chuỗi suy diễn / đáp án", C["data"], fs=8.8)
box(107, 35, 41, 14, "LLM 8B đông lạnh + LoRA\nloss = LM (đáp án)  +  λ · IIT\nIIT: hoán đổi V1, V2 giữa hai câu ở không\ngian con lớp giữa; đầu ra phải đổi như engine", C["llm"], fs=8.4, bold=True)
for a, b in [(29, 34), (67, 72), (100, 107)]: arr(a, 42, b, 42)
ax.text(2, 29, "Suy luận (online): không engine, không JSON, không đồ thị dựng sẵn", fontsize=10, fontweight="bold", color=C["txt"])
box(2, 12, 24, 13, "Câu hỏi nhân quả\nbằng văn xuôi", C["data"])
box(33, 12, 42, 13, "LLM + LoRA (một lần gọi)\nbiến nội tại 'back-door mở', 'Z hợp lệ'\ntrong trọng số, trả lời trực tiếp", C["llm"], bold=True)
box(82, 12, 26, 13, "Đáp án\n(có thể kèm chuỗi ngắn)", C["loss"])
arr(26, 18.5, 33, 18.5); arr(75, 18.5, 82, 18.5)
arr(127, 35, 56, 25.5, "trọng số LoRA", ls="--")
box(115, 5, 33, 20, "Ba phép kiểm (đặt trước)\n1. Hành vi: cặp đổi một cạnh\n2. Cơ chế: IIA, xoay ngẫu nhiên,\n    nhãn xáo, ablate không gian con\n3. Nội hóa: không kém trace-v3\n    quá 3 điểm, dưới 5% token", C["loss"], fs=8.4)
ax.text(2, 7.5, "Đã đo (SFT, chưa có IIT): backadj Qwen3-8B 77,0 đến 84,8 (gốc 49,9), Llama 87 đến 90 (gốc 46,7);\nate không tăng; đối chứng ans ở Llama 78,2.", fontsize=8.8, color=C["txt"], linespacing=1.4)
ax.text(2, 1.5, "Chưa đo: IIT, IIA, bộ văn bản thứ hai (CaLM Lite), đối chứng cùng ngân sách.\nMàu: xanh dương = LLM, cam = engine tất định, xanh lá = kết quả, xám = dữ liệu.", fontsize=8.8, color=C["txt"], linespacing=1.4)
fig.savefig("docs/figures/arch_review.png", dpi=170, bbox_inches="tight", facecolor="white")

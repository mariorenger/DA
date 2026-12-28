"""Đo văn phong của báo cáo tiếng Việt (chỉ cảnh báo, không chặn).

Dùng: python3 tools/style_report.py <file.tex> [...]
Đếm theo chữ cách nhau bằng khoảng trắng. Ngưỡng theo docs/CHUAN_BAO_CAO.md mục 5c.
"""
import re, sys

NOI = ["tuy nhiên", "tuy vậy", "vì vậy", "do đó", "bên cạnh đó", "ngoài ra", "hơn nữa", "mặt khác", "trong khi đó", "nhờ vậy", "như vậy"]


def clean(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = t.split(r"\begin{document}")[-1].split(r"\section*{Tài liệu")[0]
    t = re.sub(r"\\begin\{frame\}(\[[^\]]*\])?\{Tài liệu.*?\\end\{frame\}", "\n\n", t, flags=re.S)
    t = re.sub(r"\\begin\{frame\}(\[[^\]]*\])?\{[^\n]*|\\end\{frame\}", "\n\n", t)
    t = re.sub(r"\\\[.*?\\\]", "\n\n", t, flags=re.S)
    t = re.sub(r"\\(hinh|bang)\{[^\n]*", "\n\n", t)
    t = re.sub(r"\\vspace\*?\{[^}]*\}", "\n\n", t)
    t = re.sub(r"\\(ghichu|chot|y)\{", "\n\n{", t)
    for env in ("table", "figure", "thuattoan", "equation", "tikzpicture", "tabularx", "tabular"):
        t = re.sub(r"\\begin\{%s\}.*?\\end\{%s\}" % (env, env), "\n\n", t, flags=re.S)
    t = re.sub(r"\\(sub)*section\*?\{[^\n]*", "\n\n", t)
    t = re.sub(r"\\cih?\{[^}]*\}\{[^}]*\}", "", t)
    t = re.sub(r"\$[^$]*\$", "K", t)
    t = re.sub(r"\\(label|input|caption|eqref|ref)\{[^}]*\}", "1", t)
    t = re.sub(r"\\textbf\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    return re.sub(r"[{}~\\]", " ", t)


def main(path):
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", clean(open(path, encoding="utf-8").read()))]
    paras = [p for p in paras if len(p.split()) > 12]
    L, nn = [], 0
    for p in paras:
        s = [x for x in re.split(r"(?<=[.!?])\s+(?=[A-ZĐÀ-Ỵ])", re.sub(r"et al\.", "et al", p)) if x]
        n = [len(x.split()) for x in s]
        L += n
        low = p.lower()
        nn += sum(low.count(w) for w in NOI)
        for i in range(len(n) - 2):
            if max(n[i:i + 3]) <= 12:
                print(f"BA CÂU NGẮN  {n[i:i+3]}: {s[i][:70]}")
        for x, k in zip(s, n):
            if k > 45:
                print(f"CÂU DÀI {k}: {x[:90]}")
            if re.match(r"(Bảng|Hình) 1 (trình bày|cho thấy|nêu|liệt kê)", x):
                print(f"MỞ BẰNG BẢNG: {x[:90]}")
        if sum(n) > 190:
            print(f"ĐOẠN DÀI {sum(n)}: {p[:70]}")
    L.sort()
    w = sum(L)
    if L:
        print(f"{path}: {len(paras)} đoạn, {len(L)} câu, trung bình {w/len(L):.1f} chữ, "
              f"câu ngắn (<=12) {100*sum(x<=12 for x in L)/len(L):.0f}%, từ nối {100*nn/w:.2f}/100 chữ")


for f in sys.argv[1:]:
    main(f)

"""Check a report or slide file against docs/CHUAN_BAO_CAO.md. Usage: python3 tools/check_report.py file.tex   (exit code 1 when a rule is broken)"""
import csv, os, re, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
QUESTION = re.compile(r"\?|\b(tại sao|vì sao|thế nào|như thế nào|là gì|hay không|có phải|bao nhiêu)\b", re.I)
BANNED = ("không nhân quả", "không có khả năng nhân quả", "đột phá", "vượt trội", "chứng minh được rằng mô hình"); SMALL = re.compile(r"(?<![\d.,])(0[.,]\d|1[.,]\d|[1-6])\s?B\b|SmolLM|Phi-3[.,]5-mini")
def outline(slide):
    t = open(f"{R}/docs/CHUAN_BAO_CAO.md").read().split("## 4.")[1].split("## 5.")[0]; r = [[c.strip() for c in l.strip("|").split("|")] for l in t.split("\n") if re.match(r"\| \d\.\d \|", l)]
    return [(c[0], c[1]) for c in r if not slide or c[-1] == "có"]
def arg(s, i):                                # the braced argument that starts at or after i
    i = s.index("{", i); d = 0
    for j in range(i, len(s)):
        d += (s[j] == "{" and s[j - 1] != "\\") - (s[j] == "}" and s[j - 1] != "\\")
        if d == 0: return s[i + 1:j]
    return s[i + 1:]
def check(src, name="", known=None):
    slide = "documentclass" in src and "{beamer}" in src; E = []; body = src.split(r"\begin{document}")[-1]; at = lambda k: src[:src.index(body)].count("\n") + body[:k].count("\n") + 1
    want = outline(slide); got = re.findall(r"^%% MUC (\d\.\d)(?! CHO)", body, re.M); miss = [f"{a} {b}" for a, b in want if a not in got]
    if miss: E.append(("1", "thiếu mục: " + "; ".join(miss)))
    if [g for g in got] != sorted(got): E.append(("1", "các mục sai thứ tự: " + " ".join(got)))
    text = re.sub(r"(?<!\\)%.*", "", body); at = lambda k: src[:src.index(body)].count("\n") + text[:k].count("\n") + 1
    for m in re.finditer(r"\\(?:sub)*section\*?|\\caption|\\begin\{frame\}(?:\[[^\]]*\])?(?=\{)|\\frametitle", text):
        try: t = arg(text, m.end())
        except ValueError: continue
        if QUESTION.search(t): E.append(("2", f"dòng {at(m.start())}: tiêu đề dạng câu hỏi: {t[:80]}"))
    main = re.split(r"\\section\*?\{Tài liệu tham khảo\}", text); ref_end = main[1].find(r"\appendix") if len(main) > 1 else -1; prose = main[0] + (main[1][ref_end:] if ref_end >= 0 else "")
    prose = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", prose, flags=re.S)
    n = len(re.findall(r"—|–|(?<!-)---?(?!-)", re.sub(r"\\(?:cmidrule|draw|node|url)[^\n]*", "", prose)))
    if n: E.append(("3", f"{n} chỗ có gạch ngang dài"))
    if not re.search(r"\\input\{[^}]*tab_master", text): E.append(("4", "chưa lấy bảng ma trận từ tab_master.tex"))
    known = numbers() if known is None else known; num = re.compile(r"(?<![\d.,])\d{1,3}\{?,\}?\d(?![\d,])|(?<![\d.,])\d{1,3}\.\d(?![\d.])"); parts = re.sub(r"\\(?:hspace|vspace|setlength|begin\{tabularx?\}|linespread|resizebox|includegraphics|addplot|Q|P)[^\n]*|\\dg\{[\d.]+\}|\\renewcommand\{\\arraystretch\}\{[\d.]+\}|Llama-3\.1", "", prose)
    bad = sorted({v for v in (re.sub(r"[{}]", "", x).replace(",", ".") for x in num.findall(parts)) if v not in known}, key=float)
    if bad: E.append(("5", f"{len(bad)} số chưa có nguồn: " + " ".join(bad[:40]) + (" ..." if len(bad) > 40 else "")))
    for m in re.finditer(r"\\begin\{tabular[x]?\}.*?\\end\{tabular[x]?\}", text, re.S):
        s = SMALL.search(m[0]);
        if s: E.append(("6", f"dòng {at(m.start())}: bảng có mô hình dưới 7B: {s[0]}"))
    for b in BANNED:
        for m in re.finditer(re.escape(b), prose, re.I): E.append(("7", f"cụm không được dùng: {b}")); break
    for m in re.finditer(r"\\begin\{(table|figure)\}.*?\\end\{\1\}", text, re.S):
        if r"\caption" not in m[0]: E.append(("8", f"dòng {at(m.start())}: {m[1]} không có chú thích"))
    old = sorted(set(re.findall(r"fig_(?!c_)\w+", re.sub(r"\\input\{[^}]*fig_td_macros\}", "", text)))) + ["hình vẽ ngay trong bài"] * bool(re.search(r"\\begin\{tikzpicture\}|\\includegraphics", text))
    if old: E.append(("16", "hình không theo kiểu chung: " + ", ".join(old)))
    b = re.search(r"\\input\{[^}]*tai_lieu\}", text); L = re.findall(r"^\\tl (.*)$", text, re.M) or (re.findall(r"^\\tl (.*)$", open(f"{R}/docs/bao_cao_huong/tai_lieu.tex").read(), re.M) if b else [])
    if L:
        ref = {(re.match(r"[^,]+", l)[0], re.search(r"\((\d{4})\)", l)[1]) for l in L}; plain = re.sub(r"\\&", "&", main[0] + (main[1][ref_end:] if ref_end >= 0 else ""))
        cite = {(m[1], m[2]) for m in re.finditer(r"([A-ZŠĐ][\w\-]+)(?: (?:và|&) [A-ZŠĐ][\w\-]+| et al\.| và cộng sự)?,? \(?((?:19|20)\d{2})\)?", plain)}
        for a, y in sorted(ref - cite): E.append(("9", f"có trong danh mục nhưng không được trích: {a} ({y})"))
        for a, y in sorted(c for c in cite if c not in ref and re.search(re.escape(c[0]) + r"(?: (?:và|&) [\w\-]+| et al\.| và cộng sự|,| \()", plain) and c[0] not in ("Tháng", "Ngày", "Năm", "Round")): E.append(("9", f"được trích nhưng không có trong danh mục: {a} ({y})"))
    return E
def numbers():
    K = set(); f = f"{R}/results/master.csv"
    if os.path.exists(f): K |= {f"{abs(float(r[c])):.1f}" for r in csv.DictReader(open(f)) for c in ("value", "low", "high", "answered") if r.get(c)}
    f = f"{R}/results/sealed_r126.csv"      # stage 3 on the new sealed pairs
    if os.path.exists(f): K |= {f"{abs(float(r[c])):.1f}" for r in csv.DictReader(open(f)) for c in ("value", "low", "high") if r.get(c)}
    f = f"{R}/docs/bang_tong_hop.md"
    if os.path.exists(f): K |= {x.replace(",", ".") for x in re.findall(r"\d+,\d", open(f).read())}
    f = f"{R}/docs/bao_cao_huong/so_lieu.csv"
    if os.path.exists(f): K |= {r["gia_tri"].replace(",", ".").lstrip("-") for r in csv.DictReader(open(f)) if r["nguon"].strip()}
    return K
if __name__ == "__main__":
    bad = 0
    for f in sys.argv[1:]:
        E = check(open(f).read(), f); bad |= bool(E); print(f"{f}: " + ("đạt" if not E else f"{len(E)} lỗi"))
        for r, t in E: print(f"  quy tắc {r}: {t}")
    sys.exit(bad)

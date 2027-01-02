"""Tính lại các phép tính tay trong giai_thich.tex và kiểm tra các đoạn trích có thật trong file kết quả.

Chạy: python3 docs/giai_thich/kiem_so.py
"""
import gzip, json, re, glob, sys, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
loi = 0


def so(ten, tinh, ghi, eps=5e-5):
    global loi
    ok = abs(tinh - ghi) <= eps
    loi += not ok
    print("%-4s %-52s %.4f  (ghi %.4f)" % ("OK" if ok else "SAI", ten, tinh, ghi))


def hc(p, a0, a1, b0, b1):
    """p = P(s=1); a = P(Y|X=1,s); b = P(Y|X=0,s)."""
    return (1 - p) * (a0 - b0) + p * (a1 - b1)


so("75 không hiệu chỉnh", .44 - .40, .04)
so("75 theo tavo", hc(.52, .53, .15, .29, .47), -.0512)
so("75 theo mika", hc(.93, .39, .45, .58, .39), .0425)
so("75 theo taqi", hc(.45, .52, .35, .14, .72), .0425)
so("75 P(W=1|X=1)", (.53 - .44) / (.53 - .15), .24, .005)
so("75 P(W=1|X=0)", (.40 - .29) / (.47 - .29), .61, .005)
so("2a ATT", hc(.59, .57, .50, .72, .21), .1096)
so("58a theo gizuqi", .61 * (.80 - .59) + .39 * (.12 - .18), .1047)
so("58a hiệu thô", .35 - .51, -.16)
so("16a theo V6", .49 * (.97 - .87) + .51 * (.21 - .23), .0388)
so("16a hiệu thô", .39 - .74, -.35)
so("hard 30b theo V1", hc(.31, .63, .65, .49, .41), .171)
so("hard 30b theo V3, đúng", hc(.38, .78, .27, .88, .27), -.062)
so("đồng thuận 96,0% của 75", 72 / 75 * 100, 96.0, .05)
so("mẫu huấn luyện", hc(.06, .35, .33, .40, .50), -.0572)
so("52 trung bình hai nhóm", 15.271 - 7.755, 7.516, .001)
so("52 lệch so với đáp án mẫu, %", (3.953 - 3.786) / 3.953 * 100, 4.2, .05)
so("124 difference-in-differences", (55.1758 - 49.2052) - (50.8928 - 50.2735), 5.351, .001)
so("124 lệch so với đáp án mẫu, %", (5.351 - 5.206) / 5.206 * 100, 2.8, .05)
so("CLADDER 88,6% của 660", 585 / 660 * 100, 88.6, .05)
so("CauSciBench 70,3% của 111", 78 / 111 * 100, 70.3, .05)
so("đồng thuận 97,3% của 75", 73 / 75 * 100, 97.3, .05)

# Từng dòng trong khung trích phải có nguyên văn trong dữ liệu đã lưu.
kho = []
for f in glob.glob(R + "/results/**/*.gz", recursive=True) + glob.glob(R + "/results/**/*.json*", recursive=True):
    if any(k in f for k in ("r118", "r120", "r117", "r119", "r123", "r126", "r128", "r116", "r115", "causci", "cladder", "synth", "r99", "R99")):
        try:
            t = (gzip.open(f, "rt") if f.endswith(".gz") else open(f)).read()
        except Exception:
            continue
        kho.append(t.replace("\\n", "\n").replace('\\"', '"').replace("\\u2014", "—"))
if len(sys.argv) > 1:
    kho += [open(p).read().replace("\\n", "\n") for p in sys.argv[1:]]
kho = "\n".join(kho)
tex = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("TEX", "giai_thich.tex"))).read()
n = thieu = 0
for m in re.finditer(r"\\begin\{(vao|ra|sai|ct|Verbatim)\}(?:\[.*\])?\n(.*?)\\end\{\1\}", tex, re.S):
    for d in m.group(2).split("\n"):
        for doan in d.split("[...]"):
            doan = doan.strip()
            if len(doan) < 6:
                continue
            n += 1
            if doan not in kho:
                thieu += 1
                print("KHÔNG THẤY:", doan[:150])
print("%d dòng trích, %d không thấy nguyên văn; %d phép tính sai" % (n, thieu, loi))

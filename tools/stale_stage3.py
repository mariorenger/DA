"""Values of stage 3 from the uncorrected runs that are still in the texts. The set was frozen on 02/01/2027, before any corrected run was scored, in results/stage3_old_values.json.
check_report.py only asks whether a number has a source, and an old value passes when a new table happens to hold the same value. This lists every line that holds an old value, also when it is a new value too (marked =), so that each one is ticked off against a log by hand.
usage: python3 tools/stale_stage3.py [files]   (--freeze, once, wrote the set)"""
import csv, json, os, re, sys; sys.path[:0] = ["tools", "."]
F = "results/stage3_old_values.json"; TEXTS = ["docs/bao_cao_huong/bao_cao.tex", "slides/slides_bao_cao.tex", "docs/giai_thich/giai_thich.tex", "docs/email_tien_do.md"]
NUM = re.compile(r"(?<![\d.,{\w])\d{1,3}(?:(?:\{,\}|,|\.)\d)?(?![\d\w])(?!(?:\{,\}|,|\.)\d)")
SKIP = {"10", "14", "16", "25", "32", "50", "95", "100"}      # sizes, levels and counts that stand on most lines
vals = lambda l: [re.sub(r"\{,\}|,", ".", x) for x in NUM.findall(re.sub(r"\\(?:draw|node|vspace|hspace|begin\{tabular|resizebox)[^&\n]*|\\(?:ref|label|cite)\{[^}]*\}", " ", l))]
if "--freeze" in sys.argv:
    assert not os.path.exists(F); V = {}; put = lambda v, why: V.setdefault(f"{abs(float(v)):.1f}", why)
    for r in csv.DictReader(open("results/master.csv")):
        if r["method"].split("_")[0] in ("local", "direct3"): [put(r[c], f"{r['model']} {r['method']} {r['dataset']} {c}") for c in ("value", "low", "high") if r[c]]
    T = open("docs/bang_tong_hop.md").read()
    for l in T.split("\n"):
        if l.startswith("|") and "Huấn luyện" in l and " trừ " in l: [put(x.replace(",", "."), l.split("|")[1].strip()) for x in re.findall(r"\d+,\d", l)]
    old = re.compile(r"r117(?!_cot)|r121|r123|alltrace_cl660|cl660_\w+_local|Round 117 post hoc|Round 123|Round 121")
    for r in csv.DictReader(open("docs/bao_cao_huong/so_lieu.csv")):
        if old.search(r["nguon"] + " " + r["y_nghia"]) and "_ans" not in r["nguon"] and re.fullmatch(r"-?\d+,\d", r["gia_tri"]): put(r["gia_tri"].replace(",", "."), r["y_nghia"])
    for v, w in {"75": "mean local main", "27": "smallest gain", "193": "continued outputs", "73": "no search section", "84": "local llama s1"}.items(): put(v, w)
    json.dump(V, open(F, "w"), ensure_ascii=False, indent=0, sort_keys=True); print(len(V), "values"); sys.exit()
if __name__ == "__main__":
    import check_report as C
    V, K = json.load(open(F)), C.numbers(); n = 0
    for f in [a for a in sys.argv[1:] if a[0] != "-"] or TEXTS:
        print("##", f)
        for i, l in enumerate(open(f), 1):
            if l.startswith("%"): continue
            b = [x + ("=" if f"{float(x):.1f}" in K else "") for x in dict.fromkeys(vals(l)) if f"{float(x):.1f}" in V and ("." in x or float(x) >= 10) and x not in SKIP]
            if b: n += 1; print(f"{i}: {' '.join(b)} | {re.sub(chr(92) + 's+', ' ', l)[:80].strip()}")
    print(n, "lines to check")

"""Where the saved outputs of the trained models of stage 3 are, before and after the correction of the lost newline (Round 126).
STAGE3=old  the uncorrected runs of Rounds 116, 117, 119, 121 and 123; STAGE3=new  the corrected runs of Rounds 126 and 128. Every table, figure and sentence of stage 3 takes its file from here, so that the two are never mixed.
Without the variable: results/STAGE3 if the file exists, else old."""
import glob, os
def which():
    w = os.environ.get("STAGE3") or (open("results/STAGE3").read().strip() if os.path.exists("results/STAGE3") else "old"); assert w in ("old", "new"), w; return w
RUNS = dict(local=(0, 1, 2), direct3=(0, 1))
def path(m, a, s, name, which_=None):
    """m q3|llama, a local|direct3, s training seed, name main|hard|agree|cl660|own_main|swap_main|own_hard|swap_hard (questions of Round 117 and CLADDER) or sealed_main|sealed_hard|sealed_agree (pairs of Round 126). None if never run."""
    w = which_ or which(); one = lambda g: next(iter(sorted(glob.glob(g))), g)
    if w == "new":
        n = f"{m}_{a}_s{s}"
        if name.startswith("sealed_"): return one(f"results/r126/alltrace_s126_{n}*/items_{name[7:]}.csv.gz")
        if name == "main": return one(f"results/r126/alltrace_o126_{n}*/items_main.csv.gz")
        if name == "cl660": return one(f"results/r128/alltrace_c128_{n}/items_cladder.csv.gz")
        return one(f"results/r128/alltrace_{'s' if name in ('hard', 'agree') else 'f'}128_{n}/items_{name}.csv.gz")
    if name.startswith("sealed_"): return None
    if name == "cl660": return None if s else (f"results/sealed_r116/cl660_{m}_local/items_cladder.csv.gz" if a == "local" else f"results/r119/alltrace_cl660_{m}_direct3/items_cladder.csv.gz")
    if name[:4] in ("own_", "swap"): return None if s else f"results/r121/alltrace_s121_{m}_{a}/items_{name}.csv.gz"
    if not s: return f"results/r117/alltrace_s117_{m}_{a}/items_{name}.csv.gz"
    return f"results/r123/alltrace_s123_{m}_{a}_s{s}{'' if a == 'direct3' else 'b' if name == 'agree' else 'a'}/items_{name}.csv.gz"
def ans(m): return f"results/r128/alltrace_n128_{m}_ans/items_{{}}.csv.gz"      # the answer-only control on the sealed pairs of Round 126
if __name__ == "__main__":
    import sys
    PAIRS = ("main", "hard", "agree"); T2 = ("own_main", "swap_main", "own_hard", "swap_hard")
    for w in sys.argv[1:] or ("old", "new"):
        L = [(f"{m} {a} s{s} {n}", path(m, a, s, n, w)) for m in ("q3", "llama") for a, S in RUNS.items() for s in S for n in (*["sealed_" + p for p in PAIRS], *PAIRS, "cl660", *(T2 if s == 0 else ()))]
        if w == "new": L += [(f"{m} ans sealed_{n}", ans(m).format(n)) for m in ("q3", "llama") for n in PAIRS]
        L = [x for x in L if x[1]]; miss = [n for n, f in L if not os.path.exists(f)]; print("incomplete" if miss else "complete", w, f"{len(L) - len(miss)} of {len(L)} files", *(["missing:", "; ".join(miss)] if miss else []))

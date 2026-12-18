"""Tong hop C2. python -I agg_c2.py results/c2_rows.json.gz"""
import sys, json, gzip, numpy as np, collections
rec = json.load(gzip.open(sys.argv[1], 'rt'))
fams = sorted({r['family'] for r in rec})
EPS = sorted({r['eps'] for r in rec})
POLS = ['engine', 'random', 'askall', 'greedy', 'posterior']
# cum[(alg,n,eps,pol,fam)] = [sum, cnt]
cum = collections.defaultdict(lambda: [0, 0])
for r in rec:
    k = (r['alg'], r['n'], r['eps'], r['pol'], r['family'])
    cum[k][0] += r['valid']; cum[k][1] += 1
def fm(alg, n, eps, pol):
    out = {}
    for f in fams:
        c = cum.get((alg, n, 0.0 if pol in ('do_ida', 'do_nd') else eps, pol, f))
        if c and c[1]: out[f] = c[0] / c[1]
    return out
settings = [(a, n) for a in ('pc', 'hc') for n in (1000, 5000)]
rng = np.random.default_rng(0); B = 1000
def val_at(alg, n, eps, ch):
    m = {p: fm(alg, n, eps, p) for p in ['do_ida', 'do_nd'] + POLS}
    ks = [f for f in fams if all(f in m[p] for p in m)]
    ks = [ks[i] for i in ch[:len(ks)]] if ch is not None else ks
    mm = {p: np.mean([m[p][f] for f in ks]) for p in m}
    return mm
def stats(ch_all, alg_n):
    res = {}
    for eps in EPS:
        gs = []
        for (alg, n) in alg_n:
            mm = val_at(alg, n, eps, ch_all)
            fl = max(mm['do_ida'], mm['do_nd'])
            comp = max(mm['random'], mm['askall'], mm['greedy'])
            gs.append([mm['engine'] - fl, mm['engine'] - comp, mm['posterior'] - mm['engine'], mm['engine'], fl, mm['random'], mm['askall'], mm['greedy'], mm['posterior']])
        res[eps] = np.mean(gs, axis=0)
    return res
def run(alg_n, label):
    base = stats(None, alg_n)
    nf = len(fams)
    bs = {e: [] for e in EPS}
    for _ in range(B):
        ch = rng.integers(0, nf, nf)
        s = stats(ch, alg_n)
        for e in EPS: bs[e].append(s[e])
    print(f'\n## {label}: nhom ho = {len(fams)}, gain tinh bang diem %, trung binh theo ho, [CI95 bootstrap theo ho]')
    print('| eps | rho | engine | san data-only | random-B | ask-all | greedy | posterior | engine - san (H1: >=+10) | engine - max(random,askall,greedy) (H1: >=+5) | posterior - engine |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for e in EPS:
        b = base[e]; arr = np.array(bs[e])
        c = lambda i: np.percentile(arr[:, i], [2.5, 97.5])
        print(f'| {e:.2f} | {1-e:.2f} | {100*b[3]:.1f} | {100*b[4]:.1f} | {100*b[5]:.1f} | {100*b[6]:.1f} | {100*b[7]:.1f} | {100*b[8]:.1f} | {100*b[0]:+.1f} [{100*c(0)[0]:+.0f};{100*c(0)[1]:+.0f}] | {100*b[1]:+.1f} [{100*c(1)[0]:+.0f};{100*c(1)[1]:+.0f}] | {100*b[2]:+.1f} [{100*c(2)[0]:+.0f};{100*c(2)[1]:+.0f}] |')
    # rho*: noi suy tuyen tinh eps* de gain = nguong
    def star(i, thr):
        g = [base[e][i] for e in EPS]
        if g[0] < thr: return None
        for k in range(1, len(EPS)):
            if g[k] < thr:
                e0, e1 = EPS[k-1], EPS[k]
                return 1 - (e0 + (g[k-1]-thr)/(g[k-1]-g[k])*(e1-e0))
        return 0.0
    s1, s2 = star(0, .10), star(1, .05)
    print(f'rho* (H1a: engine - san >= +10): {s1 if s1 is None else round(s1,3)}; rho* (H1b: engine - max(doi chung) >= +5): {s2 if s2 is None else round(s2,3)}  (None = khong dat ke ca o eps=0)')
run(settings, 'TRUNG BINH 4 cau hinh (pc/hc x n=1000/5000)')
for s in settings: run([s], f'cau hinh {s[0]} n={s[1]}')

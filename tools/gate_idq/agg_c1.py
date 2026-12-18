"""Tong hop C1 (bootstrap theo ho, moi ho 1 phieu). python -I agg_c1.py results/c1_rows.json.gz"""
import sys, json, gzip, numpy as np
rec = json.load(gzip.open(sys.argv[1], 'rt'))
POL = ['do_ida', 'do_nd', 'o3', 'od', 'ov']
fams = sorted({r['family'] for r in rec})
rng = np.random.default_rng(0)

def fam_means(sel, key, fn=np.mean):
    out = {}
    for f in fams:
        v = [r[key] for r in sel if r['family'] == f]
        if v: out[f] = fn(v)
    return out

def macro(fm, ch=None):
    ks = list(fm) if ch is None else [list(fm)[i] for i in ch]
    return np.mean([fm[k] for k in ks])

def ci(vals): return np.percentile(vals, [2.5, 97.5])

print('mang', len({r['net'] for r in rec}), 'ho', len(fams), 'truy van', len({(r['net'], r['x'], r['y']) for r in rec}), 'ban ghi', len(rec))
print('\n## Ti le tap dieu chinh hop le (%), trung binh theo ho, [CI95 bootstrap theo ho]')
print('| alg | n | DO_ida | DO_nd | san data-only (max) | O3 | Od | Ov | O3 - san | Od - san | Ov - san |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
gate = []
B = 2000
for alg in ('pc', 'hc'):
    for n in (1000, 5000):
        sel = [r for r in rec if r['alg'] == alg and r['n'] == n]
        fm = {p: fam_means(sel, p + '_valid') for p in POL}
        fl = list(fm['do_ida'])
        def stat(ch):
            m = {p: macro(fm[p], ch) for p in POL}
            fl_ = max(m['do_ida'], m['do_nd'])
            return m, fl_
        m0, fl0 = stat(None)
        bs = []
        for _ in range(B):
            ch = rng.integers(0, len(fl), len(fl))
            m, f_ = stat(ch)
            bs.append([m[p] for p in POL] + [f_, m['o3'] - f_, m['od'] - f_, m['ov'] - f_])
        bs = np.array(bs)
        c = lambda i: ci(bs[:, i])
        d3 = m0['o3'] - fl0; dd = m0['od'] - fl0; dv = m0['ov'] - fl0
        gate.append((alg, n, 100 * d3, 100 * dd, 100 * dv, c(6)))
        print(f"| {alg} | {n} | " + ' | '.join(f"{100*m0[p]:.1f} [{100*c(i)[0]:.0f};{100*c(i)[1]:.0f}]" for i, p in enumerate(POL[:2])) +
              f" | {100*fl0:.1f} | " + ' | '.join(f"{100*m0[p]:.1f} [{100*c(i+2)[0]:.0f};{100*c(i+2)[1]:.0f}]" for i, p in enumerate(POL[2:])) +
              f" | {100*d3:+.1f} [{100*c(6)[0]:+.0f};{100*c(6)[1]:+.0f}] | {100*dd:+.1f} [{100*c(7)[0]:+.0f};{100*c(7)[1]:+.0f}] | {100*dv:+.1f} [{100*c(8)[0]:+.0f};{100*c(8)[1]:+.0f}] |")
print('\nTrung binh 4 cau hinh (alg x n): O3-san %+.1f, Od-san %+.1f, Ov-san %+.1f' % tuple(np.mean([g[i] for g in gate]) for i in (2, 3, 4)))
# so voi tung baseline rieng
print('\n## O3 - DO_ida va O3 - DO_nd (diem %)')
for alg in ('pc', 'hc'):
    for n in (1000, 5000):
        sel = [r for r in rec if r['alg'] == alg and r['n'] == n]
        fm = {p: fam_means(sel, p + '_valid') for p in POL}
        print(alg, n, 'O3-DO_ida %+.1f' % (100 * (macro(fm['o3']) - macro(fm['do_ida']))), 'O3-DO_nd %+.1f' % (100 * (macro(fm['o3']) - macro(fm['do_nd']))))
print('\n## Sai so tuyet doi ATE: trung vi (pooled) va ti le truy van co sai so < 0.05')
print('| alg | n | ' + ' | '.join(POL) + ' |')
print('|---|---|' + '---|' * len(POL))
for alg in ('pc', 'hc'):
    for n in (1000, 5000):
        sel = [r for r in rec if r['alg'] == alg and r['n'] == n]
        print(f'| {alg} | {n} | ' + ' | '.join(f"{np.median([r[p+'_err'] for r in sel]):.3f} / {100*np.mean([r[p+'_err']<0.05 for r in sel]):.0f}%" for p in POL) + ' |')
# loi do dau vao: ty le canh sai
print('\nLoi cau truc (trung binh moi ban ghi): ')
for alg in ('pc', 'hc'):
    for n in (1000, 5000):
        sel = [r for r in rec if r['alg'] == alg and r['n'] == n]
        print(alg, n, 'skel FP %.1f FN %.1f' % (np.mean([r['skel_fp'] for r in sel]), np.mean([r['skel_fn'] for r in sel])))
print('\nSo tap ung vien trung binh (do_ida):', np.mean([r['do_ida_ncand'] for r in rec]), '; kich thuoc tap do_nd:', np.mean([r['do_nd_nz'] for r in rec]), 'vs do_ida', np.mean([r['do_ida_nz'] for r in rec]), 'o3', np.mean([r['o3_nz'] for r in rec]))

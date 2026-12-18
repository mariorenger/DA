"""Tong hop C0 (bootstrap theo ho). python -I agg_c0.py results/c0_rows.json"""
import sys, json, numpy as np
rows = json.load(open(sys.argv[1]))
sp = json.load(open('/home/user/DA/tools/gate_idq/split.json'))
grp = {}
for f in sp['sealed_families']: grp[f] = 'sealed'
for f in sp['dev_families']: grp[f] = 'dev'
for f in sp['bnlearn_families']: grp[f] = 'bnlearn'
TOLS = (0.01, 0.02, 0.05)

def net_stats(r):
    recs = r.get('recs', []); w = r.get('w', 0.0)
    nq = r['nq']
    s = dict(net=r['net'], family=r['family'], nq=nq, cons=r['nq_cons'])
    gd = r.get('gac_done', False)
    s['gac_ok_net'] = gd
    s['gac'] = w * sum(x.get('gac_amb', 0) for x in recs) if gd else 0.0
    ida = [x for x in recs if 'ida_spread' in x]
    nnt = r['nq_cons']
    if nnt == 0:
        s['ida_net'] = bool(r.get('ida_possible'))
        for t in TOLS: s[f'ida{t}'] = 0.0
    else:
        s['ida_net'] = bool(r.get('ida_possible')) and len(ida) >= 0.5 * len(recs)
        w2 = nnt / len(ida) if ida else 0.0   # tong trong so lai theo cac truy van co IDA
        for t in TOLS:
            s[f'ida{t}'] = w2 * sum(x['ida_spread'] >= t for x in ida) if s['ida_net'] else 0.0
    return s

S = [net_stats(r) for r in rows]
for s_, r_ in zip(S, rows): s_['n_nodes'] = r_['n_nodes']
S_big = [s_ for s_ in S if s_['n_nodes'] > 150]
S = [s_ for s_ in S if s_['n_nodes'] <= 150]
print('Loai', len(S_big), 'mang >150 nut (munin, andes; chiem', sum(s_['nq'] for s_ in S_big), 'truy van) khoi mau so; con', len(S), 'mang,', sum(s_['nq'] for s_ in S), 'truy van')

def pooled(S, key, need=None):
    sel = [s for s in S if (need is None or s[need])]
    d = sum(s['nq'] for s in sel)
    return (sum(s[key] for s in sel) / d if d else float('nan')), d, len(sel), len({s['family'] for s in sel})

def boot(S, key, need=None, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    sel = [s for s in S if (need is None or s[need])]
    fams = sorted({s['family'] for s in sel})
    by = {f: [s for s in sel if s['family'] == f] for f in fams}
    vals = []
    for _ in range(B):
        ch = rng.choice(len(fams), len(fams))
        n = sum(by[fams[i]][j]['nq'] for i in ch for j in range(len(by[fams[i]])))
        k = sum(by[fams[i]][j][key] for i in ch for j in range(len(by[fams[i]])))
        vals.append(k / n if n else np.nan)
    return np.nanpercentile(vals, [2.5, 97.5])

groups = {'ALL<=150': lambda s: True, 'dev': lambda s: grp[s['family']] == 'dev',
          'sealed': lambda s: grp[s['family']] == 'sealed', 'bnlearn': lambda s: grp[s['family']] == 'bnlearn'}
print('| nhom | tieu chi | ti le khong dinh danh [CI95 theo ho] | #truy van (mau so) | #mang | #ho |')
print('|---|---|---|---|---|---|')
for g, f in groups.items():
    Sg = [s for s in S if f(s)]
    for key, need, lab in [('cons', None, 'bao thu (X co canh vo huong)'), ('gac', 'gac_ok_net', 'tong quat (Perkovic), mang <=150 nut'),
                           ('ida0.01', 'ida_net', 'IDA ATE spread>=0.01 (CPD, <=60 nut)'), ('ida0.02', 'ida_net', 'IDA spread>=0.02'), ('ida0.05', 'ida_net', 'IDA spread>=0.05')]:
        p, d, nn, nf = pooled(Sg, key, need); lo, hi = boot(Sg, key, need)
        print(f'| {g} | {lab} | {100*p:.1f}% [{100*lo:.1f}; {100*hi:.1f}] | {d} | {nn} | {nf} |')
# ho con nhap nhang
print()
print('So ho con nhap nhang (>=1 / >=5 truy van moi ho, theo tieu chi tong quat va IDA 0.02), tren ALL:')
for key, need in [('cons', None), ('gac', 'gac_ok_net'), ('ida0.02', 'ida_net')]:
    sel = [s for s in S if (need is None or s[need])]
    fams = sorted({s['family'] for s in sel})
    tot = {f: sum(s[key] for s in sel if s['family'] == f) for f in fams}
    frac = {f: tot[f] / sum(s['nq'] for s in sel if s['family'] == f) for f in fams}
    print(f' {key}: ho xet {len(fams)}; >=1 truy van: {sum(v>=1 for v in tot.values())}; >=5: {sum(v>=5 for v in tot.values())}; >=10% truy van: {sum(v>=.1 for v in frac.values())}')
    for g in ('dev', 'sealed'):
        ff = [f for f in fams if grp[f] == g]
        print(f'     {g}: ho {len(ff)}; >=1: {sum(tot[f]>=1 for f in ff)}; >=5: {sum(tot[f]>=5 for f in ff)}; >=10%: {sum(frac[f]>=.1 for f in ff)}')
# dong thuan gac vs ida tren mang co ca hai
agree = dict(both_amb=0, gac_ok_ida_spread=0, gac_amb_ida_small=0, both_small=0)
for r in rows:
    for x in r.get('recs', []):
        if 'ida_spread' in x and 'gac_amb' in x:
            big = x['ida_spread'] >= .02
            if x['gac_amb'] and big: agree['both_amb'] += 1
            elif (not x['gac_amb']) and big: agree['gac_ok_ida_spread'] += 1
            elif x['gac_amb'] and not big: agree['gac_amb_ida_small'] += 1
            else: agree['both_small'] += 1
print()
print('Trung binh vi mo theo ho (moi ho 1 phieu; ti le cua ho = tong gop cac mang cua ho):')
for key, need in [('cons', None), ('gac', 'gac_ok_net'), ('ida0.02', 'ida_net')]:
    sel = [s_ for s_ in S if (need is None or s_[need])]
    fams = sorted({s_['family'] for s_ in sel})
    fr = [sum(s_[key] for s_ in sel if s_['family']==f)/sum(s_['nq'] for s_ in sel if s_['family']==f) for f in fams]
    print(f' {key}: macro-ho trung binh {100*np.mean(fr):.1f}%, trung vi {100*np.median(fr):.1f}%, tu phan vi [{100*np.percentile(fr,25):.0f}; {100*np.percentile(fr,75):.0f}], so ho {len(fams)}')
print('\nDong thuan (mau khong trong so, spread tol 0.02):', agree)
import collections
why = collections.Counter(x.get('why') for r in rows for x in r.get('recs', []))
print('ly do gac:', dict(why))
print('mang khong du gac (nut>150):', [r['net'] for r in rows if not r.get('gac_done') and r['nq_cons']>0])
print('mang co IDA:', sum(s['ida_net'] for s in S), 'cua', len(S), '; cap nut CPD <=60')

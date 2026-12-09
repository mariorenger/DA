"""Kiem tra CPU cho khao sat E (09/12/2026): san (floor) cua chi so dinh danh CRB va tran cua cong cu du lieu.

Dung: python3 -I floor_crb.py WORKDIR
WORKDIR chua: q.json (causal_queries.json), ev.py + output_schema.py (evaluation_scripts cua CRB),
id_<index>.json (identification.json vang), csv/<index>.csv (du lieu cac muc RDD, DiD).
Ba phep do: (1) san 'dung moi truong, controls = []' qua bo cham goc; (2) RDD: ty le cutoff = 0 va
heuristic cot bien chay; (3) DiD: quet cap (don vi, thoi gian) chi bang cau truc bang.
"""
import collections
import copy
import importlib.util
import json
import os
import re
import sys

import pandas as pd

D = sys.argv[1]
sys.path.insert(0, D)
sp = importlib.util.spec_from_file_location('ev', f'{D}/ev.py')
ev = importlib.util.module_from_spec(sp)
sp.loader.exec_module(ev)
q = json.load(open(f'{D}/q.json'))
gold = {x['index']: json.load(open(f"{D}/id_{x['index']}.json")) for x in q.values()}

# (1) san cua chi so dinh danh
c, t = collections.Counter(), collections.Counter()
for g in gold.values():
    p = copy.deepcopy(g)
    p['controls'] = []
    m = ev.evaluate_identification(g, p)
    t[g['strategy']] += 1
    c[g['strategy']] += m['identification_spec_correct']
print('controls=[] voi moi truong khac dung vang:', dict(c), 'tong', sum(c.values()), '/', sum(t.values()))
g_ok = sum(ev.evaluate_identification(g, copy.deepcopy(g))['identification_spec_correct'] for g in gold.values())
print('vang tu cham:', g_ok, '/', len(gold))
print('so muc co bad_controls:', sum(bool(g.get('bad_controls')) for g in gold.values()),
      'tong bien xau:', sum(len(g.get('bad_controls') or []) for g in gold.values()),
      'so muc co minimal_controlling_set:', sum(bool(g.get('minimal_controlling_set')) for g in gold.values()))
sig = [x for x in q.values() if abs(x['effect']) > 1.96 * x['standard_error']]
print('hieu ung co y nghia:', len(sig), 'trong do duong:', sum(x['effect'] > 0 for x in sig))

# (2) RDD
cnt = collections.Counter()
for x in q.values():
    g = gold[x['index']]
    if g['strategy'] != 'Regression Discontinuity':
        continue
    cnt['rdd'] += 1
    cnt['cutoff0'] += (g.get('cutoff') in (0, 0.0))
    f = f"{D}/csv/{x['index']}.csv"
    if not os.path.exists(f):
        continue
    df = pd.read_csv(f, low_memory=False)
    rvs = [v.strip() for v in str(g.get('running_variable', '')).split('/')]
    cand = []
    for col in df.columns:
        s = pd.to_numeric(df[col], errors='coerce')
        if s.notna().mean() >= 0.5 and s.min() < 0 < s.max() and s.nunique() > 20:
            cand.append(col)
    rx = [k for k in cand if re.search(r'margin|run|forc|score|mv|diff|rv|days|dist|age|vote', k, re.I)]
    pick = (rx or cand or [None])[0]
    cnt['rv_pick_ok'] += pick in rvs
print('RDD:', dict(cnt))

# (3) DiD: quet cap (don vi, thoi gian)
cnt = collections.Counter()
for x in q.values():
    g = gold[x['index']]
    if g['strategy'] != 'Difference-in-Differences':
        continue
    f = f"{D}/csv/{x['index']}.csv"
    if not os.path.exists(f) or os.path.getsize(f) < 50:
        continue
    df = pd.read_csv(f, low_memory=False)
    tv, gv = g.get('time_variable'), g.get('group_variable')
    tv = str((tv[0] if isinstance(tv, list) else tv)).split('/')[0]
    gv = str((gv[0] if isinstance(gv, list) else gv)).split('/')[0]
    if tv not in df.columns or gv not in df.columns:
        continue
    cnt['n'] += 1
    N = len(df)
    units = [k for k in df.columns if 2 <= df[k].nunique() <= N / 2][:40]
    times = [k for k in df.columns if 2 <= df[k].nunique() <= 80 and pd.api.types.is_numeric_dtype(df[k])][:25]
    sc = sorted((1 - df[[a, b]].drop_duplicates().shape[0] / N, a, b) for a in units for b in times if a != b)
    top = [(a, b) for _, a, b in sc[:5]]
    cnt['top1'] += bool(top) and top[0] == (gv, tv)
    cnt['top5'] += (gv, tv) in top
print('DiD quet cau truc:', dict(cnt))

"""V1: dong bang tach theo ho (seed 20261218). Ghi split.json (nho)."""
import sys, json, random
sys.path.insert(0, '/home/user/DA/tools/gate_idq')
from nets import *
nets, dup = load_all()
keep = [n for n, d in nets.items() if name_frac(d['nodes']) >= 0.8 and len(d['edges']) >= 5]
fam = {}
for n in keep:
    fam.setdefault(family(n), []).append(n)
bl = sorted(f for f, ns in fam.items() if all(n.startswith('bnlearn/') for n in ns))
rep = sorted(f for f in fam if f not in bl)
rng = random.Random(20261218)
sealed = sorted(rng.sample(rep, 40))
dev = sorted(f for f in rep if f not in sealed)
out = dict(rule='ho = ten mang bo chu so cuoi; loc: >=80% ten nut co nghia (nets.meaningful), >=5 canh; bo bnrep trung do thi bnlearn',
           seed=20261218, sealed_families=sealed, dev_families=dev, bnlearn_families=bl,
           n_nets_kept=len(keep), n_families_kept=len(fam), removed_dup=dup,
           members={f: sorted(fam[f]) for f in fam})
json.dump(out, open('split.json', 'w'), indent=0)
print(len(keep), len(fam), 'sealed', len(sealed), 'dev', len(dev), 'bnlearn', len(bl))
print('sealed nets', sum(len(fam[f]) for f in sealed), 'dev nets', sum(len(fam[f]) for f in dev), 'bnlearn nets', sum(len(fam[f]) for f in bl))

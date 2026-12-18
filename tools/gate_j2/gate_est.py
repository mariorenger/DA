exec(open('gate_sim.py').read().split("def run(")[0])
from scipy.special import logsumexp
def mll(comps_x,d,s):
    tot=0
    for (cans,T,tg),x in comps_x:
        m=len(cans)
        # log N(x|t d, s^2) summed, uniform over AMOs
        ll=(d*(T@x))/s**2 - m*d*d/(2*s**2)
        tot+=logsumexp(ll)-math.log(T.shape[0])
    return tot
for d in [0.25,0.52,0.84,1.28]:
    ests=[];ests_corr=[];base=[]
    for rep in range(20):
        cx=[]
        for comps in nets.values():
            for cans,T,tg in comps:
                cx.append(((cans,T,tg),tg*d+rngn.standard_normal(len(cans))))
        grid=np.linspace(0.02,2.0,50)
        best=max(grid,key=lambda dd:mll(cx,dd,1.0)); ests.append(best)
        # sigma unknown: estimate d/sigma ratio via 2D grid on (d,s)
        best2=max(((dd,ss) for dd in grid for ss in [0.6,0.8,1.0,1.25,1.6]),key=lambda p:mll(cx,*p)); ests_corr.append(best2[0]/best2[1])
        # posterior with estimated d (known sigma)
        c=0;N=0;ci=0
        for (cans,T,tg),x in cx:
            ll=best*(T@x); ll-=ll.max(); p=np.exp(ll); p/=p.sum()
            c+=(np.sign(p@T)==tg).sum(); N+=len(cans)
        base.append(c/N)
    print(f'true d={d:.2f}  d_hat(sigma=1 known) mean={np.mean(ests):.2f} sd={np.std(ests):.2f} | snr d/sigma est (sigma unknown) mean={np.mean(ests_corr):.2f} sd={np.std(ests_corr):.2f} | acc with d_hat={np.mean(base):.3f}')

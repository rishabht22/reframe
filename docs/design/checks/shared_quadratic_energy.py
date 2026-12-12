"""Can the planted structure of scripts/probe_gonogo_power.py be detected at D-023 size without training a map?
Second-order Hermite coefficients per state, c_s = E[h2(x) b]; energy shared across states = mean over s != t of c_s . c_t."""
import sys; from pathlib import Path
import numpy as np
R_=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(R_),str(R_/'scripts')]
from probe_gonogo_power import gen_split
iu=np.triu_indices(28)
def coef(x,b):
    out=[]
    for i in range(len(x)):
        X=x[i]; H=X[:,iu[0]]*X[:,iu[1]]; d=iu[0]==iu[1]; H[:,d]=(H[:,d]-1)/2**.5; c=b[i,:,0]-b[i,:,0].mean(); n=len(c)
        m=H.T@c/n; out.append((m,(n*n*(m@m)-((H*c[:,None])**2).sum())/(n*(n-1))))
    return np.array([o[0] for o in out]),np.array([o[1] for o in out])
for gain in (0.,.15,.30):
    R=[]
    for r in range(12):
        d=gen_split(128,256,32,.04,gain,np.random.default_rng(900+r)); C,e=coef(d['x'],d['b']); S=len(C); s=C.sum(0)
        sh=(s@s-(C**2).sum())/(S*(S-1)); m=C.mean(0)/(C.std(0,ddof=1)/S**.5); top=int(np.argmax(abs(m))); R.append((sh,e.mean(),abs(m).max(),(iu[0][top],iu[1][top])==(1,20)))
    qn=(gain*.98+.02)*.04/(2/np.pi); a=np.array([x[:3] for x in R])
    print("gain %.2f true quadratic energy %.4f | shared est %.4f sd %.4f | per-state est %.4f sd %.4f | max z %.1f, right pair found %d/12"%(gain,qn,a[:,0].mean(),a[:,0].std(),a[:,1].mean(),a[:,1].std(),a[:,2].mean(),sum(x[3] for x in R)),flush=True)

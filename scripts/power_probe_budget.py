# Optimistic power check: the TRUE map is known (no fitting), noise paired between maps.
# b = sqrt(r)*(T^-1 x)_1 + sqrt(1-r)*e ; energy(T)=r, energy(I)=r/(1+k^2)^2  (proposal sec.5 twist)
import numpy as np
rng=np.random.default_rng(0); K=8; gain=0.15; kap=np.sqrt(np.sqrt(1+gain)-1)
def inv(x):
    a=-kap*(x[...,0]**2+x[...,1]**2)/2; y=x.copy()
    y[...,0]=np.cos(a)*x[...,0]-np.sin(a)*x[...,1]; y[...,1]=np.sin(a)*x[...,0]+np.cos(a)*x[...,1]; return y
def one(S,N,r):
    x=rng.standard_normal((S,N,K)); y=inv(x)
    b=np.sqrt(r)*y[...,0]+np.sqrt(1-r)*rng.standard_normal((S,N)); h=N//2
    e=lambda z:((z[:,:h]*b[:,:h,None]).mean(1)*(z[:,h:]*b[:,h:,None]).mean(1)).sum(-1)
    return e(y),e(x)
print("kappa",round(kap,3)); print("   r    S    N  true_d  mean_d  se_d  power(1-sided 5%)  se_energy")
for r in (0.05,0.1,0.3):
    for S,N in ((64,16),(128,32),(256,64),(512,64)):
        R=400; d=[];t=[];se=[]
        for _ in range(R):
            a,c=one(S,N,r); q=a-c; d.append(q.mean()); t.append(q.mean()/(q.std(ddof=1)/S**.5)); se.append(a.mean())
        print(f"{r:5.2f} {S:4d} {N:4d} {r-r/(1+gain):7.4f} {np.mean(d):7.4f} {np.std(d):6.4f} {np.mean(np.array(t)>1.645):8.2f} {np.std(se):14.4f}")

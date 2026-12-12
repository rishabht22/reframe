import json,numpy as np
from pathlib import Path
from reframe.envs.rewards import Registry
r=Registry.load(); P=Path('/ICONAS/users/rishabh/reframe/data/probes/pilot_can_e5000_v1/states')
specs={i:r.get(i,'validation') for i in ('can_train_a','can_val_a','can_val_deadline')}
from reframe.probes.advantage import trace_from_flat
from reframe.envs.rewards import first_success_index
def load(split):
    out=[]
    for f in sorted(P.glob(split+'_*.npz')):
        with np.load(f) as z:
            z={k:z[k] for k in z.files}
        m=json.loads(str(z['meta_json'])); n=len(z['x']); C=int(z['n_cont']); t0=m['chunk']*4
        tab={}
        for j in range(len(z['T'])):
            s=z['success'][z['offs'][j]:z['offs'][j+1]]; pr=z['prog'][z['offs'][j]:z['offs'][j+1]]; ef=z['effort'][z['offs'][j]:z['offs'][j+1]]
            i=first_success_index(s); T=len(s); dp=np.diff(np.r_[z['prog0'][j],pr]); sc=np.zeros(T)
            if i>=0: sc[i]=1
            for g in (.99,.999,1.):
                d=g**np.arange(T); key=(z['br_draw'][j],z['br_cont'][j])
                tab.setdefault(('success',g),{})[key]=d@sc
                tab.setdefault(('prog+succ',g),{})[key]=d@(sc+dp)
                tab.setdefault(('val_a',g),{})[key]=d@(sc+dp-.05*ef-.005)
        G={k:np.array([[v.get((i,c),np.nan) for c in range(C)] for i in range(n)]) for k,v in tab.items()}
        out.append((z['x'].reshape(n,-1).astype(float),G,m['ep'],m['stage'],m.get('bin')))
    return out
S=load('fit')+load('validation'); print('states',len(S),'draws',S[0][0].shape)
rng=np.random.default_rng(0)
def en(x,g):
    c=g-g.mean(); n=len(c); K=x@x.T; np.fill_diagonal(K,0); return c@K@c/(n*(n-1))
def run(k,S=S,perm=0):
    e=[];v=[];cx=[];vv=[]
    for x,G,*_ in S:
        g=G[k]; g0=g[:,0]
        if perm: g0=g0[rng.permutation(len(g0))]
        e.append(en(x,g0)); v.append(g0.var(ddof=1))
        if g.shape[1]>1:
            q=g[np.isfinite(g).all(1)]; a=q-q.mean(0); cx.append((a[:,0]*a[:,1]).sum()/(len(q)-1)); vv.append(.5*(a**2).sum()/(len(q)-1))
    e,v,cx,vv=map(np.array,(e,v,cx,vv))
    b=[]; B=[]
    for _ in range(2000):
        i=rng.integers(0,len(e),len(e)); b.append(e[i].mean()/v[i].mean())
        if len(cx): i=rng.integers(0,len(cx),len(cx)); B.append(cx[i].mean()/vv[i].mean())
    f=lambda a:np.round(np.quantile(a,[.025,.975]),3)
    return e.mean()/v.mean(),f(b),(cx.mean()/vv.mean(),f(B),len(cx)) if len(cx) else None
for k in S[0][1]:
    a,ci,fc=run(k); print(k,"linear energy/Var(G), all 28 dirs: %.3f"%a,ci,"| first-chunk fraction %.3f"%fc[0],fc[1],fc[2])
nul=[run(('prog+succ',.999),perm=1)[0] for _ in range(40)]; print('permutation null sd %.3f'%np.std(nul))
q=np.quantile([s[3] for s in S],[0,.25,.5,.75,1])
for lo,hi in zip(q[:-1],q[1:]):
    T=[s for s in S if lo<=s[3]<=hi]; a,ci,fc=run(('prog+succ',.999),T); print('stage %.2f-%.2f n=%d'%(lo,hi,len(T)),'linear %.3f'%a,ci,'first-chunk %.3f'%fc[0],fc[1])

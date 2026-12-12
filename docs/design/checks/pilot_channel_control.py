import json,numpy as np
from pathlib import Path
from reframe.envs.rewards import Registry,source_channels,CHANNELS
from reframe.probes.advantage import trace_from_flat
r=Registry.load(); t=r.get('can_train_a','train').task_cfg
P=Path('/ICONAS/users/rishabh/reframe/data/probes/pilot_can_e5000_v1/states'); rng=np.random.default_rng(1); S=[]
import inspect; print(inspect.signature(source_channels))
for f in sorted(P.glob('fit_*.npz'))+sorted(P.glob('validation_*.npz')):
    with np.load(f) as z: z={k:z[k] for k in z.files}
    m=json.loads(str(z['meta_json'])); n=len(z['x']); C=int(z['n_cont']); G=np.full((n,C,2,7),np.nan)
    for j in range(len(z['T'])):
        c=source_channels(trace_from_flat(z,j),t,'can',(),m['consts'],m['chunk']*4)[:,:7]; d=.99**np.arange(len(c))
        G[z['br_draw'][j],z['br_cont'][j],0]=d@c; G[z['br_draw'][j],z['br_cont'][j],1]=d[:4]@c[:4]
    S.append((z['x'].reshape(n,-1).astype(float),G))
def stat(q,h):
    e=[];v=[];a=[];w=[]
    for x,G in S:
        g=G[:,0,h,q]; c=g-g.mean(); K=x@x.T; np.fill_diagonal(K,0); n=len(c); e.append(c@K@c/(n*(n-1))); v.append(c@c/(n-1))
        if G.shape[1]>1:
            y=G[:,:,h,q]; y=y[np.isfinite(y).all(1)]; u=y-y.mean(0); a.append((u[:,0]*u[:,1]).sum()/(len(u)-1)); w.append(.5*(u**2).sum()/(len(u)-1))
    e,v,a,w=map(np.array,(e,v,a,w)); R=lambda p,q_:[ (p[i].sum()/q_[i].sum()) for i in (rng.integers(0,len(p),len(p)) for _ in range(1000))]
    return "linear %.3f [%.3f, %.3f]  first-chunk %.3f [%.3f, %.3f]"%(e.sum()/v.sum(),*np.quantile(R(e,v),[.025,.975]),a.sum()/w.sum(),*np.quantile(R(a,w),[.025,.975]))
for q,nm in enumerate(CHANNELS[:7]):
    if nm in('align',): continue
    print(f"{nm:10s} full return: {stat(q,0)}")
    if nm in('dprogress','effort','path'): print(f"{'':10s} first 4 steps only: {stat(q,1)}")

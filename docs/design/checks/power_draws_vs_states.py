import numpy as np, torch
torch.set_num_threads(2); g=torch.Generator().manual_seed(0); D,k=28,8
# per state: b = sqrt(rl)*<dir in U> + sqrt(qn)*(w v1) + noise, Var b = 1. Map = step rotation of pair (v1,v2) by sign(w): exposes 2/pi of qn, keeps the linear part.
def U(z,b):              # unbiased energy over first k coordinates
    n=b.shape[1]; s=torch.einsum('snk,sn->sk',z[...,:k],b); d=((z[...,:k]**2).sum(-1)*b**2).sum(1); return ((s**2).sum(-1)-d)/(n*(n-1))
def sim(S,n,rl,qn,reps=150):
    t=[]; L=[]
    for r in range(reps):
        dl=[]; el=[]
        for c in range(0,S,32):
            m=min(32,S-c); x=torch.randn(m,n,D,generator=g); b=rl**.5*x[...,0]+qn**.5*x[...,20]*x[...,1]+(1-rl-qn)**.5*torch.randn(m,n,generator=g)
            z=x.clone(); z[...,1]=x[...,1]*torch.where(x[...,20]<0,-1.,1.)
            a=U(x,b); dl.append(U(z,b)-a); el.append(a)
        d=torch.cat(dl); t.append(float(d.mean()/(d.std()/S**.5))); L.append(float(torch.cat(el).mean()))
    return np.mean(np.array(t)>1.96),np.mean(L),np.std(L)
for rl in (.02,.04,.08):
    qn=.15*rl/(2/np.pi)
    print(f"linear energy {rl}, true gain 15%:",{f"{S}x{n}":"%.2f (sd lin %.4f)"%(p,s) for S,n in ((64,16),(256,64),(128,128),(128,256),(64,512),(128,512)) for p,_,s in [sim(S,n,rl,qn)]},flush=True)

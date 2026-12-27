"""Which estimate of the efficiency predicts the realised gain of a step best: the newest iteration or an average over several?  All recorded steps of the development runs X29 to X35 (history files under artifacts/phase3)."""
import glob
import json
import os

import numpy as np

rows=[]
for f in sorted(glob.glob('artifacts/phase3/x2[9]*/*/history.json')+glob.glob('artifacts/phase3/x3[0-5]*/*/history.json')):
    h=json.load(open(f)); name=f.split('/')[-3][:3]+' '+os.path.basename(os.path.dirname(f))
    r=[np.sign(q['r2'])*abs(q['r2'])**.5 if q.get('r2') is not None else None for q in h]
    n=[q.get('rollouts',512) for q in h]
    print(name,'r:',' '.join('%.2f'%v for v in r if v is not None))
    for i in range(len(h)-1):
        c=h[i].get('budget',3.0)
        if not c or c<=0 or r[i] is None: continue
        g=(h[i+1]['score']-h[i]['score'])/h[i]['sd']; se=((1/n[i])+(1/n[i+1]))**.5
        rows.append((name,i,c,g/(2*c)**.5,se/(2*c)**.5,[np.average(r[max(0,i-w+1):i+1],weights=n[max(0,i-w+1):i+1]) for w in (1,2,3,4,6)]))
real=np.array([x[3] for x in rows]); W=1/np.array([x[4] for x in rows])**2; P=np.array([x[5] for x in rows])
print(len(rows),'steps')
for sel,lab in ((np.ones(len(rows),bool),'all'),(np.array(['square' in x[0] for x in rows]),'square'),(np.array(['can' in x[0] for x in rows]),'can'),(np.array(['hopper' in x[0] for x in rows]),'hopper'),(np.array([x[1]>=3 for x in rows]),'iteration >= 3')):
    if sel.sum()<4: continue
    w=W[sel]; y=real[sel]
    o=[]
    for j,win in enumerate((1,2,3,4,6)):
        p=P[sel,j]; k=(w*p*y).sum()/(w*p*p).sum(); mse=(w*(y-k*p)**2).sum()/w.sum(); cc=np.cov(p,y,aweights=w); o.append('last %d: corr %.2f slope %.2f err %.4f'%(win,cc[0,1]/(cc[0,0]*cc[1,1])**.5,k,mse**.5))
    print(lab,sel.sum(),' | '.join(o))

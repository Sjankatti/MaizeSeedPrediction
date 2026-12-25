# lot-level visual quality estimate from held-out predictions
import sys,json,numpy as np
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.model_selection import StratifiedKFold
from scipy.stats import beta
O=sys.argv[1]; y=np.load(O+'/img.npz')['y']; n=len(y); C=4; P=np.load(O+'/pred.npz'); g=np.random.default_rng(7)
MODELS={'SymFuse':P['SymFuse (proposed)'],'Random forest':P['Handcrafted + random forest']}
def em(p,pr,it=300): # Saerens prior shift, pr = training prior
    q=pr.copy()
    for _ in range(it):
        r=p*(q/pr); r/=r.sum(1,keepdims=True); z=r.mean(0)
        if abs(z-q).max()<1e-7: break
        q=z
    return q
def adj(cnt,CM,it=2000): # maximum likelihood composition given confusion matrix rows P(pred|true)
    q=np.full(C,.25)
    for _ in range(it):
        w=q[:,None]*CM; w/=np.maximum(w.sum(0),1e-12); z=(w*cnt).sum(1)/cnt.sum()
        if abs(z-q).max()<1e-8: break
        q=z
    return q
def adjv(cnt,CM,it=300): # the same estimator for many resamples at once
    q=np.full((len(cnt),C),.25); f=cnt/cnt.sum(1,keepdims=True)
    for _ in range(it):
        w=q[:,:,None]*CM; w/=np.maximum(w.sum(1,keepdims=True),1e-12); z=(w*f[:,None]).sum(2)
        if abs(z-q).max()<1e-6: break
        q=z
    return q[:,0]
LT={'99% sound':[.99,.005,.004,.001],'98% sound':[.98,.01,.007,.003],'95% sound':[.95,.02,.02,.01],'90% sound':[.9,.05,.04,.01],'70% sound':[.7,.15,.12,.03]}
J={}; pr=np.bincount(y)/n
for mn,PM in MODELS.items():
    # half of the kernels estimate the confusion matrix, the other half fill the lots; repeated
    for ln,pi in LT.items():
        pi=np.array(pi)
        for N in (100,400,1000):
            E={k:[] for k in ('count','adjusted','em')}; cov={'count':0,'adjusted':0}; dec={'count':[0,0,0],'adjusted':[0,0,0]}; wid={'count':[],'adjusted':[]}; R=int(sys.argv[2]) if len(sys.argv)>2 else 1000
            for r in range(R):
                p=PM[r%3]; h=p.argmax(1); half=np.concatenate([g.permutation(np.where(y==c)[0])[:(y==c).sum()//2] for c in range(C)]); rest=np.setdiff1d(np.arange(n),half); K=np.zeros((C,C)); np.add.at(K,(y[half],h[half]),1); al=K+.05; CM=al/al.sum(1,keepdims=True)
                t=g.choice(C,N,p=pi); i=np.array([g.choice(rest[y[rest]==c]) for c in t]) if N<=100 else np.concatenate([g.choice(rest[y[rest]==c],(t==c).sum()) for c in range(C) if (t==c).any()]); cnt=np.bincount(h[i],minlength=C).astype(float); true=pi[0]
                a0=cnt[0]/N; a1=adj(cnt,CM)[0]; a2=em(p[i],pr)[0]; E['count'].append(a0-true); E['adjusted'].append(a1-true); E['em'].append(a2-true)
                k=cnt[0]; c0=(beta.ppf(.025,k,N-k+1) if k else 0,beta.ppf(.975,k+1,N-k) if k<N else 1)
                cb=g.multinomial(N,(cnt+.125)/(N+.5),200).astype(float); CB=np.stack([g.dirichlet(q,200) for q in al],1); b=adjv(cb,CB)
                c1=np.percentile(b,[2.5,97.5])
                for k_,c_ in (('count',c0),('adjusted',c1)): cov[k_]+=c_[0]<=true<=c_[1]; wid[k_].append(c_[1]-c_[0]); dec[k_][0 if c_[0]>=.95 else 1 if c_[1]<.95 else 2]+=1
            J[f'{mn}|{ln}|{N}']=dict(bias={k:float(np.mean(v)) for k,v in E.items()},rmse={k:float(np.sqrt(np.mean(np.square(v)))) for k,v in E.items()},cover={k:v/R for k,v in cov.items()},width={k:float(np.mean(v)) for k,v in wid.items()},decision={k:[x/R for x in v] for k,v in dec.items()})
            z=J[f'{mn}|{ln}|{N}']; print(mn,ln,N,{k:round(100*v,2) for k,v in z['bias'].items()},{k:round(100*v,2) for k,v in z['rmse'].items()},z['cover'],{k:np.round(v,2).tolist() for k,v in z['decision'].items()},flush=True)
json.dump(J,open(O+'/lots.json','w'),indent=1)

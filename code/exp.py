import sys,json,time,numpy as np,warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression; from sklearn.svm import SVC; from sklearn.ensemble import RandomForestClassifier; from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.model_selection import StratifiedKFold,KFold; from sklearn.metrics import roc_auc_score; from scipy.optimize import minimize
from joblib import Parallel,delayed
O=sys.argv[1]; Z=np.load(O+'/img.npz'); y=Z['y']; H=Z['H']; S=Z['S']; n=len(y); C=4; J={}; NB=['ResNet-50','MobileNetV3-L','EfficientNet-B0','EfficientNetV2-B0','Swin-T']
F={b:np.load(f'{O}/f_{b}.npz') for b in NB}; X={b:F[b]['std'] for b in NB}; XL={b:F[b]['low'] for b in NB}; J['cost']={b:dict(ms=float(F[b]['ms']),par=int(F[b]['par'])) for b in NB}
lr=lambda c=.01:make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=400,tol=1e-3))
sym=lambda x:np.concatenate([x.mean(1),abs(x[:,0]-x[:,1])],1)
lg=lambda p:np.log(np.clip(p,1e-6,1))
def met(p,y):
    h=p.argmax(1); cm=np.zeros((C,C),int); np.add.at(cm,(y,h),1); r=np.diag(cm)/cm.sum(1); pr=np.diag(cm)/np.maximum(cm.sum(0),1); c,k=p.max(1),h==y; b=np.minimum((c*10).astype(int),9); po=(h==y).mean(); pe=(cm.sum(0)*cm.sum(1)).sum()/cm.sum()**2
    return dict(acc=float(po),f1=float((2*np.diag(cm)/(cm.sum(0)+cm.sum(1))).mean()),kappa=float((po-pe)/(1-pe)),auc=float(roc_auc_score(y,p,multi_class='ovr')),nll=float(-lg(p[np.arange(len(y)),y]).mean()),ece=float(sum(abs(c[b==i].mean()-k[b==i].mean())*(b==i).mean() for i in range(10) if (b==i).any())),rec=r.tolist(),prec=pr.tolist(),cm=cm.tolist())
SP=[[(a,b) for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(y,y)] for s in range(3)]
def oof(fn,A): # -> (3,n,C)
    def one(s,a,b): return s,b,fn(A,a,b)
    P=np.zeros((3,n,C))
    for s,b,p in Parallel(2)(delayed(one)(s,a,b) for s in range(3) for a,b in SP[s]): P[s,b]=p
    return P
fit=lambda m:(lambda A,a,b:m().fit(A[a],y[a]).predict_proba(A[b]))
def late(A,a,b): m=lr().fit(A[a].reshape(-1,A.shape[2]),np.repeat(y[a],2)); p=m.predict_proba(A[b].reshape(-1,A.shape[2])).reshape(len(b),2,C); q=np.exp(lg(p).mean(1)); return q/q.sum(1,keepdims=True)
def front(A,a,b): return lr().fit(A[a,0],y[a]).predict_proba(A[b,0])
def back(A,a,b): return lr().fit(A[a,1],y[a]).predict_proba(A[b,1])
T0=time.time(); P={}
hs=sym(H); P['Handcrafted + random forest']=oof(fit(lambda:RandomForestClassifier(500,min_samples_leaf=2,random_state=0)),hs); P['Handcrafted + SVM']=oof(fit(lambda:make_pipeline(StandardScaler(),SVC(C=10,probability=True,random_state=0))),hs); print('hand',time.time()-T0,flush=True)
V={}
for b in NB:
    P[b]=oof(fit(lr),sym(X[b])); V[b]={'Front view only':oof(front,X[b]),'Back view only':oof(back,X[b]),'Late fusion of view scores':oof(late,X[b]),'Mean of view features':oof(fit(lr),X[b].mean(1)),'Mean and difference (proposed)':P[b]}; print(b,time.time()-T0,met(P[b][0],y)['acc'],flush=True)
# SymFuse: log-linear blend of the backbone heads, weights from inner out-of-fold predictions
def simplexfit(L,t,k=20.):
    M=L.shape[1]; u=np.full(M,1/M)
    def f(w): z=np.einsum('nmc,m->nc',L,w); z-=z.max(1,keepdims=True); q=np.exp(z); q/=q.sum(1,keepdims=True); g=q.copy(); g[np.arange(len(t)),t]-=1; return -lg(q[np.arange(len(t)),t]).mean()+k/2/len(t)*((w-u)**2).sum(),np.einsum('nc,nmc->m',g,L)/len(t)+k/len(t)*(w-u)
    return minimize(f,u,jac=True,bounds=[(0,4)]*M,method='L-BFGS-B').x
blend=lambda L,w:(lambda z:np.exp(z-z.max(1,keepdims=True))/np.exp(z-z.max(1,keepdims=True)).sum(1,keepdims=True))(np.einsum('nmc,m->nc',L,w))
FE=[sym(X[b]) for b in NB]
def inner(s,a,b):
    A=np.zeros((len(a),len(NB),C))
    for u,v in StratifiedKFold(5,shuffle=True,random_state=9).split(a,y[a]):
        for m,f in enumerate(FE): A[v,m]=lr().fit(f[a[u]],y[a[u]]).predict_proba(f[a[v]])
    B=np.stack([P[q][s,b] for q in NB],1); w=simplexfit(lg(A),y[a]); return s,a,b,w,blend(lg(A),w),blend(lg(B),w)
R=Parallel(2)(delayed(inner)(s,a,b) for s in range(3) for a,b in SP[s]); Pf=np.zeros((3,n,C)); W=[]; IN=[]
for s,a,b,w,pi,pb in R: Pf[s,b]=pb; W.append(w.tolist()); IN.append((s,a,b,pi))
P['SymFuse (proposed)']=Pf; J['weights']=W; P['Uniform blend']=np.stack([blend(lg(np.stack([P[q][s] for q in NB],1)),np.full(5,.2)) for s in range(3)]); print('fuse',time.time()-T0,flush=True)
J['main']={k:[met(v[s],y) for s in range(3)] for k,v in P.items()}; J['views']={b:{k:[met(v[s],y) for s in range(3)] for k,v in q.items()} for b,q in V.items()}
# ablation: leave one backbone out (uniform weights), one view with all backbones
J['loo']={q:[met(blend(lg(np.stack([P[r][s] for r in NB if r!=q],1)),np.full(4,.25)),y) for s in range(3)] for q in NB}
J['oneview']={v:[met(blend(lg(np.stack([V[r][v][s] for r in NB],1)),np.full(5,.2)),y) for s in range(3)] for v in ('Front view only','Back view only','Late fusion of view scores','Mean of view features')}
np.savez(O+'/pred.npz',**{k:v for k,v in P.items()})
# paired bootstrap over kernels, average of three repeats
g=np.random.default_rng(0); ix=g.integers(0,n,(5000,n)); ok={k:np.mean([v[s].argmax(1)==y for s in range(3)],0) for k,v in P.items()}; f=ok['SymFuse (proposed)']; J['tests']={}
for k,v in ok.items(): bs=v[ix].mean(1); d=(f-v)[ix].mean(1); J['tests'][k]=dict(ci=np.percentile(bs,[2.5,97.5]).tolist(),diff=float((f-v).mean()),lo=float(np.percentile(d,2.5)),hi=float(np.percentile(d,97.5)),p=float(min(1,2*min((d<=0).mean(),(d>=0).mean())+1/5000)))
# leakage: views split at random or by kernel (view-level task); shortcut controls
def viewsplit(b,mk,grp,s):
    A=X[b].reshape(2*n,-1); yy=np.repeat(y,2); q=[]
    for a,t in (StratifiedKFold(5,shuffle=True,random_state=s).split(yy,yy) if not grp else ((np.sort(np.r_[2*a,2*a+1]),np.sort(np.r_[2*t,2*t+1])) for a,t in SP[s])): q.append((mk().fit(A[a],yy[a]).predict(A[t])==yy[t]).mean())
    return float(np.mean(q))
nn=lambda:make_pipeline(StandardScaler(),KNeighborsClassifier(1)); J['leak']={b:{f'{m}|{"kernel" if gp else "image"}':[viewsplit(b,mk,gp,s) for s in range(3)] for m,mk in (('linear',lr),('1-NN',nn)) for gp in (False,True)} for b in ('MobileNetV3-L','ResNet-50')}; print('leak',J['leak'],flush=True)
sz=np.log(S.reshape(n,-1).astype(float)); J['size_only']=[met(p,y) for p in oof(fit(lambda:RandomForestClassifier(300,min_samples_leaf=5,random_state=0)),sz)]
J['lowres']={b:dict(train_std_test_low=[],train_low_test_low=[]) for b in NB}
for b in NB:
    s0,s1=sym(X[b]),sym(XL[b]); p1=np.zeros((n,C)); p2=np.zeros((n,C))
    for a,t in SP[0]: p1[t]=lr().fit(s0[a],y[a]).predict_proba(s1[t]); p2[t]=lr().fit(s1[a],y[a]).predict_proba(s1[t])
    J['lowres'][b]=dict(train_std_test_low=met(p1,y),train_low_test_low=met(p2,y))
# near-duplicate check between different kernels
A=sym(X['ResNet-50'])[:,:2048]; A=A/np.linalg.norm(A,axis=1,keepdims=True); G=A@A.T; np.fill_diagonal(G,0); u=np.triu(G); J['neardup']={str(t):int((u>t).sum()) for t in (.95,.97,.98,.99)}; t=np.argsort(-u.ravel())[:6]; J['neardup_top']=[(str(Z['name'][i//n]),str(Z['name'][i%n]),float(u.ravel()[i])) for i in t]
# conformal sets with class-conditional quantiles from inner out-of-fold scores
def q_(s,al): k=int(np.ceil((len(s)+1)*(1-al))); return np.inf if k>len(s) else np.sort(s)[k-1]
J['conf']={}
for al in (.01,.02,.05,.1):
    r={'class':[], 'overall':[]}
    for s,a,b,pi in IN:
        sc=1-pi[np.arange(len(a)),y[a]]; qc=np.array([q_(sc[y[a]==c],al) for c in range(C)]); qo=q_(sc,al); pb=P['SymFuse (proposed)'][s,b]
        for k,qq in (('class',qc),('overall',np.full(C,qo))):
            SS=(1-pb)<=qq; m=SS.sum(1); one=m==1; hh=SS.argmax(1); r[k].append([SS[np.arange(len(b)),y[b]].mean(),*[SS[y[b]==c,c].mean() for c in range(C)],one.mean(),(hh[one]==y[b][one]).mean(),m.mean(),(m==0).mean()])
    J['conf'][str(al)]={k:np.mean(v,0).tolist() for k,v in r.items()}
json.dump(J,open(O+'/results.json','w'),indent=1)
for k,v in J['main'].items(): print(f'{k:30s}',*[f"{np.mean([x[m] for x in v]):.4f}" for m in ('acc','f1','kappa','auc','nll','ece')],np.round(np.mean([x['rec'] for x in v],0),3),{a:round(b,4) if not isinstance(b,list) else np.round(b,4).tolist() for a,b in J['tests'][k].items()})
for b in ('MobileNetV3-L',): print({k:round(np.mean([x['acc'] for x in v]),4) for k,v in J['views'][b].items()})
print({k:round(np.mean([x['acc'] for x in v]),4) for k,v in {**J['loo'],**J['oneview']}.items()}); print('size only',J['size_only'][0]['acc'],J['size_only'][0]['rec']); print({b:(round(v['train_std_test_low']['acc'],3),round(v['train_low_test_low']['acc'],3)) for b,v in J['lowres'].items()}); print(J['neardup'],J['neardup_top'][:3]); print(json.dumps(J['conf'])); print(np.round(np.mean(W,0),2),time.time()-T0)

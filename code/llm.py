import sys,json,numpy as np; from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
O=sys.argv[1]; Z=np.load(O+'/img.npz'); y=Z['y']; n=len(y); ix=np.load(O+'/llm_idx.npy'); D=json.load(open(O+'/llm_pred.json')); m='HDBF'; p=np.array([m.index(c) for c in D['pred']]); t=y[ix]; P=np.load(O+'/pred.npz')
cm=np.zeros((4,4),int); np.add.at(cm,(t,p),1); k=p==t; low=np.zeros(160,bool); low[np.array(D['low_conf'])-1]=1
def wil(k,n): r=binomtest(int(k),int(n)).proportion_ci(method='wilson'); return [r.low,r.high]
f1=lambda c:float(np.mean(2*np.diag(c)/(c.sum(0)+c.sum(1))))
J=dict(n=160,acc=float(k.mean()),ci=wil(k.sum(),160),f1=f1(cm),cm=cm.tolist(),rec=(np.diag(cm)/cm.sum(1)).tolist(),low_n=int(low.sum()),low_acc=float(k[low].mean()),high_acc=float(k[~low].mean()),err=[dict(no=int(i+1),kernel=str(Z['name'][ix[i]]),truth=m[t[i]],pred=m[p[i]],low=bool(low[i])) for i in np.where(~k)[0]],vs={})
for q in ('SymFuse (proposed)','MobileNetV3-L','Handcrafted + SVM'):
    r=[]
    for s in range(3): d=P[q][s][ix].argmax(1)==t; b,c=int((d&~k).sum()),int((~d&k).sum()); r.append(dict(acc=float(d.mean()),model_only=b,llm_only=c,p=float(binomtest(min(b,c),b+c).pvalue) if b+c else 1.))
    J['vs'][q]=r
# same information budget: seven labelled kernels per class, none of them test kernels
X=np.load(O+'/f_MobileNetV3-L.npz')['std']; S=np.concatenate([X.mean(1),abs(X[:,0]-X[:,1])],1); g=np.random.default_rng(1); pool=np.setdiff1d(np.arange(n),ix); r=[]
for _ in range(200): a=np.concatenate([g.choice(pool[y[pool]==c],7,replace=False) for c in range(4)]); r.append((make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=400)).fit(S[a],y[a]).predict(S[ix])==t).mean())
J['seven']=dict(mean=float(np.mean(r)),lo=float(np.percentile(r,2.5)),hi=float(np.percentile(r,97.5)),better=float(np.mean(np.array(r)<k.mean())))
json.dump(J,open(O+'/llm.json','w'),indent=1); print(json.dumps(J))

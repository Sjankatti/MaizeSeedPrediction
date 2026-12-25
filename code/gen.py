# generative augmentation in feature space when few labelled kernels exist
import sys,json,time,numpy as np,torch,torch.nn as nn; torch.set_num_threads(1)
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.decomposition import PCA; from joblib import Parallel,delayed
O=sys.argv[1]; y=np.load(O+'/img.npz')['y']; n=len(y); X=np.load(O+'/f_MobileNetV3-L.npz')['std']; S=np.concatenate([X.mean(1),abs(X[:,0]-X[:,1])],1).astype('float32'); M=200
class Eps(nn.Module):
    def __init__(s,d,h=256): super().__init__(); s.e=nn.Embedding(4,32); s.f=nn.Sequential(nn.Linear(d+64,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,d))
    def forward(s,x,t,c): w=torch.exp(torch.arange(16)*-.5); a=t[:,None]*100*w; return s.f(torch.cat([x,torch.sin(a),torch.cos(a),s.e(c)],1))
def diffusion(Z,c,m,seed,T=100,steps=1500):
    torch.manual_seed(seed); d=Z.shape[1]; s=Z.std()+1e-6; x0=torch.tensor(Z/s).float(); c=torch.tensor(c).long(); ab=torch.cos((torch.arange(T+1)/T+.008)/1.008*np.pi/2)**2; ab=(ab/ab[0]).clamp(1e-4,1); net=Eps(d); op=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-3); sc=torch.optim.lr_scheduler.CosineAnnealingLR(op,steps)
    for _ in range(steps):
        i=torch.randint(0,len(x0),(128,)); t=torch.randint(1,T+1,(128,)); e=torch.randn(128,d); x=ab[t].sqrt()[:,None]*x0[i]+(1-ab[t]).sqrt()[:,None]*e; l=((net(x,t/T,c[i])-e)**2).mean(); op.zero_grad(); l.backward(); op.step(); sc.step()
    q=torch.arange(4).repeat_interleave(m); x=torch.randn(len(q),d)
    with torch.no_grad():
        for t in range(T,0,-1):
            tt=torch.full((len(q),),t/T); e=net(x,tt,q); a=ab[t]/ab[t-1]; b=(1-a).clamp(max=.5); z0=((x-(1-ab[t]).sqrt()*e)/ab[t].sqrt()).clamp(-6,6); mu=ab[t-1].sqrt()*(1-a)/(1-ab[t])*z0+a.sqrt()*(1-ab[t-1])/(1-ab[t])*x; x=mu+(torch.randn_like(x)*((1-ab[t-1])/(1-ab[t])*b).sqrt() if t>1 else 0)
    return x.numpy()*s,q.numpy()
def syn(k,Z,c,g,seed):
    if k=='Diffusion model': return diffusion(Z,c,M,seed)
    out=[]
    for q in range(4):
        A=Z[c==q]; m=len(A); i=g.integers(0,m,M)
        if k=='Gaussian noise': out.append(A[i]+g.normal(0,.3*Z.std(0),(M,Z.shape[1])))
        if k=='SMOTE': D=((A[:,None]-A[None])**2).sum(-1); np.fill_diagonal(D,1e18); nb=np.argsort(D,1)[:,:min(5,m-1)]; out.append(A[i]+g.random((M,1))*(A[nb[i,g.integers(0,nb.shape[1],M)]]-A[i]))
        if k=='Class Gaussian': W=np.concatenate([Z[c==r]-Z[c==r].mean(0) for r in range(4)]); C=.5*np.cov(W.T)+.5*np.diag(W.var(0))+1e-6*np.eye(Z.shape[1]); out.append(g.multivariate_normal(A.mean(0),C,M,method='cholesky'))
    return np.concatenate(out),np.repeat(np.arange(4),M)
MT=['No augmentation','Gaussian noise','SMOTE','Class Gaussian','Diffusion model']
def run(k,r):
    g=np.random.default_rng(1000*k+r); a=np.concatenate([g.choice(np.where(y==c)[0],k,replace=False) for c in range(4)]); te=np.setdiff1d(np.arange(n),a); sc=StandardScaler().fit(S[a]); A,B=sc.transform(S[a]),sc.transform(S[te]); p=PCA(min(4*k-1,64)).fit(A); Za,Zb=p.transform(A),p.transform(B); out=[]
    f=lambda X_,y_,w:LogisticRegression(C=.01,max_iter=500).fit(X_,y_,sample_weight=w)
    for q in MT:
        if q==MT[0]: m=f(Za,y[a],None); X_=None
        else: X_,c_=syn(q,Za,y[a],g,r); m=f(np.concatenate([Za,X_]),np.r_[y[a],c_],np.r_[np.full(len(a),1.),np.full(len(c_),len(a)/len(c_))])
        h=m.predict_proba(Zb); t=y[te]; ph=h.argmax(1); d=dict(k=k,rep=r,method=q,acc=float((ph==t).mean()),bal=float(np.mean([(ph[t==c]==c).mean() for c in range(4)])),nll=float(-np.log(h[np.arange(len(t)),t]+1e-9).mean()))
        if X_ is not None:
            only=f(X_,c_,None).predict(Zb); d['syn_only']=float(np.mean([(only[t==c]==c).mean() for c in range(4)]))
            u=Zb.std(0)+1e-9; d['mean_gap']=float(np.mean([np.linalg.norm((X_[c_==c].mean(0)-Zb[t==c].mean(0))/u)/np.sqrt(len(u)) for c in range(4)])); d['sd_ratio']=float(np.mean([X_[c_==c].std(0).mean()/Zb[t==c].std(0).mean() for c in range(4)]))
        out.append(d)
    return out
if __name__=='__main__':
    t=time.time(); R=[]
    for k in (3,5,10,20,50):
        for o in Parallel(2)(delayed(run)(k,r) for r in range(30)): R+=o
        import pandas as pd; D=pd.DataFrame(R); print(k,round(time.time()-t)); print(D[D.k==k].groupby('method')[['bal','nll','syn_only','mean_gap','sd_ratio']].mean().round(4),flush=True); json.dump(R,open(O+'/gen.json','w'))

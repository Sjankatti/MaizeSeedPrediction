# (1) a numbering group of the discoloured class is absent from training; (2) a whole class is absent and conformal sets must flag it
import sys,json,numpy as np; O=sys.argv[1]; src=open('code/exp.py').read(); exec(src.split("T0=time.time()")[0]); T0=time.time(); a=src.index("def simplexfit"); e=src.index("FE=[sym"); exec(src[a:e])
def q_(s,al): k=int(np.ceil((len(s)+1)*(1-al))); return np.inf if k>len(s) else np.sort(s)[k-1]
nm=Z['name']; g2=np.array(['discolored_1' in x for x in nm]); g1=(y==1)&~g2; FE=[sym(X[b]) for b in NB]; out={}
def fused(tr,te,cls): # train on tr, return blended probabilities for te and out-of-fold ones for tr; labels re-indexed to cls
    yy=np.searchsorted(cls,y); K=len(cls); A=np.zeros((len(tr),5,K))
    for u,v in StratifiedKFold(5,shuffle=True,random_state=9).split(tr,yy[tr]):
        for m,f in enumerate(FE): A[v,m]=lr().fit(f[tr[u]],yy[tr[u]]).predict_proba(f[tr[v]])
    B=np.stack([lr().fit(f[tr],yy[tr]).predict_proba(f[te]) for f in FE],1); w=simplexfit(lg(A),yy[tr]); return blend(lg(B),w),blend(lg(A),w),yy
g=np.random.default_rng(0)
for n,(hold,keep) in {'second':(g2,g1),'first':(g1,g2)}.items():
    r=[];q=[]
    for a_,b_ in SP[0]:
        # same number of discoloured training kernels in both arms: half of the class
        other=a_[y[a_]!=1]; d_abs=a_[keep[a_]]; d_all=a_[y[a_]==1]; d_mix=g.permutation(d_all)[:len(d_abs)]; te=b_[hold[b_]]
        for lst,d in ((r,d_abs),(q,d_mix)): p,_,_=fused(np.sort(np.r_[other,d]),te,np.arange(4)); lst+= (p.argmax(1)==1).tolist()
    out[n]=dict(absent=float(np.mean(r)),mixed=float(np.mean(q)),n=len(r)); print(n,out[n],time.time()-T0,flush=True)
out['novel']={}
for c in range(4):
    cls=np.array([k for k in range(4) if k!=c]); R_={al:[[],[]] for al in (.02,.05)}; mp=[[],[]]; h=np.zeros(4)
    for a_,b_ in SP[0]:
        tr=a_[y[a_]!=c]; p,po,yy=fused(tr,b_,cls); s=1-po[np.arange(len(tr)),yy[tr]]; nw=y[b_]==c; np.add.at(h,cls[p[nw].argmax(1)],1)
        for al in R_:
            t=np.array([q_(s[yy[tr]==k],al) for k in range(3)]) if 'q_' in globals() else None; m=((1-p)<=t).sum(1); R_[al][0]+=(m[nw]!=1).tolist(); R_[al][1]+=(m[~nw]!=1).tolist()
        mp[0]+=p[nw].max(1).tolist(); mp[1]+=p[~nw].max(1).tolist()
    from sklearn.metrics import roc_auc_score as ra
    out['novel'][str(c)]=dict(flag={str(al):[float(np.mean(v)) for v in R_[al]] for al in R_},auc=float(ra(np.r_[np.ones(len(mp[0])),np.zeros(len(mp[1]))],-np.r_[mp[0],mp[1]])),called=(h/h.sum()).tolist()); print(c,out['novel'][str(c)],flush=True)
json.dump(out,open(O+'/shift.json','w'),indent=1)

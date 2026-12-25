import sys,json,time,numpy as np,torch,timm,cv2,warnings; warnings.filterwarnings('ignore'); torch.set_num_threads(2); sys.path.insert(0,'code')
from common import mask; from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.model_selection import StratifiedKFold
O=sys.argv[1]; Z=np.load(O+'/img.npz'); I=Z['I'].reshape(-1,224,224,3); y=Z['y']; n=len(y); g=np.random.default_rng(0)
MS={'MobileNetV3-L':'mobilenetv3_large_100.ra_in1k','EfficientNet-B0':'efficientnet_b0.ra_in1k'}; N={}
for b,m in MS.items(): N[b]=timm.create_model(m,pretrained=True,pretrained_cfg_overlay=dict(file=f'w/{m}.pth.clean'),num_classes=0).eval()
c=timm.get_pretrained_cfg('mobilenetv3_large_100.ra_in1k'); mu,sd=[torch.tensor(v).view(1,3,1,1) for v in (c.mean,c.std)]
def ex(b,X):
    with torch.inference_mode(): return np.concatenate([N[b]((torch.tensor(X[i:i+32][...,::-1].copy()).permute(0,3,1,2).float()/255-mu)/sd).numpy() for i in range(0,len(X),32)])
sym=lambda x:(lambda x:np.concatenate([x.mean(1),abs(x[:,0]-x[:,1])],1))(x.reshape(n,2,-1)); lr=lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=400,tol=1e-3))
M=np.stack([mask(a) for a in I]); print('mask share',M.mean())
def jpg(q): return lambda a,i:cv2.imdecode(cv2.imencode('.jpg',a,[1,q])[1],1)
def wb(r,b): return lambda a,i:cv2.merge([cv2.convertScaleAbs(a[...,0],alpha=b),a[...,1],cv2.convertScaleAbs(a[...,2],alpha=r)])
D=lambda a,i:cv2.dilate(M[i],np.ones((9,9),np.uint8))[...,None]
def rot(a,i): t=g.uniform(0,360); return cv2.warpAffine(a,cv2.getRotationMatrix2D((112,112),t,.8),(224,224))
T={'None (reference)':lambda a,i:a,'Neighbours removed':lambda a,i:a*D(a,i),'Kernel removed, surroundings kept':lambda a,i:a*(1-D(a,i)),'Silhouette only':lambda a,i:np.repeat(M[i][...,None]*255,3,2).astype(np.uint8),'Grey scale':lambda a,i:cv2.cvtColor(cv2.cvtColor(a,6),8),
 'Random rotation':rot,'Darker, x0.6':lambda a,i:cv2.convertScaleAbs(a,alpha=.6),'Brighter, x1.4':lambda a,i:cv2.convertScaleAbs(a,alpha=1.4),'Warm light':wb(1.2,.8),'Cool light':wb(.8,1.2),'Gaussian blur, sd 3 px':lambda a,i:cv2.GaussianBlur(a,(0,0),3),'Gaussian noise, sd 25':lambda a,i:np.clip(a+g.normal(0,25,a.shape),0,255).astype(np.uint8),'JPEG, quality 15':jpg(15)}
cv2.imwrite(O+'/corr.png',np.hstack([np.vstack([T[k](I[j],j) for j in (100*2,500*2,900*2,1100*2)]) for k in list(T)[:5]])); F={}; J={}
for k,f in T.items():
    X=np.stack([f(a,i) for i,a in enumerate(I)]).astype(np.uint8); F[k]={b:sym(ex(b,X)) for b in MS}
sp=list(StratifiedKFold(5,shuffle=True,random_state=0).split(y,y))
for k in T:
    J[k]={}
    for b in MS:
        p1=np.zeros(n,int); p2=np.zeros(n,int)
        for a,t in sp: p1[t]=lr().fit(F['None (reference)'][b][a],y[a]).predict(F[k][b][t]); p2[t]=lr().fit(F[k][b][a],y[a]).predict(F[k][b][t])
        rec=lambda p:[float((p[y==c]==c).mean()) for c in range(4)]
        J[k][b]=dict(shift=float((p1==y).mean()),shift_rec=rec(p1),retrain=float((p2==y).mean()),retrain_rec=rec(p2))
    print(k,{b:(round(v['shift'],3),round(v['retrain'],3)) for b,v in J[k].items()},np.round(J[k]['MobileNetV3-L']['retrain_rec'],2),flush=True)
# occlusion maps: fall of the true-class log-odds when a grey-black patch hides part of the view
b='MobileNetV3-L'; a,t=sp[0]; m=lr().fit(F['None (reference)'][b][a],y[a]); sel=np.concatenate([g.choice(t[y[t]==c],12,replace=False) for c in range(4)]); H=np.zeros((48,2,14,14)); FR=ex(b,I).reshape(n,2,-1); mm=[]
for q,i in enumerate(sel):
    base=m.predict_proba(sym1:=np.concatenate([FR[i].mean(0),abs(FR[i,0]-FR[i,1])])[None])[0]; lo=lambda p:np.log(p[:,y[i]]+1e-9)-np.log(1-p[:,y[i]]+1e-9)
    for v in range(2):
        X=[]
        for r in range(14):
            for s in range(14): x=I[2*i+v].copy(); x[max(0,r*16-12):r*16+28,max(0,s*16-12):s*16+28]=0; X.append(x)
        e=ex(b,np.stack(X)); o=FR[i,1-v][None]; f=np.concatenate([(e+o)/2,abs(e-o)],1); H[q,v]=(lo(base[None])[0]-lo(m.predict_proba(f))).reshape(14,14)
        h=np.maximum(H[q,v],0); mk=cv2.resize(M[2*i+v].astype(np.float32),(14,14),interpolation=cv2.INTER_AREA); mm.append((int(y[i]),float((h*mk).sum()/max(h.sum(),1e-9)),float(mk.mean())))
np.savez(O+'/occ.npz',H=H,sel=sel); J['_occ']={str(c):[float(np.mean([z[k] for z in mm if z[0]==c])) for k in (1,2)] for c in range(4)}; print(J['_occ'])
json.dump(J,open(O+'/robust.json','w'),indent=1)

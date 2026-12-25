import sys,json,numpy as np,torch,timm,cv2,warnings; warnings.filterwarnings('ignore'); torch.set_num_threads(1); sys.path.insert(0,'code')
from common import mask; from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import RandomForestClassifier; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.model_selection import StratifiedKFold
O=sys.argv[1]; Z=np.load(O+'/img.npz'); I=Z['I'].reshape(-1,224,224,3); y=Z['y']; n=len(y); c=timm.get_pretrained_cfg('mobilenetv3_large_100.ra_in1k'); net=timm.create_model('mobilenetv3_large_100.ra_in1k',pretrained=True,pretrained_cfg_overlay=dict(file='w/mobilenetv3_large_100.ra_in1k.pth.clean'),num_classes=0).eval(); mu,sd=[torch.tensor(v).view(1,3,1,1) for v in (c.mean,c.std)]
K9=np.ones((9,9),np.uint8); NB=[]; OB=[]; bg=np.zeros((2*n,7)); has=np.zeros(2*n,bool); ar=np.zeros(2*n)
for i,a in enumerate(I):
    m=cv2.dilate(mask(a),K9); g=cv2.GaussianBlur(a.max(2),(5,5),0); o=((g>40)&(m==0)).astype(np.uint8); o=cv2.morphologyEx(o,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); has[i]=o.sum()>.005*224*224; ar[i]=o.mean(); NB.append(a*o[...,None]); OB.append(a*m[...,None]); b=a[(m==0)&(cv2.dilate(o,K9)==0)&(a.max(2)>0)]; bg[i]=np.r_[b.mean(0),b.std(0),np.median(b)] if len(b)>50 else 0
def ex(X):
    X=np.stack(X)
    with torch.inference_mode(): f=np.concatenate([net((torch.tensor(X[i:i+32][...,::-1].copy()).permute(0,3,1,2).float()/255-mu)/sd).numpy() for i in range(0,len(X),32)]).reshape(n,2,-1)
    return np.concatenate([f.mean(1),abs(f[:,0]-f[:,1])],1)
lr=lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=400)); rf=lambda:RandomForestClassifier(400,min_samples_leaf=3,random_state=0); h2=has.reshape(n,2).any(1); J=dict(has=[float(h2[y==q].mean()) for q in range(4)],area=[float(ar.reshape(n,2).mean(1)[y==q].mean()) for q in range(4)],bg=[bg.reshape(n,2,7).mean(1)[y==q,:3].mean(0).tolist() for q in range(4)])
sz=np.log(Z['S'].reshape(n,-1).astype(float))
for k,(X,m) in {'Neighbours only':(ex(NB),lr),'Background level only':(bg.reshape(n,-1),rf),'Crop size only':(sz,rf),'Kernel on pure black':(ex(OB),lr)}.items():
    A=[];Q=[];W=[]
    for s in range(3):
        p=np.zeros(n,int)
        for a,t in StratifiedKFold(5,shuffle=True,random_state=s).split(y,y): p[t]=m().fit(X[a],y[a]).predict(X[t])
        A.append((p==y).mean()); Q.append([(p[y==q]==q).mean() for q in range(4)]); W.append((p==y)[h2].mean())
    J[k]=dict(acc=float(np.mean(A)),rec=np.mean(Q,0).tolist(),acc_with_neigh=float(np.mean(W))); print(k,J[k],flush=True)
json.dump(J,open(O+'/context.json','w'),indent=1); print(J['has'],J['area'],J['bg']); cv2.imwrite(O+'/ctx.png',np.hstack([np.vstack([v[j] for j in (200,1000,1800,2300)]) for v in (I,OB,NB)]))

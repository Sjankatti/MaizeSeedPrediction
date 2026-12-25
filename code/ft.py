import sys,json,time,numpy as np,torch,timm,torch.nn as nn,cv2; torch.set_num_threads(2); from sklearn.model_selection import StratifiedKFold
O=sys.argv[1]; Z=np.load(O+'/img.npz'); y=Z['y']; n=len(y); R=160; I=np.stack([cv2.resize(a,(R,R),interpolation=cv2.INTER_AREA) for a in Z['I'].reshape(-1,224,224,3)])[...,::-1].reshape(n,2,R,R,3); m='mobilenetv3_large_100.ra_in1k'; c=timm.get_pretrained_cfg(m); mu,sd=[torch.tensor(v).view(1,3,1,1) for v in (c.mean,c.std)]; T=torch.tensor(I.copy()).permute(0,1,4,2,3); Y=torch.tensor(y).long(); EP=5; BS=16
class Net(nn.Module):
    def __init__(s,mode): super().__init__(); s.b=timm.create_model(m,pretrained=mode!='scratch',pretrained_cfg_overlay=dict(file=f'w/{m}.pth.clean'),num_classes=0); s.h=nn.Sequential(nn.BatchNorm1d(2560),nn.Dropout(.3),nn.Linear(2560,4))
    def forward(s,x): f=s.b(x.flatten(0,1)).view(len(x),2,-1); return s.h(torch.cat([f.mean(1),(f[:,0]-f[:,1]).abs()],1))
norm=lambda x:((x.flatten(0,1).float()/255-mu)/sd).view(x.shape)
def aug(x,g):
    if torch.rand(1,generator=g)<.5: x=x.flip(-1)
    if torch.rand(1,generator=g)<.5: x=x.flip(-2)
    return torch.rot90(x,int(torch.randint(0,4,(1,),generator=g)),(-2,-1))
J={}; 
for mode in ('scratch','finetune'):
    P=np.zeros((n,4)); log=[]; t0=time.time()
    for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=0).split(y,y)):
        torch.manual_seed(f); g=torch.Generator().manual_seed(f); net=Net(mode); lr=1e-3 if mode=='scratch' else 5e-4; op=torch.optim.AdamW([dict(params=net.b.parameters(),lr=lr),dict(params=net.h.parameters(),lr=1e-3)],weight_decay=.02); st=EP*(len(a)//BS); sc=torch.optim.lr_scheduler.OneCycleLR(op,[lr,1e-3],total_steps=st,pct_start=.2)
        for e in range(EP):
            net.train(); o=a[torch.randperm(len(a),generator=g).numpy()]; L=0
            for i in range(len(a)//BS):
                j=o[i*BS:(i+1)*BS]; x=norm(torch.stack([aug(T[k],g) for k in j])).to(memory_format=torch.contiguous_format); l=nn.functional.cross_entropy(net(x),Y[j],label_smoothing=.05); op.zero_grad(); l.backward(); op.step(); sc.step(); L+=l.item()
            net.eval()
            with torch.inference_mode(): q=torch.cat([net(norm(T[b[i:i+32]])).softmax(1) for i in range(0,len(b),32)]).numpy()
            log.append(dict(fold=f,epoch=e+1,loss=L/(len(a)//BS),acc=float((q.argmax(1)==y[b]).mean()))); print(mode,log[-1],round(time.time()-t0),flush=True)
        P[b]=q
    J[mode]=dict(acc=float((P.argmax(1)==y).mean()),rec=[float((P[y==c].argmax(1)==c).mean()) for c in range(4)],log=log,sec=time.time()-t0); np.save(f'{O}/ft_{mode}.npy',P); json.dump(J,open(O+'/ft.json','w')); print(mode,J[mode]['acc'],J[mode]['rec'],flush=True)

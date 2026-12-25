# small class-conditional pixel diffusion model, trained on the training part of fold 1 only
import sys,json,time,numpy as np,torch,torch.nn as nn,cv2; torch.set_num_threads(2); from sklearn.model_selection import StratifiedKFold
O=sys.argv[1]; MIN=float(sys.argv[2]); Z=np.load(O+'/img.npz'); y=Z['y']; n=len(y); a,b=next(StratifiedKFold(5,shuffle=True,random_state=0).split(y,y)); I=np.stack([cv2.resize(x,(32,32),interpolation=cv2.INTER_AREA) for x in Z['I'][a].reshape(-1,224,224,3)]); X=(torch.tensor(I).permute(0,3,1,2).float()/127.5-1).contiguous(); Y=torch.tensor(np.repeat(y[a],2)).long(); torch.manual_seed(0); T=400; BS=32
ab=torch.cos((torch.arange(T+1)/T+.008)/1.008*np.pi/2)**2; ab=(ab/ab[0]).clamp(1e-4,1)
def emb(t): w=torch.exp(torch.arange(32)*-.29); q=t[:,None]*w; return torch.cat([q.sin(),q.cos()],1)
class RB(nn.Module):
    def __init__(s,i,o): super().__init__(); s.a=nn.Sequential(nn.GroupNorm(8,i),nn.SiLU(),nn.Conv2d(i,o,3,1,1)); s.t=nn.Linear(128,2*o); s.n=nn.GroupNorm(8,o,affine=False); s.b=nn.Sequential(nn.SiLU(),nn.Conv2d(o,o,3,1,1)); s.k=nn.Conv2d(i,o,1) if i!=o else nn.Identity()
    def forward(s,x,e): h=s.n(s.a(x)); u,v=s.t(e)[:,:,None,None].chunk(2,1); return s.k(x)+s.b(h*(1+u)+v)
class At(nn.Module):
    def __init__(s,c): super().__init__(); s.n=nn.GroupNorm(8,c); s.m=nn.MultiheadAttention(c,4,batch_first=True)
    def forward(s,x): h=s.n(x).flatten(2).transpose(1,2); return x+s.m(h,h,h,need_weights=False)[0].transpose(1,2).view_as(x)
class U(nn.Module):
    def __init__(s,c=32):
        super().__init__(); s.y=nn.Embedding(5,64); s.e=nn.Sequential(nn.Linear(64,128),nn.SiLU(),nn.Linear(128,128)); s.yy=nn.Linear(64,128); s.i=nn.Conv2d(3,c,3,1,1); s.d1=RB(c,c); s.p1=nn.Conv2d(c,c,3,2,1); s.d2=RB(c,2*c); s.p2=nn.Conv2d(2*c,2*c,3,2,1); s.d3=RB(2*c,3*c); s.at=At(3*c); s.m=RB(3*c,3*c); s.u2=RB(5*c,2*c); s.u1=RB(3*c,c); s.o=nn.Sequential(nn.GroupNorm(8,c),nn.SiLU(),nn.Conv2d(c,3,3,1,1)); s.up=nn.Upsample(scale_factor=2)
    def forward(s,x,t,c): e=s.e(emb(t))+s.yy(s.y(c)); a=s.d1(s.i(x),e); b=s.d2(s.p1(a),e); m=s.m(s.at(s.d3(s.p2(b),e)),e); h=s.u2(torch.cat([s.up(m),b],1),e); return s.o(s.u1(torch.cat([s.up(h),a],1),e))
net=U(); ema=U(); ema.load_state_dict(net.state_dict()); op=torch.optim.AdamW(net.parameters(),4e-4,weight_decay=1e-4); t0=time.time(); it=0; L=[]; tr=[]
while time.time()-t0<60*MIN:
    pr=(time.time()-t0)/60/MIN; op.param_groups[0]['lr']=4e-4*min(1,(it+1)/200)*(.5+.5*np.cos(np.pi*pr))+1e-6
    i=torch.randint(0,len(X),(BS,)); x0=X[i]; x0=torch.where(torch.rand(BS,1,1,1)<.5,x0.flip(-1),x0); c=torch.where(torch.rand(BS)<.1,4,Y[i]); t=torch.randint(1,T+1,(BS,)); e=torch.randn_like(x0); A=ab[t].view(-1,1,1,1); l=((net(A.sqrt()*x0+(1-A).sqrt()*e,t,c)-e)**2).mean(); op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); op.step(); it+=1; L.append(l.item())
    with torch.no_grad():
        d=min(.999,(it+1)/(it+20)); [p.lerp_(q,1-d) for p,q in zip(ema.parameters(),net.parameters())]
    if it%1000==0: tr.append((it,float(np.mean(L[-1000:])))); print(tr[-1],round(time.time()-t0),flush=True)
@torch.no_grad()
def sample(c,S=50,w=.5):
    x=torch.randn(len(c),3,32,32); ts=torch.linspace(T,0,S+1).long()
    for u,v in zip(ts[:-1],ts[1:]):
        t=torch.full((len(c),),int(u)); e0=ema(x,t,torch.full_like(c,4)); e=e0+w*(ema(x,t,c)-e0); z=((x-(1-ab[u]).sqrt()*e)/ab[u].sqrt()).clamp(-1,1); e=(x-ab[u].sqrt()*z)/(1-ab[u]).sqrt(); x=ab[v].sqrt()*z+(1-ab[v]).sqrt()*e
    return ((x+1)*127.5).round().clamp(0,255).byte().permute(0,2,3,1).numpy()
G=np.concatenate([sample(torch.full((100,),c)) for c in range(4) for _ in range(2)]); gy=np.repeat(np.arange(4),200); np.savez(O+'/pix.npz',G=G,gy=gy,a=a,b=b,trace=np.array(tr)); json.dump(dict(steps=it,par=sum(p.numel() for p in net.parameters()),loss=tr[-1][1],min=MIN),open(O+'/pix_train.json','w')); print('done',it)

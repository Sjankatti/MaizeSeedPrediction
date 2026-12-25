import sys; from common import *
K=load(sys.argv[1]); y=np.array([k[2] for k in K]); I=np.zeros((1300,2,224,224,3),np.uint8); H=[]; S=[]
def hand(a):
    m=mask(a); ar=m.sum()+1; cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); c=max(cs,key=cv2.contourArea); A=cv2.contourArea(c)+1; P=cv2.arcLength(c,True); hl=cv2.contourArea(cv2.convexHull(c))+1; (_,(w,h),_)=cv2.minAreaRect(c); hu=cv2.HuMoments(cv2.moments(c)).ravel()
    f=[A/a.shape[0]/a.shape[1],4*np.pi*A/P**2,A/hl,min(w,h)/(max(w,h)+1)]+list(-np.sign(hu)*np.log10(abs(hu)+1e-12)); b=m>0
    for sp in (cv2.COLOR_BGR2HSV,cv2.COLOR_BGR2LAB):
        q=cv2.cvtColor(a,sp)[b].astype(float); f+=list(q.mean(0))+list(q.std(0))+list(np.percentile(q,[10,50,90],0).ravel())
    g=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY); f+=[cv2.Laplacian(g,cv2.CV_64F)[b].std(),(g[b]>200).mean(),(g[b]<60).mean()]
    s=cv2.resize(g,(128,128)); e=cv2.resize(m,(128,128),interpolation=0)>0; d=np.zeros((126,126),int); ce=s[1:-1,1:-1]
    for i,(u,v) in enumerate(((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0))): d|=(s[u:126+u,v:126+v]>=ce).astype(int)<<i
    bt=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],1); tr=(bt!=np.roll(bt,1,1)).sum(1); lut=np.where(tr<=2,bt.sum(1),9); f+=list(np.bincount(lut[d][e[1:-1,1:-1]],minlength=10)/max(1,e[1:-1,1:-1].sum())); return f
for i,(a,b,c) in enumerate(K):
    r=[]
    for j,f in enumerate((a,b)): im=cv2.imread(f); S.append(im.shape[:2]); I[i,j]=square(im,224); r.append(hand(im))
    H.append(r)
np.savez(sys.argv[2]+'/img.npz',I=I,y=y,H=np.array(H),S=np.array(S).reshape(1300,2,2),name=[os.path.basename(k[0])[:-10] for k in K])

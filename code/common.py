import cv2,glob,os,numpy as np,re
CL=['Healthy','Discolored','Broken','Foreign matter']; DIR={'Healthy':0,'Discolored':1,'Broken':2,'Other Particals':3}
def load(root):
    K=[]
    for d,c in DIR.items():
        for f in sorted(glob.glob(f'{root}/{d}/*_front.png')): K.append((f,f.replace('_front','_back'),c))
    assert len(K)==1300 and all(os.path.exists(b) for _,b,_ in K); return K
def square(a,s):
    """pad to a square with black, then resize"""
    h,w=a.shape[:2]; m=max(h,w); b=np.zeros((m,m,3),np.uint8); y,x=(m-h)//2,(m-w)//2; b[y:y+h,x:x+w]=a; return cv2.resize(b,(s,s),interpolation=cv2.INTER_AREA)
def mask(a):
    """central kernel: Otsu threshold on value, component covering most of the centre; neighbours are removed"""
    g=cv2.GaussianBlur(a.max(2),(5,5),0); t,_=cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU); m=(g>min(t,60)*.7).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((7,7),np.uint8)); n,l,st,_=cv2.connectedComponentsWithStats(m)
    h,w=m.shape; c=l[h//4:3*h//4,w//4:3*w//4]; c=c[c>0]; k=np.bincount(c).argmax() if len(c) else (1+st[1:,4].argmax() if n>1 else 0); r=(l==k).astype(np.uint8); return r

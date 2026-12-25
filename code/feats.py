import sys,os,re,hashlib,time,urllib.request,subprocess,numpy as np,torch,timm,cv2; torch.set_num_threads(2)
O=sys.argv[1]; Z=np.load(O+'/img.npz'); I=Z['I'].reshape(-1,224,224,3)[...,::-1]; S=Z['S'].reshape(-1,2)
B={'ResNet-50':'resnet50.a1_in1k','MobileNetV3-L':'mobilenetv3_large_100.ra_in1k','EfficientNet-B0':'efficientnet_b0.ra_in1k','EfficientNetV2-B0':'tf_efficientnetv2_b0.in1k','Swin-T':'swin_tiny_patch4_window7_224.ms_in1k'}
def low(a): return np.stack([cv2.resize(cv2.resize(x,(96,96),interpolation=cv2.INTER_AREA),(224,224),interpolation=cv2.INTER_LINEAR) for x in a])
for n,m in B.items():
    c=timm.get_pretrained_cfg(m); f=f'w/{m}.pth'
    if not os.path.exists(f): subprocess.run(['curl','-sL','-m','300','-o',f,c.url],check=True)
    h=hashlib.sha256(open(f,'rb').read()).hexdigest(); tag=re.findall(r'-([0-9a-f]{8})\.pth',c.url); print(n,'sha256',h[:16],'matches release tag' if tag and h.startswith(tag[0]) else 'no tag',flush=True); assert not tag or h.startswith(tag[0])
    sd=torch.load(f,map_location='cpu',weights_only=False) if tag else torch.load(f,map_location='cpu',weights_only=True); sd=sd.get('model',sd.get('state_dict',sd)) if isinstance(sd,dict) else sd; torch.save(sd,f+'.clean'); f+='.clean'
    net=timm.create_model(m,pretrained=True,pretrained_cfg_overlay=dict(file=f),num_classes=0).eval(); mu,sd=[torch.tensor(v).view(1,3,1,1) for v in (c.mean,c.std)]; t=time.time(); out={}
    for k,X in (('std',I),('low',low(I))):
        R=[]
        with torch.inference_mode():
            for i in range(0,len(X),32): x=torch.tensor(X[i:i+32].copy()).permute(0,3,1,2).float()/255; R.append(net((x-mu)/sd).numpy())
        out[k]=np.concatenate(R).reshape(1300,2,-1).astype('float32')
        if k=='std': el=time.time()-t
    np.savez(f'{O}/f_{n}.npz',**out,ms=1000*el/2600,par=sum(p.numel() for p in net.parameters())); print(n,out['std'].shape,round(1000*el/2600,1),'ms',flush=True)

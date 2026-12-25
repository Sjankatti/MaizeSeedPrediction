# all backbones and SymFuse on kernels isolated on pure black (no neighbours, no background level)
import sys,json,numpy as np,torch,timm,cv2; torch.set_num_threads(2); sys.path.insert(0,'code'); from common import mask
O=sys.argv[1]; I=np.load(O+'/img.npz')['I'].reshape(-1,224,224,3); X=np.stack([a*cv2.dilate(mask(a),np.ones((9,9),np.uint8))[...,None] for a in I])[...,::-1]
B={'ResNet-50':'resnet50.a1_in1k','MobileNetV3-L':'mobilenetv3_large_100.ra_in1k','EfficientNet-B0':'efficientnet_b0.ra_in1k','EfficientNetV2-B0':'tf_efficientnetv2_b0.in1k','Swin-T':'swin_tiny_patch4_window7_224.ms_in1k'}; R={}
for n,m in B.items():
    c=timm.get_pretrained_cfg(m); net=timm.create_model(m,pretrained=True,pretrained_cfg_overlay=dict(file=f'w/{m}.pth.clean'),num_classes=0).eval(); mu,sd=[torch.tensor(v).view(1,3,1,1) for v in (c.mean,c.std)]
    with torch.inference_mode(): R[n]=np.concatenate([net((torch.tensor(X[i:i+32].copy()).permute(0,3,1,2).float()/255-mu)/sd).numpy() for i in range(0,len(X),32)]).reshape(1300,2,-1).astype('float32')
np.savez(O+'/iso.npz',**R)
s=open('code/exp.py').read().split("# SymFuse")[0].split("T0=time.time()")[0]; src=open('code/exp.py').read(); exec(s); X=R; FE=[sym(X[b]) for b in NB]; P={b:oof(fit(lr),sym(X[b])) for b in NB}
a=src.index("def simplexfit"); e=src.index("P['Uniform blend']"); T0=time.time(); exec(src[a:e]); J={k:[met(v[s],y) for s in range(3)] for k,v in P.items()}; np.savez(O+'/iso_pred.npz',**P); json.dump(J,open(O+'/iso.json','w'))
for k,v in J.items(): print(k,np.mean([x['acc'] for x in v]),np.mean([x['rec'] for x in v],0),np.mean([x['ece'] for x in v]),flush=True)

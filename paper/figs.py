import json,sys,os,cv2,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.patches import FancyBboxPatch
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(ROOT,'code')); from common import mask
O=os.path.join(ROOT,'out',''); F=os.path.join(ROOT,'paper','fig',''); J=lambda n:json.load(open(O+n+'.json')); ONLY=sys.argv[1:]
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8a8984','axes.linewidth':.7,'xtick.color':'#52514e','ytick.color':'#52514e','axes.labelcolor':'#0b0b0b','text.color':'#0b0b0b','grid.color':'#e4e3df','grid.linewidth':.6,'axes.axisbelow':True,'savefig.dpi':400,'legend.frameon':False,'axes.titlesize':9,'axes.titleweight':'bold','axes.titlelocation':'left'})
B,OR,G,GR,INK='#2a78d6','#eb6834','#1baa7a','#8a8984','#52514e'; CL=['Healthy','Discoloured','Broken','Foreign matter']; CC=[B,OR,G,'#eda100']
def save(n): plt.savefig(F+f'Fig{n}.png',bbox_inches='tight',facecolor='white'); plt.close()
want=lambda n:not ONLY or str(n) in ONLY
def tag(a,s,x=-.02,y=1.04): a.text(x,y,s,transform=a.transAxes,fontweight='bold',fontsize=10,ha='right',va='bottom')
Z=None
def data():
    global Z
    if Z is None: z=np.load(O+'img.npz'); Z=dict(I=z['I'],y=z['y'],S=z['S'],name=z['name'])
    return Z
rgb=lambda a:a[...,::-1]
if want(1):
    f,a=plt.subplots(figsize=(6.9,5.6)); a.set(xlim=(-.6,100.6),ylim=(-.6,82.8)); a.axis('off')
    def bx(x,y,w,h,t,s='',c='#eef4fc',e=B):
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1',fc=c,ec=e,lw=.9)); k=s.count('\n') if s else 0
        a.text(x+w/2,y+h/2+((1.6+k*1.2) if s else 0),t,ha='center',va='center',fontweight='bold',fontsize=8)
        if s: a.text(x+w/2,y+h/2-1.9+k*.1,s,ha='center',va='center',fontsize=7,color=INK,linespacing=1.25)
    def ar(*p):
        for i in range(len(p)-2): a.plot([p[i][0],p[i+1][0]],[p[i][1],p[i+1][1]],color=INK,lw=.9)
        a.annotate('',xy=p[-1],xytext=p[-2],arrowprops=dict(arrowstyle='-|>',color=INK,lw=.9,shrinkA=0,shrinkB=0))
    g,ge='#f3f2ee',GR
    bx(0,70,29,12,'Two views per kernel','top and bottom camera',g,ge); bx(35.5,70,29,12,'Shortcut audit','neighbours, background,\nsize, blur, view leakage','#fdf1ec',OR); bx(71,70,29,12,'Kernel-level folds','both views stay together',g,ge)
    bx(0,50,46,12,'Pretrained image encoders','ResNet, MobileNet, EfficientNet (two), Swin'); bx(54,50,46,12,'Feature diffusion model','synthetic features when few kernels are labelled','#eaf7f2',G)
    bx(18,33,64,11,'SymFuse','order-free view fusion, one linear head per encoder, regularised blend')
    bx(0,15,30,12,'Conformal referral','one class: automatic\notherwise: inspector'); bx(35,15,30,12,'Lot estimate','share of sound kernels\nwith a 95% interval'); bx(70,15,30,12,'Multimodal LLM','blind second reader\nfor referred kernels','#eaf7f2',G)
    bx(18,0,64,9,'LLM lot report and rule-based verifier','every number, class and decision is checked against the lot record','#eaf7f2',G)
    ar((29,76),(35.5,76)); ar((64.5,76),(71,76)); ar((14.5,70),(14.5,62)); ar((85.5,70),(85.5,66),(40,66),(40,62)); ar((46,56),(54,56)); ar((30,50),(30,44)); ar((70,50),(70,44)); ar((24,33),(24,30),(15,30),(15,27)); ar((50,33),(50,27)); ar((30,17.5),(32.5,17.5),(32.5,12),(85,12),(85,15)); ar((50,15),(50,9)); save(1)
if want(2):
    z=data(); g=np.random.default_rng(5); f,ax=plt.subplots(4,8,figsize=(6.9,3.75))
    for c in range(4):
        for k,i in enumerate(g.choice(np.where(z['y']==c)[0],4,replace=False)):
            for v in range(2): a=ax[c,2*k+v]; a.imshow(rgb(z['I'][i,v])); a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
            if c==0: ax[c,2*k].set_title('front',fontsize=7.5,fontweight='normal',loc='center',pad=3); ax[c,2*k+1].set_title('back',fontsize=7.5,fontweight='normal',loc='center',pad=3)
        ax[c,0].set_ylabel(CL[c],fontsize=8)
    plt.subplots_adjust(wspace=.04,hspace=.06); save(2)
if want(3):
    z=data(); f,ax=plt.subplots(2,2,figsize=(6.6,4.6),sharex=True,sharey=True)
    for c,a in enumerate(ax.ravel()):
        s=z['S'].reshape(-1,2); q=np.repeat(z['y'],2)==c; a.scatter(s[~q,1],s[~q,0],s=2,color='#dcdad4',lw=0,rasterized=True); a.scatter(s[q,1],s[q,0],s=4,color=CC[c],lw=0,alpha=.55,rasterized=True); m=np.median(s[q],0); a.set_title(f'{CL[c]}: median {m[1]:.0f} × {m[0]:.0f} px',fontsize=8.5); a.grid(True)
    f.supxlabel('Crop width (pixels)',fontsize=8.5); f.supylabel('Crop height (pixels)',fontsize=8.5); plt.tight_layout(); save(3)
if want(4):
    z=data(); K9=np.ones((9,9),np.uint8); ch=[i for i in range(1300)]; g=np.random.default_rng(12); pick=[]
    def parts(a): m=cv2.dilate(mask(a),K9); gg=cv2.GaussianBlur(a.max(2),(5,5),0); o=cv2.morphologyEx(((gg>40)&(m==0)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); return m,o
    for c in range(4):
        for i in g.permutation(np.where(z['y']==c)[0]):
            m,o=parts(z['I'][i,0])
            if .02<o.mean()<.12: pick.append(i); break
    f,ax=plt.subplots(3,4,figsize=(6.6,4.9)); T=['As distributed','Kernel isolated','Neighbours only']
    for k,i in enumerate(pick):
        a=z['I'][i,0]; m,o=parts(a)
        for r,im in enumerate((a,a*m[...,None],a*o[...,None])): q=ax[r,k]; q.imshow(rgb(im)); q.set_xticks([]); q.set_yticks([]); q.spines[:].set_visible(False)
        ax[0,k].set_title(CL[k],loc='center',fontsize=8.5)
        for r in range(3): ax[r,0].set_ylabel(T[r],fontsize=8)
    plt.subplots_adjust(wspace=.04,hspace=.05); save(4)
if want(5):
    c=J('context'); r=J('robust'); L=[('Kernel on pure black',c['Kernel on pure black']['acc'],G),('Whole crop',r['None (reference)']['MobileNetV3-L']['retrain'],G),('Outline of the kernel only',r['Silhouette only']['MobileNetV3-L']['retrain'],OR),('Kernel removed, surroundings kept',r['Kernel removed, surroundings kept']['MobileNetV3-L']['retrain'],OR),('Neighbours only, where visible',c['Neighbours only']['acc_with_neigh'],OR),('Background level only',c['Background level only']['acc'],OR),('Crop size only',c['Crop size only']['acc'],OR),('Neighbours only, all kernels',c['Neighbours only']['acc'],OR)][::-1]
    f,a=plt.subplots(figsize=(6.4,3.1)); a.barh(range(8),[100*x[1] for x in L],color=[x[2] for x in L],height=.62); a.set_yticks(range(8),[x[0] for x in L]); a.axvline(400/13,color=INK,lw=.9,ls='--'); a.text(400/13+.8,7.62,'largest class: 30.8%',fontsize=7.5,color=INK,va='bottom')
    for i,x in enumerate(L): a.text(100*x[1]+.8,i,f'{100*x[1]:.1f}',va='center',fontsize=8)
    a.set(xlim=(0,108),xlabel='Accuracy after training on this input (%)'); a.tick_params(axis='y',length=0); a.legend([plt.Rectangle((0,0),1,1,color=G),plt.Rectangle((0,0),1,1,color=OR)],['kernel visible','kernel texture not visible'],loc='upper center',bbox_to_anchor=(.4,-.17),ncol=2,fontsize=8); save(5)
if want(6):
    r=J('results'); o=['Handcrafted + random forest','Handcrafted + SVM','Swin-T','ResNet-50','EfficientNet-B0','EfficientNetV2-B0','MobileNetV3-L','Uniform blend','SymFuse (proposed)']; f,a=plt.subplots(figsize=(6.4,2.9))
    for i,k in enumerate(o): m=np.mean([x['acc'] for x in r['main'][k]])*100; l,h=np.array(r['tests'][k]['ci'])*100; c=B if k.startswith('Sym') else GR; a.plot([l,h],[i,i],color=c,lw=2); a.plot(m,i,'o',color=c,ms=7,mec='white',mew=1); a.text(100.05,i,f'{m:.2f}',va='center',fontsize=8)
    a.set_yticks(range(len(o)),o); a.set(xlim=(97.2,100.02),xlabel='Accuracy, mean of three repeats, with 95% bootstrap interval (%)'); a.grid(axis='x'); a.tick_params(axis='y',length=0); save(6)
if want(7):
    r=J('results')['main']['SymFuse (proposed)']; A=np.mean([x['cm'] for x in r],0); L_=np.array(J('llm')['cm']); f,ax=plt.subplots(1,2,figsize=(6.7,3.0))
    for a,M,t,fm in ((ax[0],A,'SymFuse, 1,300 kernels','{:.1f}'),(ax[1],L_,'LLM reader, 160 kernels','{:.0f}')):
        q=M/M.sum(1,keepdims=True); a.imshow(q,cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b',['#ffffff','#cfe1f7','#2a78d6']),vmin=0,vmax=1)
        for i in range(4):
            for j in range(4): a.text(j,i,fm.format(M[i,j]) if M[i,j] else '0',ha='center',va='center',fontsize=8.5,color='white' if q[i,j]>.6 else '#0b0b0b')
        s=['Healthy','Discol.','Broken','Foreign']; a.set_xticks(range(4),s); a.set_yticks(range(4),s); a.set(xlabel='Predicted class',title=t); a.tick_params(length=0); a.spines[:].set_visible(False)
    ax[0].set_ylabel('True class'); plt.tight_layout(); save(7)
if want(8):
    y=np.load(O+'img.npz')['y']; P=np.load(O+'pred.npz'); f,a=plt.subplots(figsize=(4.6,3.3)); ed=[0,.7,.9,.97,1.0001]
    for k,c,n in (('Uniform blend',GR,'Uniform blend'),('SymFuse (proposed)',B,'SymFuse')):
        p=P[k].reshape(-1,4); t=np.tile(y,3); q=p.max(1); h=p.argmax(1)==t; b=np.digitize(q,ed)-1; X=[q[b==i].mean() for i in range(4)]; Y=[h[b==i].mean() for i in range(4)]; a.plot(X,Y,'o-',color=c,ms=6.5,lw=1.8,mec='white',label=n)
        for x,yy,i in zip(X,Y,range(4)): a.annotate(f'n={(b==i).sum()//3}',(x,yy),xytext=(9 if i==3 else 7,-22 if i==3 else -13),textcoords='offset points',fontsize=7,color=INK,ha='right' if i==3 else 'left') if c==B else None
    a.plot([.4,1],[.4,1],color=INK,lw=.8,ls='--'); a.set(xlim=(.45,1.02),ylim=(.45,1.04),xlabel='Mean predicted probability',ylabel='Observed accuracy'); a.grid(True); a.legend(loc='lower right'); save(8)
if want(9):
    r=J('robust'); K=['None (reference)','Random rotation','Brighter, x1.4','Darker, x0.6','Warm light','Cool light','JPEG, quality 15','Gaussian noise, sd 25','Grey scale','Gaussian blur, sd 3 px'][::-1]; f,ax=plt.subplots(1,2,figsize=(6.8,3.2),sharey=True)
    for a,b in zip(ax,('MobileNetV3-L','EfficientNet-B0')):
        for i,k in enumerate(K): u,v=100*r[k][b]['shift'],100*r[k][b]['retrain']; a.plot([u,v],[i,i],color='#d6d4cd',lw=2,zorder=1); a.scatter(v,i,color=G,s=38,zorder=2,ec='white',lw=.8); a.scatter(u,i,color=OR,s=38,zorder=3,ec='white',lw=.8)
        a.set(title=b,xlabel='Accuracy (%)',xlim=(52,102)); a.grid(axis='x'); a.set_yticks(range(len(K)),[k.replace(' x',' ×') for k in K]); a.tick_params(axis='y',length=0)
    f.legend([plt.Line2D([],[],marker='o',ls='',color=OR,ms=6),plt.Line2D([],[],marker='o',ls='',color=G,ms=6)],['head trained on clean images','head trained on changed images'],loc='lower center',ncol=2,bbox_to_anchor=(.58,-.07)); plt.tight_layout(); save(9)
if want(10):
    z=data(); q=np.load(O+'occ.npz'); H,s=q['H'],q['sel']; f,ax=plt.subplots(2,8,figsize=(6.9,1.95)); n=0
    for c in range(4):
        w=[j for j in range(48) if z['y'][s[j]]==c]; w=sorted(w,key=lambda j:-H[j,0].max())[1:3]
        for j in w:
            im=rgb(z['I'][s[j],0]); h=np.maximum(H[j,0],0); h=cv2.resize(h/(h.max()+1e-9),(224,224),interpolation=cv2.INTER_CUBIC); ax[0,n].imshow(im); ax[1,n].imshow(im); ax[1,n].imshow(np.clip(h,0,1),cmap='inferno',alpha=.6*np.clip(h*1.6,0,1)); ax[0,n].set_title(CL[c] if n%2==0 else '',fontsize=7.5,loc='left',pad=3); n+=1
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
    plt.subplots_adjust(wspace=.04,hspace=.04); save(10)
if want(11):
    c=J('results')['conf']; al=['0.01','0.02','0.05','0.1']; f,ax=plt.subplots(1,2,figsize=(6.8,3.0))
    for k in range(4): ax[0].plot([100*(1-float(x)) for x in al],[100*c[x]['class'][1+k] for x in al],'o-',color=CC[k],ms=6,lw=1.6,mec='white',label=CL[k])
    ax[0].plot([90,99],[90,99],color=INK,lw=.8,ls='--'); ax[0].set(xlabel='Target coverage (%)',ylabel='Observed coverage (%)',title='Class-conditional sets'); ax[0].legend(fontsize=7.5); ax[0].grid(True)
    x=np.arange(4); ax[1].bar(x-.2,[100*(1-c[q]['class'][5]) for q in al],.36,color=B,label='class-conditional'); ax[1].bar(x+.2,[100*(1-c[q]['overall'][5]) for q in al],.36,color=GR,label='one threshold')
    for i,q in enumerate(al): ax[1].text(i-.2,100*(1-c[q]['class'][5])+.15,f"{100*(1-c[q]['class'][5]):.1f}",ha='center',fontsize=7.5); ax[1].text(i+.2,100*(1-c[q]['overall'][5])+.15,f"{100*(1-c[q]['overall'][5]):.1f}",ha='center',fontsize=7.5)
    ax[1].set_xticks(x,['99','98','95','90']); ax[1].set(xlabel='Target coverage (%)',ylabel='Kernels sent to an inspector (%)',title='Referral rate'); ax[1].legend(fontsize=7.5); ax[1].grid(axis='y'); plt.tight_layout(); save(11)
if want(12):
    D=pd.DataFrame(J('gen')); M=D.groupby(['k','method']).bal.agg(['mean','sem']); f,ax=plt.subplots(1,2,figsize=(6.8,3.1)); K=[3,5,10,20,50]; mt=['No augmentation','Gaussian noise','SMOTE','Class Gaussian','Diffusion model']; co=[INK,GR,'#eda100',G,B]
    for m,c in zip(mt,co): ax[0].plot(range(5),[100*M.loc[(k,m),'mean'] for k in K],'o-',color=c,lw=1.7,ms=5.5,mec='white',label=m)
    ax[0].set_xticks(range(5),K); ax[0].set(xlabel='Labelled kernels per class',ylabel='Balanced accuracy (%)',title='Accuracy'); ax[0].grid(True); ax[0].legend(fontsize=7.5)
    W=D.pivot_table(index=['k','rep'],columns='method',values='bal')
    for m,c,d in zip(mt[1:],co[1:],(-.18,-.06,.06,.18)):
        e=(W[m]-W[mt[0]])*100; q=e.groupby('k').agg(['mean','std','count']); h=2.045*q['std']/np.sqrt(q['count']); ax[1].errorbar(np.arange(5)+d,q['mean'],h,fmt='o',color=c,ms=5,lw=1.4,mec='white')
    ax[1].axhline(0,color=INK,lw=.8,ls='--'); ax[1].set_xticks(range(5),K); ax[1].set(xlabel='Labelled kernels per class',ylabel='Gain over no augmentation (points)',title='Paired gain, 95% interval'); ax[1].grid(axis='y'); plt.tight_layout(); save(12)
if want(13):
    z=data(); q=np.load(O+'pix.npz'); f,ax=plt.subplots(4,12,figsize=(6.9,2.75)); g=np.random.default_rng(3)
    for c in range(4):
        r=g.choice(np.where(z['y'][q['a']]==c)[0],6,replace=False); s=g.choice(np.where(q['gy']==c)[0],6,replace=False)
        for k in range(6): ax[c,k].imshow(rgb(cv2.resize(z['I'][q['a'][r[k]],0],(32,32),interpolation=cv2.INTER_AREA))); ax[c,6+k].imshow(rgb(q['G'][s[k]]))
        ax[c,0].set_ylabel(CL[c].replace(' ','\n'),fontsize=7.5)
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
    ax[0,0].set_title('Real images at 32 pixels',loc='left',fontsize=8.5); ax[0,6].set_title('Generated by the diffusion model',loc='left',fontsize=8.5); plt.subplots_adjust(wspace=.05,hspace=.05)
    for r in range(4): p=ax[r,6].get_position()
    for r in range(4):
        for k in range(6,12): p=ax[r,k].get_position(); ax[r,k].set_position([p.x0+.012,p.y0,p.width,p.height])
    save(13)
if want(14):
    l=J('lots'); L=['99% sound','98% sound','95% sound','90% sound','70% sound']; f,ax=plt.subplots(1,3,figsize=(6.9,3.0),sharey=True); co=[G,'#d6d4cd',OR]
    for a,N in zip(ax,(100,400,1000)):
        b=np.zeros(5)
        for j,c in ((0,co[0]),(2,co[1]),(1,co[2])):
            v=np.array([100*l[f'SymFuse|{q}|{N}']['decision']['count'][j] for q in L]); a.barh(range(5),v,left=b,color=c,height=.62,ec='white',lw=1)
            for i in range(5):
                if v[i]>=12: a.text(b[i]+v[i]/2,i,f'{v[i]:.0f}',ha='center',va='center',fontsize=7.5,color='white' if j!=2 else '#0b0b0b')
            b+=v
        a.set(title=f'{N} kernels',xlim=(0,100),xlabel='Share of lots (%)'); a.set_yticks(range(5),[q.replace(' sound','') for q in L]); a.invert_yaxis() if a is ax[0] else None; a.tick_params(axis='y',length=0)
    ax[0].set_ylabel('True share of sound kernels'); f.legend([plt.Rectangle((0,0),1,1,color=c) for c in co],['accept','sample more','reject'],loc='lower center',ncol=3,bbox_to_anchor=(.55,-.07)); plt.tight_layout(); save(14)
if want(15):
    l=J('llm'); r=l['vs']; rows=[('LLM reader, all 160',l['acc'],l['ci']),('SymFuse, same kernels',np.mean([x['acc'] for x in r['SymFuse (proposed)']]),None),('MobileNetV3-L head, same kernels',np.mean([x['acc'] for x in r['MobileNetV3-L']]),None),('Handcrafted + SVM, same kernels',np.mean([x['acc'] for x in r['Handcrafted + SVM']]),None),('MobileNetV3-L head, 7 kernels per class',l['seven']['mean'],[l['seven']['lo'],l['seven']['hi']])][::-1]
    f,a=plt.subplots(figsize=(6.3,2.3))
    for i,(n,m,c) in enumerate(rows):
        k=G if 'LLM' in n else B
        if c: a.plot([100*c[0],100*c[1]],[i,i],color=k,lw=2)
        a.plot(100*m,i,'o',color=k,ms=7,mec='white'); a.text(100.4,i,f'{100*m:.1f}',va='center',fontsize=8)
    a.set_yticks(range(5),[x[0] for x in rows]); a.set(xlim=(90,100.2),xlabel='Accuracy on the blind-test kernels (%)'); a.grid(axis='x'); a.tick_params(axis='y',length=0); save(15)
if want(16):
    z=data(); l=J('llm'); P=np.load(O+'pred.npz')['SymFuse (proposed)']; w=(P.argmax(2)!=z['y']).sum(0); e=[(list(z['name']).index(x['kernel']),x['truth'],x['pred'],'LLM') for x in l['err']]; sf=[i for i in np.argsort(-w,kind='stable') if w[i]==3][:12]; m='HDBF'; e+=[(i,m[z['y'][i]],m[np.bincount(P[:,i].argmax(1)).argmax()],'SF') for i in sf]; fn=dict(H='healthy',D='discoloured',B='broken',F='foreign'); c=4; n=len(e); R=int(np.ceil(n/c)); f,ax=plt.subplots(R,c,figsize=(6.9,1.28*R)); 
    for a in ax.ravel(): a.axis('off')
    for a,(i,t,p,s) in zip(ax.ravel(),e): a.imshow(np.hstack([rgb(z['I'][i,0]),rgb(z['I'][i,1])])); a.set_title(f"{'L' if s=='LLM' else 'S'}: {fn[t]} → {fn[p]}",fontsize=7,fontweight='normal',loc='left',pad=2,color='#0b0b0b')
    plt.subplots_adjust(wspace=.05,hspace=.22); save(16); json.dump(dict(all3=int((w==3).sum()),any=int((w>0).sum()),shown=[[str(z['name'][i]),t,p,s] for i,t,p,s in e]),open(O+'errors.json','w'))
if want(17):
    r=J('reports')['detect']; K=['Changed digit','Class names swapped','Decision changed','Interval left out','Unsupported claim, listed term','Unsupported claim, other wording'][::-1]; f,a=plt.subplots(figsize=(6.2,2.7)); q=np.arange(6)
    for d,n,c in ((.18,'Full verifier',B),(-.18,'Number check only',GR)):
        v=[100*r[f'{k}|{n}'] for k in K]; a.barh(q+d,v,.33,color=c,label=n.lower()); [a.text(x+1,i+d,f'{x:.0f}',va='center',fontsize=7.5) for i,x in enumerate(v)]
    a.set_yticks(q,K); a.set(xlim=(0,108),xlabel='Altered reports detected (%)'); a.tick_params(axis='y',length=0); a.legend(loc='upper center',bbox_to_anchor=(.4,-.2),ncol=2); save(17)
if want(18):
    r=J('ft'); f,ax=plt.subplots(1,2,figsize=(6.5,2.7))
    for m,c,n in (('finetune',B,'fine-tuned from ImageNet'),('scratch',GR,'random initial weights')):
        D=pd.DataFrame(r[m]['log']); E=range(1,6)
        for a,k,s in ((ax[0],'loss',1),(ax[1],'acc',100)):
            for q in range(5): a.plot(E,D[D.fold==q][k]*s,color=c,lw=.7,alpha=.35)
            a.plot(E,D.groupby('epoch')[k].mean()*s,'o-',color=c,lw=2,ms=5,mec='white',label=n)
    ax[0].set(xlabel='Epoch',ylabel='Training loss'); ax[1].set(xlabel='Epoch',ylabel='Accuracy on held-out kernels (%)'); ax[1].legend(fontsize=7.5,loc='lower right'); [a.grid(True) for a in ax]; [a.set_xticks(range(1,6)) for a in ax]; plt.tight_layout(); save(18)
if want(19):
    p=J('plan')['curve']; f,ax=plt.subplots(1,2,figsize=(6.6,2.9),sharey=True); co=['#b7d3f5','#7fb0ec',B,'#123f78']
    for a,t in zip(ax,('0.95','0.98')):
        for N,c in zip((100,400,1000,2500),co): q=p[f'{t}|{N}']; a.plot(100*np.array(q['x']),100*np.array(q['y']),color=c,lw=2,label=f'{N:,} kernels')
        a.axvline(100*float(t),color=INK,lw=.9,ls='--'); a.set(title=f'Limit {100*float(t):.0f}%',xlabel='True share of sound kernels (%)'); a.grid(True)
    ax[0].set_ylabel('Probability of acceptance (%)'); ax[0].legend(fontsize=7.5,loc='upper left'); plt.tight_layout(); save(19)
if want(20):
    im=cv2.imread(O+'llm5.jpg'); f,a=plt.subplots(figsize=(6.9,6.9*im.shape[0]/im.shape[1])); a.imshow(im[...,::-1]); a.axis('off'); plt.subplots_adjust(0,0,1,1); save(20)
if want(21):
    s=J('shift'); f,ax=plt.subplots(1,2,figsize=(6.7,2.7),gridspec_kw=dict(width_ratios=[1,1.45])); a=ax[0]; x=np.arange(2); u=[100*s[k]['mixed'] for k in ('first','second')]; v=[100*s[k]['absent'] for k in ('first','second')]
    a.bar(x-.19,u,.35,color=B,label='both groups in training'); a.bar(x+.19,v,.35,color=OR,label='tested group absent'); [a.text(i-.19,h+1,f'{h:.0f}',ha='center',fontsize=8) for i,h in enumerate(u)]; [a.text(i+.19,h+1,f'{h:.0f}',ha='center',fontsize=8) for i,h in enumerate(v)]
    a.set_xticks(x,['first group','second group']); a.set(ylim=(0,108),ylabel='Recall (%)',title='Discoloured kernels'); a.legend(fontsize=7.5,loc='upper center',bbox_to_anchor=(.5,-.12))
    a=ax[1]; x=np.arange(4); u=[100*s['novel'][str(k)]['flag']['0.02'][0] for k in range(4)]; v=[100*s['novel'][str(k)]['flag']['0.05'][0] for k in range(4)]; a.bar(x-.19,u,.35,color='#7fb0ec',label='target coverage 98%'); a.bar(x+.19,v,.35,color=B,label='target coverage 95%'); [a.text(i-.19,h+1,f'{h:.0f}',ha='center',fontsize=8) for i,h in enumerate(u)]; [a.text(i+.19,h+1,f'{h:.0f}',ha='center',fontsize=8) for i,h in enumerate(v)]
    a.set_xticks(x,['Healthy','Discol.','Broken','Foreign']); a.set(ylim=(0,108),ylabel='Referred to an inspector (%)',title='Objects of a class absent from training'); a.legend(fontsize=7.5,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2); plt.tight_layout(); save(21)

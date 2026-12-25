import json,re,sys,numpy as np,pandas as pd,os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O=os.path.join(ROOT,'out',''); J_=lambda n:json.load(open(O+n+'.json'))
R=J_('results'); M=R['main']; CTX=J_('context'); RB=J_('robust'); LLM=J_('llm'); LOT=J_('lots'); REP=J_('reports'); FT=J_('ft') if os.path.exists(O+'ft.json') else None
z=np.load(O+'img.npz'); y=z['y']; names=z['name']; ok=(np.load(O+'pred.npz')['SymFuse (proposed)'].argmax(2)==y).mean(0); g2=np.array(['discolored_1' in x for x in names]); ERR2=1-ok[g2].mean(); V=z['H'].mean(1)[:,13]; BR2=(V[g2]>140).mean(); assert (V[y==0]>140).all() and not (V[(y==1)&~g2]>140).any() and ok[(y==1)&~g2].all()
for q in (100,400,1000):
    assert all(LOT[f'SymFuse|{s} sound|{q}']['decision']['count'][1]==0 for s in ('99%','98%')) and all(LOT[f'SymFuse|{s} sound|{q}']['decision']['count'][0]==0 for s in ('90%','70%'))
pc=lambda x,d=1:f'{100*x:.{d}f}%'; f4=lambda x:f'{x:.4f}'; f3=lambda x:f'{x:.3f}'; p1=lambda x,d=1:f'{100*x:.{d}f}'; ma=lambda k,m:float(np.mean([x[m] for x in M[k]])); mn=lambda s:s.replace('-','−')
RBK=['Random rotation','Darker, x0.6','Brighter, x1.4','Warm light','Cool light','Grey scale','Gaussian blur, sd 3 px','Gaussian noise, sd 25','JPEG, quality 15']
NB=['ResNet-50','MobileNetV3-L','EfficientNet-B0','EfficientNetV2-B0','Swin-T']; CL=['Healthy','Discoloured','Broken','Foreign matter']
def table(cap,head,rows,al=None):
    al=al or ['l']+['c']*(len(head)-1); s={'l':':---','c':':---:'}
    return f"::: {{custom-style=\"TableCap\"}}\n{cap}\n:::\n\n|"+'|'.join(head)+'|\n|'+'|'.join(s[a] for a in al)+'|\n'+'\n'.join('|'+'|'.join(str(c) for c in r)+'|' for r in rows)+'\n'
fig=lambda n,c,w=6.3:f"![](fig/Fig{n}.png){{width={w}in}}\n\n::: {{custom-style=\"FigCap\"}}\n**Fig. {n}** {c}\n:::\n"
eq=[0]
def E(t): eq[0]+=1; return f"::: {{custom-style=\"Eq\"}}\nQTABQ${t}$QTABQ({eq[0]})\n:::\n"
def algo(n,title,lines): return "::: {custom-style=\"TableCap\"}\n**Algorithm "+str(n)+"** "+title+"\n:::\n\n| Step | Operation |\n|:--|:---------------|\n"+'\n'.join(f'|{i+1}|{t}|' for i,t in enumerate(lines))+'\n'
B=lambda s:f'**{s}**'
class T: pass
T.lit=table('**Table 1** Published results for visible quality of maize kernels. Images, classes and data splits differ, so the scores are not comparable with one another',['Study','Method','Material','Reported score'],[
 ['Nagar et al. [[c:nagar]]','GAN, active learning, CNN','17,802 images, 4 classes','Accuracy up to 91.6%'],['Lu et al. [[c:lu]]','Modified ShuffleNetV2','17,801 images, 4 classes','Accuracy 96.28%'],['Alkanan and Gulzar [[c:alkanan]]','Extended MobileNetV2','21,662 images, 4 classes','Accuracy about 96%'],['Song et al. [[c:song]]','Improved Inception-ResNet','Kernels of different quality','Accuracy 96.03%, F1 96.15%'],['Fan et al. [[c:grainset]]','Fine-grained CNN','About 19,000 maize kernels','Accuracy 97.9%, macro F1 94.1%'],['Erukude et al. [[c:cornvit]]','Three-stage transformer','7,265 kernels for purity','Embryo orientation 91.12%'],['Cömert et al. [[c:slotmaize]]','CNN, slot attention, GRU, LSTM','Two public maize datasets','Accuracy 96.97% and 92.30%'],['Prajapathi [[c:prajapathi]]','Frozen MobileNetV2','2,000 images, 3 kernel classes','Accuracy 96.8% and 96.9%']],['l','l','l','l'])
S=z['S'].reshape(1300,2,2); med=[np.median(S[y==c].reshape(-1,2),0) for c in range(4)]
T.data=table('**Table 2** Composition of the data',['Class','Objects','Views','Share','Median crop (pixels)','With neighbour'],[[CL[c],int((y==c).sum()),2*int((y==c).sum()),pc((y==c).mean()),f'{med[c][1]:.0f} × {med[c][0]:.0f}',pc(CTX['has'][c],0)] for c in range(4)]+[['Total','1,300','2,600','100%','','']])
T.sym=table('**Table 3** Main symbols',['Symbol','Meaning'],[['$x_{iv}$','View $v$ of object $i$'],['$y_i$, $C$','Class of object $i$; number of classes (4)'],['$\\phi_m$, $M$, $d_m$','Image encoder; number of encoders (5); length of its feature vector'],['$z_i^{(m)}$','Order-free fusion of both views for encoder $m$'],['$p_c^{(m)}$, $p_c$','Class probability of head $m$; blended class probability'],['$\\alpha_m$, $\\kappa$','Blend weight; strength of the pull towards equal weights'],['$\\hat q_c$, $\\Gamma(x)$','Conformal threshold of class $c$; prediction set'],['$N$, $n_c$','Objects in a lot sample; objects counted in class $c$'],['$\\theta$, $\\tau$','Visual sound share; decision limit'],['$K_{cj}$, $\\pi_c$','Confusion probability; true share of class $c$'],['$u_t$, $\\bar\\alpha_t$, $\\epsilon_\\omega$','Noisy feature vector; noise schedule; noise prediction network']],['l','l'])
yr={'ResNet-50':'2,048','MobileNetV3-L':'1,280','EfficientNet-B0':'1,280','EfficientNetV2-B0':'1,280','Swin-T':'768'}
T.enc=table('**Table 4** Image encoders. Time per view was measured on two processor cores',['Encoder','Type','Parameters (million)','Feature length','Time per view (ms)'],[[b,'Transformer' if b=='Swin-T' else 'Convolutional',f"{R['cost'][b]['par']/1e6:.1f}",yr[b],f"{R['cost'][b]['ms']:.0f}"] for b in NB])
x=lambda n,s,a,r:[n,s,p1(a),*[p1(q,0) for q in r]]
T.ctx=table('**Table 5** Shortcut audit: accuracy and recall per class (%) of classifiers trained on altered inputs',['Input','Kernel surface visible','Accuracy','Healthy','Discol.','Broken','Foreign'],[x('Crop size only','no',CTX['Crop size only']['acc'],CTX['Crop size only']['rec']),x('Background level only','no',CTX['Background level only']['acc'],CTX['Background level only']['rec']),x('Neighbours only','no',CTX['Neighbours only']['acc'],CTX['Neighbours only']['rec'])]+[x(n,s,RB[k]['MobileNetV3-L']['retrain'],RB[k]['MobileNetV3-L']['retrain_rec']) for n,s,k in (('Kernel removed, rest kept','no','Kernel removed, surroundings kept'),('Outline only','no','Silhouette only'),('Neighbours removed','yes','Neighbours removed'))]+[x('Kernel on pure black','yes',CTX['Kernel on pure black']['acc'],CTX['Kernel on pure black']['rec']),x('Crop as distributed','yes',ma('MobileNetV3-L','acc'),np.mean([q['rec'] for q in M['MobileNetV3-L']],0))])
T.leak=table('**Table 6** View-level accuracy (%) with random folds over images and with folds over kernels, mean of three repetitions',['Encoder','Classifier','Folds over images','Folds over kernels','Difference (points)'],[[b,m,p1(u,2),p1(v,2),mn(f'{100*(u-v):+.2f}')] for b in R['leak'] for m in ('linear','1-NN') for u,v in [(np.mean(R['leak'][b][m+'|image']),np.mean(R['leak'][b][m+'|kernel']))]],['l','l','c','c','c'])
od=['Handcrafted + random forest','Handcrafted + SVM']+NB+['Uniform blend','SymFuse (proposed)']
T.main=table('**Table 7** Results of repeated five-fold cross-validation at kernel level (mean of three repetitions; 1,300 objects). NLL: negative log-likelihood. ECE: expected calibration error. Bold: best value',['Method','Accuracy (%)','Macro F1','Kappa','AUC','NLL','ECE'],[[k if 'Sym' not in k else B(k)]+[(B if v==best else str)(v) for v,best in zip([p1(ma(k,'acc'),2)]+[f4(ma(k,m)) for m in ('f1','kappa','auc','nll','ece')],[max(p1(ma(q,'acc'),2) for q in od)]+[max(f4(ma(q,m)) for q in od) for m in ('f1','kappa','auc')]+[min(f4(ma(q,m)) for q in od) for m in ('nll','ece')])] for k in od])
o2=[k for k in od if 'Sym' not in k]; ps=np.array([R['tests'][k]['p'] for k in o2]); idx=np.argsort(ps); ad=np.empty(8); c_=0
for r_,i_ in enumerate(idx): c_=max(c_,min(1,(8-r_)*ps[i_])); ad[i_]=c_
assert (ad<.05).sum()==1 and o2[int(ad.argmin())]=='Handcrafted + random forest'
T.tests=table('**Table 8** Accuracy of SymFuse minus accuracy of each other method (percentage points), paired bootstrap over objects',['Compared with','Difference','95% interval','*p*','Holm-adjusted *p*'],[[k,mn(f"{100*R['tests'][k]['diff']:+.2f}"),mn(f"{100*R['tests'][k]['lo']:+.2f} to {100*R['tests'][k]['hi']:+.2f}"),'<0.001' if R['tests'][k]['p']<.001 else f3(R['tests'][k]['p']),f3(a)] for k,a in zip(o2,ad)])
A=lambda k,m:np.mean([q[m] for q in M[k]],0)
def f1c(k): c=A(k,'cm'); return 2*np.diag(c)/(c.sum(0)+c.sum(1))
T.cls=table('**Table 9** Precision, recall and F1 score per class (%) of SymFuse and of the best single encoder',['Class','Objects','SymFuse precision','SymFuse recall','SymFuse F1','MobileNetV3-L precision','MobileNetV3-L recall','MobileNetV3-L F1'],[[CL[c],int((y==c).sum())]+[p1(q) for k in ('SymFuse (proposed)','MobileNetV3-L') for q in (A(k,'prec')[c],A(k,'rec')[c],f1c(k)[c])] for c in range(4)])
vk=['Front view only','Back view only','Late fusion of view scores','Mean of view features','Mean and difference (proposed)']; va=lambda b,k:np.mean([q['acc'] for q in R['views'][b][k]])
T.views=table('**Table 10** Accuracy (%) with one view and with four ways of using the views. Bold: best value of the encoder',['Encoder','Front view','Back view','Mean of scores','Mean of features','Mean and difference'],[[b]+[(B if va(b,k)==max(va(b,q) for q in vk) else str)(p1(va(b,k),2)) for k in vk] for b in NB])
w=np.array(R['weights']); T.loo=table('**Table 11** Equal blend after removal of one encoder, and fitted SymFuse weights (mean and standard deviation over 15 fits)',['Encoder','Accuracy without it (%)','Change (points)','Fitted weight'],[[b,p1(np.mean([q['acc'] for q in R['loo'][b]]),2),mn(f"{100*(np.mean([q['acc'] for q in R['loo'][b]])-ma('Uniform blend','acc')):+.2f}"),f'{w[:,i].mean():.2f} ± {w[:,i].std():.2f}'] for i,b in enumerate(NB)])
T.rob=table('**Table 12** Accuracy (%) under changes of the images. "Clean": head trained on clean images. "Same": head trained on images with the same change',['Change','MobileNetV3-L, clean','MobileNetV3-L, same','EfficientNet-B0, clean','EfficientNet-B0, same'],[[k.replace(' x',' ×')]+[p1(RB[k][b][q]) for b in ('MobileNetV3-L','EfficientNet-B0') for q in ('shift','retrain')] for k in ['None (reference)']+RBK])
rows=[]
for a in ('0.01','0.02','0.05','0.1'):
    for n,k in (('per class','class'),('one','overall')): v=R['conf'][a][k]; rows.append([pc(1-float(a),0),n]+[p1(q) for q in (v[0],*v[1:5],1-v[5])]+[p1(v[6],2)])
T.conf=table('**Table 13** Conformal referral with one threshold per class or one for all classes (%). "Automatic accuracy" is the accuracy on objects that were not referred',['Target','Threshold','Coverage','Healthy','Discol.','Broken','Foreign','Referred','Automatic accuracy'],rows,['l','l']+['c']*7)
rows=[]
for mo in ('SymFuse','Random forest'):
    for s in ('99%','98%','95%','90%','70%'):
        q=LOT[f'{mo}|{s} sound|400']; rows.append([mo,s]+[mn(f"{100*q['bias'][k]:+.2f}") for k in ('count','adjusted','em')]+[f"{100*q['rmse'][k]:.2f}" for k in ('count','adjusted','em')]+[p1(q['cover'][k]) for k in ('count','adjusted')])
T.lots=table('**Table 14** Estimates of the sound share for simulated lots of 400 objects (percentage points; 1,000 lots per row). RMSE: root mean square error. Coverage refers to 95% intervals',['Classifier','True share','Bias, count','Bias, corrected','Bias, prior shift','RMSE, count','RMSE, corrected','RMSE, prior shift','Coverage, count','Coverage, corrected'],rows,['l','l']+['c']*8)
vs=LLM['vs']; mm=lambda k,q:np.mean([i[q] for i in vs[k]])
T.llm=table('**Table 15** Blind test on 160 objects (40 per class). For models, values are means of three repetitions, and the range of *p* values is given',['Reader','Labelled objects used','Accuracy (%)','Only model correct','Only LLM correct','McNemar *p*'],[['LLM (Claude Opus 5.6)','28 seen in the audit',p1(LLM['acc']),'','','']]+[[n,'1,040',p1(mm(k,'acc')),f"{mm(k,'model_only'):.1f}",f"{mm(k,'llm_only'):.1f}",' to '.join(dict.fromkeys(f'{q:.2f}' for q in (min(i['p'] for i in vs[k]),max(i['p'] for i in vs[k]))))] for n,k in (('SymFuse','SymFuse (proposed)'),('MobileNetV3-L head','MobileNetV3-L'),('Handcrafted + SVM','Handcrafted + SVM'))]+[['MobileNetV3-L head, few labels','28 (200 draws)',f"{p1(LLM['seven']['mean'])} ({p1(LLM['seven']['lo'])} to {p1(LLM['seven']['hi'])})",'','','']])
T.ver=table('**Table 16** Detection of altered lot reports (%), 72 altered reports per type',['Alteration','Example','Numbers only','Full verifier'],[[k,e]+[p1(REP['detect'][f'{k}|{q}'],0) for q in ('Number check only','Full verifier')] for k,e in (('Changed digit','776 sound → 716 sound'),('Class names swapped','17 broken → 17 discoloured'),('Decision changed','accept → reject'),('Interval left out','interval removed'),('Unsupported claim, listed term','"Vigour is high across the lot."'),('Unsupported claim, other wording','"The plants from this seed will grow well."'))],['l','l','c','c'])
T.cost=table('**Table 17** Computing time for a sample of 400 objects with two views on two processor cores',['Configuration','Parameters (million)','Feature time','Accuracy (%)','ECE'],[[b,f"{R['cost'][b]['par']/1e6:.1f}",f"{800*R['cost'][b]['ms']/1000:.0f} s",p1(ma(b,'acc'),2),f4(ma(b,'ece'))] for b in NB]+[['SymFuse, all five',f"{sum(q['par'] for q in R['cost'].values())/1e6:.1f}",f"{800*sum(q['ms'] for q in R['cost'].values())/1000:.0f} s",p1(ma('SymFuse (proposed)','acc'),2),f4(ma('SymFuse (proposed)','ece'))]])
class P: pass
exec(open('pending.py').read())
exec(open('refs.py').read())
def ev(s): return re.sub(r'«(.*?)»',lambda m:str(eval(m[1],globals())),s,flags=re.S)
BODY=ev(open('body1.md').read())+'\n'+ev(open('body2.md').read())+'\n'+ev(open('body3.md').read()); APP=ev(open('app.md').read()); DECL=open('decl.md').read()
num={}
def cite(m):
    for k in m[1].split(','): assert k in REF,k; num.setdefault(k,len(num)+1)
    return '\\['+', '.join(map(str,sorted(num[k] for k in m[1].split(','))))+'\\]'
full=re.sub(r'\[\[c:([^\]]+)\]\]',cite,BODY+'\nQSPLITQ\n'+APP); assert not set(REF)-set(num),set(REF)-set(num)
# renumber figures and tables by first mention
for kind,pat in (('Fig','(?:Fig\\.|Figure) '),('Table','Tables? ')):
    o=[]; [o.append(q) for q in re.findall(pat+r'(\d+)',full) if q not in o]; mp={q:str(i+1) for i,q in enumerate(o)}; print(kind,mp)
    full=re.sub('('+pat+r')(\d+)',lambda m:m[1]+mp[m[2]],full)
    if kind=='Fig': fs=sorted(int(mp[q]) for q in ('2','4','10','13','16','20')); DECL=DECL.replace('QFIGSQ','Figs. '+', '.join(map(str,fs[:-1]))+f' and {fs[-1]}')
    if kind=='Fig': json.dump(mp,open('figmap.json','w'))
BODY,APP=full.split('QSPLITQ')
TITLE='KernelSage: shortcut-audited deep learning and generative AI for visual quality prediction of maize seed'
ABS=ev(open('abs.md').read()).strip(); print('abstract words',len(ABS.split()))
HEAD=f"""::: {{custom-style="Title"}}
{TITLE}
:::

::: {{custom-style="Author"}}
Santosh Kumar Jankatti^1,\\*^, QHLQ[co-author names]QEHLQ
:::

::: {{custom-style="Affil"}}
^1^ Department of Computer Science and Technology, School of Engineering, Dayananda Sagar University, Bengaluru, India

QHLQ[affiliations of co-authors]QEHLQ

^\\*^ Corresponding author: sjankatti@gmail.com. ORCID: 0000-0003-3295-6413
:::

::: {{custom-style="AbsHead"}}
Abstract
:::

{ABS}

**Keywords** Maize kernels · Seed quality · Deep learning · Shortcut learning · Diffusion models · Multimodal large language models · Conformal prediction
"""
refs="\n# References {-}\n\n::: {custom-style=\"Refs\"}\n"+'\n\n'.join(f'{i}\\. {REF[k]}' for k,i in sorted(num.items(),key=lambda q:q[1]))+"\n:::\n"
open('ms.md','w').write(HEAD+'\n'+BODY+DECL+refs+APP); print('words',len((BODY+APP).split()),'refs',len(num),'eqs',eq[0])

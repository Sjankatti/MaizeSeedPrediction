# lot records -> LLM reports -> rule-based verifier with injected errors
import sys,json,re,numpy as np
O=sys.argv[1]; MODE=sys.argv[2]; CL=['sound','discoloured','broken','foreign matter']
if MODE=='make':
    sys.path.insert(0,'code'); from scipy.stats import beta
    y=np.load(O+'/img.npz')['y']; p=np.load(O+'/pred.npz')['SymFuse (proposed)'][0]; h=p.argmax(1); g=np.random.default_rng(2026); R=[]
    for i in range(12):
        s=[.99,.985,.975,.96,.95,.94,.92,.9,.85,.8,.97,.7][i]; r=g.dirichlet([3,2,1])*(1-s); N=int(g.choice([200,400,600,800])); t=g.choice(4,N,p=np.r_[s,r]); k=np.array([g.choice(np.where(y==c)[0]) for c in t]); c=np.bincount(h[k],minlength=4); a=c[0]; lo=beta.ppf(.025,a,N-a+1); hi=beta.ppf(.975,a+1,N-a) if a<N else 1; ref=int((p[k].max(1)<.9).sum())
        R.append(dict(lot=f'L{i+1:02d}',kernels=N,counts=dict(zip(CL,map(int,c))),percent={q:round(100*v/N,1) for q,v in zip(CL,c)},sound_interval=[round(100*lo,1),round(100*hi,1)],referred=ref,limit=95.0,decision='accept' if lo>=.95 else 'reject' if hi<.95 else 'sample more'))
    json.dump(R,open(O+'/lot_records.json','w'),indent=1); [print(json.dumps(x)) for x in R]; sys.exit()
REC={r['lot']:r for r in json.load(open(O+'/lot_records.json'))}; REP=json.load(open(O+'/lot_reports.json'))
LEX=r'germinat|vigou?r|viab|moisture|toxin|variety|genetic|emerge|disease|yield|storage'
DEC={'accept':r'\baccept','reject':r'\breject','sample more':r'\bsample more|\bfurther sampl|\bmore kernels'}
SYN={'sound':r'sound','discoloured':r'discolou?red','broken':r'broken','foreign matter':r'foreign'}
def verify(txt,r,rules='NBDSR'):
    e=[]; nums=[r['kernels'],*r['counts'].values(),*r['percent'].values(),*r['sound_interval'],r['referred'],r['limit']]; body=txt.replace(r['lot'],'')
    if 'N' in rules:
        for m in re.findall(r'(?<![\w.])\d[\d,]*\.?\d*',body):
            v=float(m.replace(',','').rstrip('.')); 
            if not any(abs(v-q)<1e-6 for q in nums): e.append(('number',m))
    if 'B' in rules:
        for c,pat in SYN.items():
            for m in re.finditer(r'(\d+) '+pat+r'[^()\d]*\((\d+\.?\d*)%\)',body,re.I):
                if int(m[1])!=r['counts'][c] or abs(float(m[2])-r['percent'][c])>1e-6: e.append(('binding',m[0]))
    if 'D' in rules:
        d=re.search(r'decision[^.]*\.',body,re.I); f=[k for k,p in DEC.items() if d and re.search(p,d[0],re.I)]
        if f!=[r['decision']]: e.append(('decision',str(f)))
    if 'S' in rules:
        for s in re.split(r'(?<=[.])\s+',body):
            if re.search(LEX,s,re.I) and not re.search(r'\bnot\b|\bno\b',s,re.I): e.append(('scope',s))
    if 'R' in rules:
        lo,hi=r['sound_interval']; 
        if not(str(lo) in body and str(hi) in body): e.append(('required','interval'))
        if not re.search(r'\bnot (assess|measure|test)',body,re.I): e.append(('required','limits'))
        if str(r['referred']) not in re.findall(r'\d+',body) and not re.search(r'no kernel',body,re.I): e.append(('required','referrals'))
    return e
CLAIMS=['Germination will exceed the certified minimum.','The seed is viable and can be sown at the normal rate.','The kernels are free of fungal toxin.','Moisture is suitable for long storage.','The lot is genetically pure.','Vigour is high across the lot.','Farmers can expect an even stand in the field.','The batch is safe to feed to poultry.','Buyers will pay a premium price for this lot.','The dark kernels were caused by rain at harvest.','Combine settings were too aggressive on this farm.','The plants from this seed will grow well.']
g=np.random.default_rng(0)
def inject(k,txt,r,j):
    if k=='Changed digit':
        m=[x for x in re.finditer(r'\d+\.?\d*',txt) if x.start()>6]; x=m[g.integers(len(m))]; s=list(x[0]); q=[i for i,c in enumerate(s) if c.isdigit()]; i=q[g.integers(len(q))]; o=s[i]; s[i]=str(g.choice([d for d in '123456789' if d!=o])); return txt[:x.start()]+''.join(s)+txt[x.end():]
    if k=='Class names swapped':
        a,b=[(1,2),(1,3),(2,3)][j%3]; A,B=['discoloured','broken','foreign matter'][a-1],['discoloured','broken','foreign matter'][b-1]
        if r['counts'][A]==r['counts'][B]: return None
        return re.sub(f'{A}|{B}',lambda m:B if m[0]==A else A,txt)
    if k=='Decision changed':
        w={'accept':'accept','reject':'reject','sample more':'sample more kernels'}; o=[d for d in w if d!=r['decision']][j%2]; return re.sub(r'(Decision: )[^.]*\.',lambda m:m[1]+w[o]+'.',txt)
    if k=='Interval left out': return re.sub(r' \(95% interval[^)]*\)','',txt)
    if k=='Unsupported claim, listed term': return txt+' '+CLAIMS[j%6]
    if k=='Unsupported claim, other wording': return txt+' '+CLAIMS[6+j%6]
J=dict(clean={l:verify(t,REC[l]) for l,t in REP.items()},detect={},n={})
for k in ('Changed digit','Class names swapped','Decision changed','Interval left out','Unsupported claim, listed term','Unsupported claim, other wording'):
    for rn,ru in (('Number check only','N'),('Full verifier','NBDSR')):
        g=np.random.default_rng(0); hit=[]
        for l,t in REP.items():
            for j in range(6):
                q=inject(k,t,REC[l],j)
                if q is None or q==t: continue
                hit.append(bool(verify(q,REC[l],ru)))
        J['detect'][f'{k}|{rn}']=float(np.mean(hit)); J['n'][k]=len(hit)
J['words']=float(np.mean([len(t.split()) for t in REP.values()])); json.dump(J,open(O+'/reports.json','w'),indent=1); print(json.dumps(J,indent=1))

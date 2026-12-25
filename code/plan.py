# sample size planning: exact probability that a lot is accepted, with and without classification errors
import sys,json,numpy as np; from scipy.stats import beta,binom
O=sys.argv[1]; R=json.load(open(O+'/results.json'))['main']['SymFuse (proposed)']; c=np.mean([x['cm'] for x in R],0); e1=1-c[0,0]/c[0].sum(); e2=c[1:,0].sum()/c[1:].sum(); obs=lambda t:t*(1-e1)+(1-t)*e2
NN=np.arange(20,8001)
def kmin(N,tau): # smallest count of sound objects that leads to acceptance
    k=np.arange(int(tau*N),N+1); lo=beta.ppf(.025,k,N-k+1); w=np.where(lo>=tau)[0]; return k[w[0]] if len(w) else N+1
K={tau:np.array([kmin(N,tau) for N in NN]) for tau in (.95,.98)}; acc=lambda t,tau:binom.sf(K[tau]-1,NN,t)
J=dict(e1=float(e1),e2=float(e2),need={},curve={})
for tau,T in ((.95,(.97,.98,.99,.995)),(.98,(.99,.995,.999))):
    for t in T:
        for n,q in (('perfect',t),('symfuse',obs(t))):
            b=np.where(acc(q,tau)<.9)[0]; J['need'][f'{tau}|{t}|{n}']=int(NN[b[-1]+1]) if len(b) and b[-1]+1<len(NN) else None if len(b) else 20
for tau in (.95,.98):
    g=np.linspace(.9 if tau==.95 else .96,1,101)
    for N in (100,400,1000,2500): i=N-20; J['curve'][f'{tau}|{N}']=dict(x=g.tolist(),y=[float(binom.sf(K[tau][i]-1,N,obs(t))) for t in g])
J['false']={f'{tau}|{N}':float(binom.sf(K[tau][N-20]-1,N,obs(tau))) for tau in (.95,.98) for N in (100,400,1000,2500)}
json.dump(J,open(O+'/plan.json','w')); print(e1,e2,J['need'],J['false'])

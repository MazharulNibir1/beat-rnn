"""Phase 1 CPU check: the driven test returns ~10 ms whatever the wiring, so it cannot be a verdict (DESIGN.md)."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import zaext, numpy as np, torch, resource
from zaext import rmodel as M, core as C
torch.set_num_threads(2)
rng=np.random.default_rng(0); n=32
def senders(cue,T=2000,tz=50):
    m=M.tens(M.stack([M.published(tz)]),'cpu'); X=M.simulate(m,torch.tensor([cue]).double(),torch.tensor([[.1,.11,0]]).double(),T+2000,2000)
    P=C.rhythm(X[:,0,0].numpy())['period']; return M.F(X,m['abc'])[:,0,:2],P
def units(S,cue,WE,WI,Wzz,b,win):
    x=np.zeros(n); X=[]
    for s in S.numpy(): x=x+.1*(-x+WE*s[0]-WI*s[1]-Wzz@np.maximum(x,0)+win*cue+b); X.append(x)
    return np.array(X)
def case(name,WE,WI,Wzz,b,win=.07,tz=50):
    dat={c:(senders(c,tz=tz)) for c in(.5,.3,.7)}; X={c:units(d[0],c,WE,WI,Wzz,b,win) for c,d in dat.items()}
    r5=np.maximum(X[.5],0); ph=r5[-int(dat[.5][1]):].argmax(0); order=np.argsort(ph)
    def mod(gs):
        return dict(W=np.array([[-Wzz[np.ix_(i,j)].sum(1).mean() for j in gs] for i in gs]),win=np.full(len(gs),win),bias=np.array([b[i].mean() for i in gs]),tau=np.full(len(gs),10.),abc=np.stack([M.fit_softplus(X[.5][-500:][:,i].mean(1),r5[-500:][:,i].mean(1)) for i in gs])),np.array([[WE[i].mean(),-WI[i].mean()] for i in gs]),np.array([len(i) for i in gs])
    for c in(.3,.7):
        S,P=dat[c]; true=C.lag(torch.tensor(np.maximum(X[c],0).sum(1)),S[:,0],P).item()
        def L(gs,taus=(10.,)):
            m,Ws,nu=mod(gs); B=M.stack([dict(m,tau=np.full(len(gs),t)) for t in taus]); R=len(taus)
            o=M.driven(M.tens(B,'cpu'),torch.tensor(Ws).expand(R,-1,-1),S[:,None],torch.tensor([c]).double(),torch.tensor(nu).double().expand(R,-1)); return C.lag(o[:,:,0],S[:,0],P).numpy()
        g=np.geomspace(2,200,60); l=L([np.arange(n)],g); e=np.abs(C.circ(l-true)); e1=np.abs(C.circ(L([np.arange(n)])[0]-true)); ep=np.abs(C.circ(L(np.array_split(order,4))[0]-true)); er=np.median([np.abs(C.circ(L(np.array_split(rng.permutation(n),4))[0]-true)) for _ in range(6)])
        print(f'{name:32s} cue {c} P{P:.0f} spread {np.std(ph)/dat[.5][1]:.2f} lag {true:.3f} tau_eff {g[e.argmin()]:.0f} (min err {e.min():.3f}) errK1 {e1:.3f} ph4 {ep:.3f} rnd4 {er:.3f}')
one=np.ones(n)
case('A homogeneous',8.9*one,4*one,one[:,None]*one/n,-.1+.02*rng.standard_normal(n))
g=np.linspace(0,1,n)
case('B early+late',9*(1-g),4*g+1,one[:,None]*one/n,-.1*(1-g)+.1*g)
case('C B + mutual inhibition',9*(1-g),4*g+1,3*one[:,None]*one/n,-.1*(1-g)+.1*g)
Z=np.array([[4. if j<i else 0. for j in range(n)] for i in range(n)])/n
case('D ordered inhibition chain',5*one,3*g,Z*3,-.05+.15*g)
for s in range(4):
    r=np.random.default_rng(s); case(f'E random heterogeneity {s}',r.gamma(2,3,n),r.gamma(2,2,n),r.gamma(1,1,(n,n))*2/n,.1*r.standard_normal(n))
print('maxrss GB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)

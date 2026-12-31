"""Phase 1 CPU check, published parameters only (no trained network). Supports the numbers in DESIGN.md, E1b."""
import sys,numpy as np
sys.dont_write_bytecode=True
sys.path.insert(0,'.')
from beatrnn.reduced import *
C=[0.2,.3,.4,.5,.6,.7,.8,1.0,1.2]
def per(p,cs=C):
    m=ReducedModel(p); out=[]
    for c in cs:
        try: out.append(m.euler_period(c))
        except Exception: out.append(np.nan)
    return np.round(out,1)
np.seterr(all='ignore')
def mk(zy,zz,tz):
    p=Params(); p.W[2,1]=zy; p.W[2,2]=zz; p.tau[2]=tz; return p
print('cues',C)
for n,zy,zz in(('tuned',-4,-1),('untuned',UNTUNED_WZY,UNTUNED_WZZ),('only zy',-4,UNTUNED_WZZ),('only zz',UNTUNED_WZY,-1)):
    for tz in(10,20,50): print(n,tz,per(mk(zy,zz,tz)))
m=ReducedModel(untuned())
for c in(.3,.8): print('untuned fps',c,[(np.round(v,3),np.round(m.eig(v,c),4)) for v in m.fixed_points(c)])
# estimator check: drive a one-group z with x,y of the published model; recover tau from lag of F(z)
def drive(p,I,x,y,tz):
    M=ReducedModel(p); z=0.; o=np.empty(len(x))
    a,b,c=p.a,p.b,p.c; F=lambda u,k:c[k]*np.logaddexp(0,a[k]*u-b[k])
    fx,fy=F(x,0),F(y,1)
    for i in range(len(x)):
        o[i]=F(z,2); z+= (-z+p.W[2,0]*fx[i]+p.W[2,1]*fy[i]+p.W[2,2]*o[i]+p.Win[2]*I+p.bias[2])/tz
    return o
def lag(o,x,P):
    n=int(round(P))*20; t=np.arange(n); e=np.exp(-2j*np.pi*t/P)
    return (-np.angle((o[-n:]*e).sum()/(x[-n:]*e).sum())/(2*np.pi)*P)%P
g=np.geomspace(2,200,60)
for lab,q in(('tuned weights in fit',Params()),('untuned weights in fit',untuned())):
  for tt in(10,20,50):
    for I in(.3,.5,.8):
        p=mk(-4,-1,tt); M=ReducedModel(p); _,v=M.euler([.1,.11,0],I,6000); P=M.euler_period(I)
        if not np.isfinite(P): print(lab,tt,I,'no osc'); continue
        L=lag(M.F(v.T)[2],v[:,0],P); ls=np.array([lag(drive(q,I,v[:,0],v[:,1],h),v[:,0],P) for h in g])
        d=np.abs((ls-L+P/2)%P-P/2)
        print(lab,'true',tt,'cue',I,'P %.1f lag %.1f est tau %.1f resid %.2f'%(P,L,g[d.argmin()],d.min()),'lags@10,20,50,100',np.round(np.interp([10,20,50,100],g,ls),1))

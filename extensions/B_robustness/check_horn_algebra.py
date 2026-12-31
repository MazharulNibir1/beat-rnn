"""Numerical check of the HORN fixed-point argument in DESIGN.md (random weights, CPU, no training)."""
import numpy as np
rng=np.random.default_rng(0)
worst=9;mineig1=9
for k in range(300):
    n=rng.integers(1,20);w=rng.uniform(.01,.06,n);g=rng.uniform(0,.05,n);a=rng.uniform(.01,1)
    W=rng.normal(size=(n,n))*rng.uniform(0,8);c=rng.normal(size=n)*2
    D=a*(1-np.tanh(c)**2);I=np.eye(n)
    # y'=y+D W y-2g y-w^2 x ; x'=x+y'   (velocity coupling; at fixed pt y=0)
    A=I+D[:,None]*W-2*np.diag(g);O=np.diag(w**2)
    M=np.block([[I-O,A],[-O,A]])
    ev=np.linalg.eigvals(M);mineig1=min(mineig1,abs(ev-1).min())
    d=np.linalg.det((M-np.eye(2*n)))/np.prod(w**2);worst=min(worst,abs(abs(d)-1)<1e-4)
print("min |eig-1|",mineig1,"; |det(M-I)|==prod w^2 in all cases:",bool(worst))
# antisymmetric pair, gain tuned frequency
for G in (0,.02,.05,.1):
    n=2;w=2*np.pi*4/1000;O=np.eye(2)*w*w;K=np.array([[0,G],[-G,0]]);I=np.eye(2)
    A=I+K;M=np.block([[I-O,A],[-O,A]]);e=np.linalg.eigvals(M);print(G,np.unique(np.round(abs(np.angle(e))*1000/2/np.pi,2)),abs(e).max().round(4))

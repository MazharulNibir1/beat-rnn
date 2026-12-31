# Independent check: own Euler loop, conditions not used in training (half-step tempos, fixed onset), 7 s with no pulses.
import sys, math, torch, numpy as np
R="."; sys.path.insert(0,R)
from beatrnn.train import load_networks
from scipy.signal import find_peaks
P,info=load_networks(R+"/results/rnn/train_adam/checkpoint.pt","matched"); d="cuda"
S,N,ne=P["Wrec"].shape[0],500,400
C=torch.ones(N,N,dtype=torch.float64); C.fill_diagonal_(0); C[:,ne:]*=C[:,:ne].sum(1,keepdim=True)/C[:,ne:].sum(1,keepdim=True); C=(C/C.norm(dim=1,keepdim=True)).float()
sg=torch.ones(N); sg[ne:]=-1
W=((C*P["Wrec"]).clamp_min(0)*sg).to(d); Win=P["Win"].clamp_min(0).to(d); Wo=(P["Wout"].clamp_min(0)*sg).to(d); b=P["brec"].to(d); bo=P["bout"].to(d); x0=P["x0"].to(d)
print("seeds",info["seeds"],"failed",info["failed_seeds"]); print("matched at",list(info["matched_at"].values()))
print("Dale ok:",bool((W[:,:,:ne]>=0).all() and (W[:,:,ne:]<=0).all()),"| self-connections:",float(torch.diagonal(W,dim1=1,dim2=2).abs().max()))
f=torch.tensor([2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8.]); B=len(f); per=(1000/f).to(d); T=8000; on=37.
g=torch.Generator(d).manual_seed(987); a=.1; x=x0[:,None].expand(S,B,N).clone(); aWT=(a*W).transpose(1,2); out=torch.zeros(T,S,B,device=d)
for t in range(T):
    s=t-on; cue=(100/per)*(s>=0); st=((s%per)<10).float()*(0<=s<=1000)
    u=torch.stack([cue.expand(S,B),st.expand(S,B)],-1); u=(u+math.sqrt(20)*.01*torch.randn(u.shape,generator=g,device=d)).clamp_min(0)
    x=torch.baddbmm((1-a)*x+a*torch.einsum("sbi,sni->sbn",u,Win)+a*b[:,None],x.clamp_min(0),aWT)+math.sqrt(2*a)*.01*torch.randn(x.shape,generator=g,device=d)
    out[t]=torch.einsum("sbn,sn->sb",x.clamp_min(0),Wo)+bo[:,None]
o=out.cpu().numpy(); tt=np.arange(T)-on
print("seed  rmse  worst period error % | tempos with a steady beat 4-8 s (of 13)")
allok=0
for k in range(S):
    e=[];pe=[];ok=0
    for j in range(B):
        p=1000/float(f[j]); tg=(tt>=0)*.5*(np.cos(2*np.pi*tt/p)+1); m=tt<2000; e.append(((o[m,k,j]-tg[m])**2).mean())
        y=np.convolve(o[4000:,k,j],np.ones(15)/15,"valid"); q,_=find_peaks(y,prominence=.3*(y.max()-y.min()),distance=.5*p)
        if y.max()-y.min()>.2 and len(q)>3: r=abs(np.diff(q).mean()/p-1)*100; pe.append(r); ok+=r<10
    allok+=ok>=10; print(f"{info['seeds'][k]:>4}  {np.sqrt(np.mean(e)):.3f}  {max(pe) if pe else float('nan'):6.1f} | {ok}")
print("networks steady at 10+ tempos:",allok,"of",S)

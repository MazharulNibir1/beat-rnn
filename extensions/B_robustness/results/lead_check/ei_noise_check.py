"""Exploratory: paper-type networks from the reproduction and from extension B, with and without the TRAINING noise.
Own dynamics. Cue + 1 s of pulses, then cue only; tempo from the spectral peak, within 10% of request, 7 trained cues."""
import sys, math, json, torch, numpy as np
R="."; X=R+"/extensions/B_robustness"
N,ne,d=500,400,"cuda"
C=torch.ones(N,N,dtype=torch.float64); C.fill_diagonal_(0); C[:,ne:]*=C[:,:ne].sum(1,keepdim=True)/C[:,ne:].sum(1,keepdim=True); C=(C/C.norm(dim=1,keepdim=True)).float()
sg=torch.ones(N); sg[ne:]=-1
f=torch.arange(2,9.); per=(1000/f).to(d); tgt=(1000/f).numpy(); a=.1
def period(o):
    if np.ptp(o)<.02: return np.nan
    z=(o-o.mean())*np.hanning(len(o)); n=2**17; P=abs(np.fft.rfft(z,n)); q=np.fft.rfftfreq(n,1e-3); k=(q>1.2)&(q<20)
    return 1000/q[k][P[k].argmax()]
out={}
for name,path in (("reproduction",R+"/results/rnn/train_adam/checkpoint.pt"),("extB",X+"/results/final/EI-RNN/checkpoint.pt")):
  ck=torch.load(path,map_location="cpu",weights_only=False)
  for which in ("matched","best"):
    if which not in ck: print(name,which,"absent",list(ck)); continue
    P=ck[which]; S=P["Wrec"].shape[0]
    aWT=(a*(C*P["Wrec"]).clamp_min(0)*sg).to(d).transpose(1,2); Win=P["Win"].clamp_min(0).to(d); Wo=(P["Wout"].clamp_min(0)*sg).to(d); b=P["brec"].to(d); bo=P["bout"].to(d)
    for noise in ("none","input","state","both"):
      ni,ns=noise in("input","both"),noise in("state","both"); T=21000
      g=torch.Generator(d).manual_seed(987); x=P["x0"].to(d)[:,None].expand(S,7,N).clone(); O=[]
      for t in range(T):
        st=((t%per)<10).float()*(t<1000); u=torch.stack([(100/per).expand(S,7),st.expand(S,7)],-1)
        if ni: u=(u+math.sqrt(20)*.01*torch.randn(u.shape,generator=g,device=d)).clamp_min(0)
        x=torch.baddbmm((1-a)*x+a*torch.einsum("sbi,sni->sbn",u,Win)+a*b[:,None],x.clamp_min(0),aWT)
        if ns: x=x+math.sqrt(2*a)*.01*torch.randn(x.shape,generator=g,device=d)
        O.append(torch.einsum("sbn,sn->sb",x.clamp_min(0),Wo)+bo[:,None])
      o=torch.stack(O).cpu().numpy()[1000:]
      Q={w:np.array([[period(o[i:j,s,c])/tgt[c] for c in range(7)] for s in range(S)]) for w,i,j in (("1-2s",1000,2000),("10-20s",10000,20000))}
      out[f"{name}/{which}/{noise}"]={k:v.tolist() for k,v in Q.items()}
      q=Q["10-20s"]; print(f"{name:12} {which:7} noise {noise:5}: right {(abs(Q['1-2s']-1)<.1).sum()} -> {(abs(q-1)<.1).sum()} of {S*7}; by cue {(abs(q-1)<.1).sum(0).tolist()}; median ratio {np.round(np.nanmedian(q,0),2).tolist()}",flush=True)
json.dump(out,open(X+"/results/lead_check/ei_noise.json","w"))

"""Exploratory: HORN arms under the training conditions (input noise clipped at 0, plus state noise), and with noise replaced
by its mean on the pulse channel, s/sqrt(2 pi). Paper-type networks get the mean-only test too. Own dynamics."""
import sys, math, json, torch, numpy as np
sys.argv=sys.argv; arm=sys.argv[1]; d="cuda"; N,ne=500,400
f=torch.arange(2,9.); per=(1000/f).to(d); tgt=(1000/f).numpy(); s0=math.sqrt(20)*.01; mean=s0/math.sqrt(2*math.pi)
WIN=[(0,1),(1,2),(2,4),(4,8),(10,15),(45,50)]
def period(o):
    if np.ptp(o)<.02: return np.nan
    z=(o-o.mean())*np.hanning(len(o)); n=2**17; P=abs(np.fft.rfft(z,n)); q=np.fft.rfftfreq(n,1e-3); k=(q>1.2)&(q<20)
    return 1000/q[k][P[k].argmax()]
ck=torch.load(f"results/final/{arm}/checkpoint.pt",map_location="cpu",weights_only=False); out={}
for which in ("matched","best"):
  P={k:v.to(d) for k,v in ck[which].items()}; S=8
  if arm=="EI-RNN":
    C=torch.ones(N,N,dtype=torch.float64); C.fill_diagonal_(0); C[:,ne:]*=C[:,:ne].sum(1,keepdim=True)/C[:,ne:].sum(1,keepdim=True); C=(C/C.norm(dim=1,keepdim=True)).float().to(d)
    sg=torch.ones(N,device=d); sg[ne:]=-1; a=.1
    AT=(a*(C*P["Wrec"]).clamp_min(0)*sg).transpose(1,2); Win=P["Win"].clamp_min(0); Wo=P["Wout"].clamp_min(0)*sg
  else:
    al,g,w=[ck["F"][k].to(d) for k in("alpha","gamma","omega")]; al=al[:,None,None]; g=g[:,None,None]; w=w[:,None]
    W=(P["W"]/math.sqrt(N)).transpose(1,2); Win=P["Win"]; v=P["vt"][:,None]*w**2/al if "vt" in P else None; Wo=P["Wout"]*(w*2*g/al)[:,0]; sd=.01*al/g.sqrt()
  for cond in ("clean","mean only","training noise"):
    G=torch.Generator(d).manual_seed(987); O=[]
    if arm=="EI-RNN": x=P["x0"][:,None].expand(S,7,N).clone()
    else: x=torch.zeros(S,7,N,device=d); y=x.clone()
    with torch.no_grad():
     for t in range(51000):
      st=((t%per)<10).float()*(t<1000); u=torch.stack([(100/per).expand(S,7),st.expand(S,7)],-1)
      if cond=="mean only": u=u+torch.tensor([0.,mean],device=d)*(u[...,1:]==0)
      if cond=="training noise": u=(u+s0*torch.randn(u.shape,generator=G,device=d)).clamp_min(0)
      I=torch.einsum("sbi,sni->sbn",u,Win)
      if arm=="EI-RNN":
        x=torch.baddbmm((1-a)*x+a*I+a*P["brec"][:,None],x.clamp_min(0),AT)
        if cond=="training noise": x=x+math.sqrt(2*a)*.01*torch.randn(x.shape,generator=G,device=d)
        O.append(torch.einsum("sbn,sn->sb",x.clamp_min(0),Wo))
      else:
        h=torch.baddbmm(I+P["b"][:,None],y,W)
        if v is not None: h=h+v*x
        y=y+al*torch.tanh(h)-2*g*y-w**2*x
        if cond=="training noise": y=y+sd*torch.randn(y.shape,generator=G,device=d)
        x=x+y; O.append(torch.einsum("sbn,sn->sb",x,Wo))
    o=torch.stack(O).cpu().numpy()[1000:]
    R=np.array([[[period(o[i*1000:j*1000,s,c])/tgt[c] for i,j in WIN] for c in range(7)] for s in range(S)]); out[f"{which}/{cond}"]=R.tolist()
    ok=abs(R-1)<.1; print(f"{arm:7} {which:7} {cond:14}: right {ok.sum((0,1)).tolist()} of 56; 45-50s by cue {ok[...,-1].sum(0).tolist()}",flush=True)
json.dump(out,open(f"results/lead_check/input_noise_{arm}.json","w"))

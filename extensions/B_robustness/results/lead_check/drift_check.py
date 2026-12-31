"""Independent check (own dynamics code): does each HORN network keep the REQUESTED tempo, and for how long?
Exploratory, done after seeing the planned E1 results. Cue + 1 s of pulses, then cue only for 50 s."""
import sys, json, math, numpy as np, torch
from beatrnn.task import TaskConfig, make_batch
cues=np.arange(2,9)/10; tgt=100/cues
WIN=[(0,1),(1,2),(2,4),(4,8),(10,15),(45,50)]   # seconds after the last pulse window
def period(o):
    """Dominant period: peak of the zero-padded, Hann-windowed spectrum, 1.2-20 Hz. NaN if the swing is < 0.02."""
    if np.ptp(o)<0.02: return np.nan
    z=(o-o.mean())*np.hanning(len(o)); n=2**17
    P=abs(np.fft.rfft(z,n)); f=np.fft.rfftfreq(n,1e-3); k=(f>1.2)&(f<20)
    return 1000/f[k][P[k].argmax()]
out={}
for arm in ("HORN","HORN-v"):
  d=torch.load(f"results/final/{arm}/checkpoint.pt",map_location="cuda",weights_only=False)
  a,g,w=[d["F"][k].double().cuda() for k in("alpha","gamma","omega")]
  a=a[:,None,None]; g=g[:,None,None]; w=w[:,None]
  for which in ("matched","best"):
   for noise in (0.,1.):
    p={k:v.double().cuda() for k,v in d[which].items()}; S,N=p["b"].shape
    u,_,_=make_batch(TaskConfig(onset_max=0.0),torch.as_tensor(cues*10,dtype=torch.float32),torch.zeros(7))
    pulse=u[:1000,:,1].double().cuda(); cu=u[0,0,0].item(), u[500,:,0]
    cue=u[500,:,0].double().cuda()
    W=(p["W"]/math.sqrt(N)).transpose(1,2); Win=p["Win"]
    base=p["b"][:,None]+cue[None,:,None]*Win[:,None,:,0]
    v=p["vt"][:,None]*w**2/a if "vt" in p else 0.
    x=torch.zeros(S,7,N,dtype=torch.float64,device="cuda"); y=x.clone(); O=[]
    gen=torch.Generator("cuda").manual_seed(1); sd=0.01*a/g.sqrt()*noise
    wo=p["Wout"][:,None]*w*2*g/a
    with torch.no_grad():
     for t in range(51000):
      h=torch.baddbmm(base,y,W)+v*x
      if t<1000: h=h+pulse[t][None,:,None]*Win[:,None,:,1]
      y=y+a*torch.tanh(h)-2*g*y-w**2*x
      if noise: y=y+sd*torch.randn(y.shape,generator=gen,device="cuda",dtype=torch.float64)
      x=x+y
      O.append((x*wo).sum(-1))
    o=torch.stack(O).cpu().numpy()[1000:]
    R=np.array([[[period(o[int(b*1000):int(e*1000),s,c])/tgt[c] for b,e in WIN] for c in range(7)] for s in range(S)])
    out[f"{arm}/{which}/noise{int(noise)}"]=R.tolist()
    ok=abs(R-1)<0.1
    print(arm,which,"noise",int(noise),"| right tempo (within 10%), of 56:",dict(zip([f"{b}-{e}s" for b,e in WIN],ok.sum((0,1)).tolist())),"silent",np.isnan(R).sum((0,1)).tolist(),flush=True)
    if noise==0: print("   45-50 s right by cue:",ok[:,:,-1].sum(0).tolist()," 0-1 s:",ok[:,:,0].sum(0).tolist())
json.dump(dict(cues=cues.tolist(),windows=WIN,ratio=out),open("results/lead_check/drift.json","w"))

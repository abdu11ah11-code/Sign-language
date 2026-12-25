"""Fingers with joints you can see: a little stronger, and broader where a real finger is broad, at its middle and end joints."""
import json, numpy as np
R=".build/real/"; F=("thumb","index","middle","ring","pinky"); unit=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True)
z=dict(np.load(R+"source0.npz")); V=z["verts"]*1000; W=np.load(R+"weights.npy"); S=json.load(open(R+"skeleton.json")); N=list(S["bones"]); at=lambda n:np.array(S["bones"][n][1]); hin=lambda n:np.array(S["bones"][n][2])
new=V.copy(); g=lambda x,s:np.exp(-(x/s)**2); smooth=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
for f in F:
    p=np.array([at(f+"_01"),at(f+"_02"),at(f+"_03"),np.array(S["tips"][f])]); seg=p[1:]-p[:-1]; L=np.linalg.norm(seg,axis=1); arc=np.r_[0,np.cumsum(L)]
    own=W[:,[N.index(f"{f}_0{k}") for k in ((1,2,3) if f!="thumb" else (2,3))]].sum(1); hold=smooth(own,0.45,0.95)
    best=np.full(len(V),1e9); c=np.zeros_like(V); t=np.zeros(len(V)); way=np.zeros_like(V); h=np.zeros_like(V)
    for k in range(3):
        u=np.clip(((V-p[k])@seg[k])/L[k]**2,0,1); q=p[k]+u[:,None]*seg[k]; d=np.linalg.norm(V-q,axis=1); m=d<best; best[m]=d[m]; c[m]=q[m]; t[m]=arc[k]+u[m]*L[k]; way[m]=seg[k]/L[k]; h[m]=hin(f"{f}_0{k+1}")
    h=unit(h-way*(h*way).sum(1,keepdims=True)); pad=np.cross(h,way); r=V-c; a,b=(r*h).sum(1),(r*pad).sum(1)
    if f=="thumb": side=0.03+0.055*g(t-arc[2],7.5)+0.03*g(t-arc[1],8); deep=0.025+0.03*g(t-arc[2],7)
    else: side=0.045+0.075*g(t-arc[1],7.0)+0.045*g(t-arc[2],5.0)-0.01*g(t-(arc[1]*0.55),7); deep=0.04+0.045*g(t-arc[1],7.0)+0.02*g(t-arc[2],5.0)
    fade=hold*(1-0.5*smooth(t,arc[3]-6,arc[3])); new+=h*(a*side*fade)[:,None]+pad*(b*deep*fade)[:,None]
z["verts"]=new/1000; np.savez(R+"source.npz",**z); d=np.linalg.norm(new-V,axis=1); print("moved at most",d.max().round(2),"mm; mean on fingers",d[d>0.05].mean().round(2))

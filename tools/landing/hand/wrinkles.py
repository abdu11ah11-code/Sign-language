"""The folds on the back of the finger joints: loose rings of skin over the middle joint, short fine lines over the end joint,
drawn in the hand's own texture space in real millimetres. They smooth out when the joint bends (that part happens in the shader)."""
import json, sys, numpy as np
from numba import njit, prange
R=".build/real/"; F=("thumb","index","middle","ring","pinky"); unit=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True)
N=int(sys.argv[1]) if len(sys.argv)>1 else 4096
z=np.load(R+"source.npz"); V,Q,uv=z["verts"]*1000,z["quads"],z["uv"]; S=json.load(open(R+"skeleton.json")); at=lambda n:np.array(S["bones"][n][1]); hin=lambda n:np.array(S["bones"][n][2])
T=np.r_[Q[:,[0,1,2]],Q[:,[0,2,3]]]; U=np.r_[uv[:,[0,1,2]],uv[:,[0,2,3]]]-np.array([2.0,0]); U=np.c_[U[...,0:1]*N-0.5,(1-U[...,1:2])*N-0.5] if False else np.stack([U[...,0]*N-0.5,(1-U[...,1])*N-0.5],-1)
@njit
def fill(U,P,N):
    out=np.full((N,N,3),np.nan,np.float32)
    for k in range(len(U)):
        a,b,c=U[k,0],U[k,1],U[k,2]; det=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])
        if abs(det)<1e-12: continue
        x0,x1=max(0,int(np.floor(min(a[0],b[0],c[0])))-2),min(N-1,int(np.ceil(max(a[0],b[0],c[0])))+2); y0,y1=max(0,int(np.floor(min(a[1],b[1],c[1])))-2),min(N-1,int(np.ceil(max(a[1],b[1],c[1])))+2)
        ea=1.6/np.sqrt(abs(det)+1e-9)*1.2
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                w1=((x-a[0])*(c[1]-a[1])-(c[0]-a[0])*(y-a[1]))/det; w2=((b[0]-a[0])*(y-a[1])-(x-a[0])*(b[1]-a[1]))/det; w0=1-w1-w2
                m=min(w0,w1,w2)
                if m>=-1e-6 or (m>-ea and np.isnan(out[y,x,0])):
                    for d in range(3): out[y,x,d]=w0*P[k,0,d]+w1*P[k,1,d]+w2*P[k,2,d]
    return out
def noise(x,y,seed,scale):
    """smooth value noise on a plane"""
    r=np.random.default_rng(seed).random((64,64)); x,y=x/scale+31.3,y/scale+17.7; i,j=np.floor(x).astype(int),np.floor(y).astype(int); a,b=x-i,y-j; a,b=a*a*(3-2*a),b*b*(3-2*b); q=lambda i,j:r[i%64,j%64]
    return (q(i,j)*(1-a)+q(i+1,j)*a)*(1-b)+(q(i,j+1)*(1-a)+q(i+1,j+1)*a)*b*1.0-0.5
def joint(P,c,w,h,wide,rows,deep,seed,kind):
    """height in millimetres around a joint; t along the finger, x across, only on the back"""
    d=P-c; t,x,b=d@w,d@h,d@np.cross(w,h); back=np.clip((b-0.5)/3.0,0,1); back=back*back*(3-2*back); near=(np.abs(t)<rows*1.9+5)&(np.abs(x)<wide*1.6)&(back>0); H=np.zeros(P.shape[:-1],np.float32); tint=np.zeros_like(H)
    t,x,bk=t[near],x[near],back[near]; t=t+noise(x,t,seed,3.1)*1.1+noise(x,t,seed+1,1.2)*0.35; e=np.zeros(len(t)); rng=np.random.default_rng(seed)
    for k in range(-rows,rows+1):
        a=abs(k); at_=k*1.75+rng.normal(0,0.14)+(0.25 if k>0 else -0.25 if k<0 else 0); bow=(0.020*a+0.004)*np.sign(k)*(-1); line=at_+bow*x*x*(1.0 if kind=="middle" else 0.5)                      # rings close towards the sides
        half=wide*(1.0-0.085*a)*rng.uniform(0.86,1.05); off=rng.normal(0,0.8); long=np.clip(1-((x-off)/half)**4,0,1); force=(1.0-0.13*a)*rng.uniform(0.75,1.05); wd=0.30*rng.uniform(0.85,1.25)
        breaks=0.72+0.56*noise(x,t*0+k*7.3,seed+9,2.4); s=(t-line)/wd; e+=-force*long*breaks*(np.exp(-s*s)-0.42*np.exp(-((np.abs(s)-2.3)/1.25)**2))
    # fine cross lines between the folds
    fine=noise(x,t*2.2,seed+20,0.7)*0.16+noise(x*1.8+t,t*1.8-x,seed+21,0.55)*0.14; env=np.exp(-(t/(rows*1.75+2.2))**4)*np.exp(-(x/(wide*1.12))**6)
    H[near]=(e*deep+fine*deep*0.8)*env*bk; tint[near]=env*bk*(0.75+0.5*noise(x,t,seed+30,3.0)); return H,tint
if __name__=="__main__":
    P=fill(U,V[T],N).astype(np.float32); ok=~np.isnan(P[...,0]); P=np.nan_to_num(P,nan=1e4); H=np.zeros((N,N),np.float32); C=np.zeros((N,N),np.float32)
    for i,f in enumerate(F):
        J=[at(f+"_01"),at(f+"_02"),at(f+"_03"),np.array(S["tips"][f])]
        for k,(wide,rows,deep,shift) in ((1,((7.6,3,0.34,0.0) if f!="pinky" else (6.2,3,0.28,0.0))),(2,((6.0,1,0.19,-0.8) if f!="pinky" else (4.9,1,0.16,-0.6)))):
            if f=="thumb":
                if k==1: continue
                wide,rows,deep,shift=8.2,2,0.30,-0.4
            w=unit(unit(J[k+1]-J[k])+unit(J[k]-J[k-1])); h=hin(f"{f}_0{k+1}"); h=unit(h-w*(h@w)); a,b=joint(P,J[k]+w*shift,w,-h if (np.cross(w,h)@(J[k]-J[k])>=0 and False) else h,wide,rows,deep,100*i+10*k+3,"middle" if k==1 or f=="thumb" else "end"); H+=a; C=np.maximum(C,b*(1.0 if k==1 else 0.7))
    print("texels",ok.sum(),"height",H.min(),H.max(),"tinted",(C>0.3).sum()); np.save(R+"wrinkles.npy",np.stack([H,C],-1))

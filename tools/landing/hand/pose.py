import json, numpy as np
H=".build/hand/"; D=np.pi/180; FINGERS=("thumb","index","middle","ring","pinky")
info=json.load(open(H+"hand.json")); letters=json.load(open(H+"letters.json")); names=info["bones"]; at={n:i for i,n in enumerate(names)}; rest=np.array(info["rest"]); parent=info["parent"]
unit=lambda v:np.asarray(v,float)/np.linalg.norm(v)
def turn(a,t):
    x,y,z=a; k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]]); return np.eye(3)+np.sin(t)*k+(1-np.cos(t))*(k@k)
axes={k:[unit(a) for a in v] for k,v in info["axes"].items()}; bent=info["bent"]
_t=unit(rest[at["thumb_02"]]-rest[at["thumb_01"]]); THUMB=[np.array([0,0,1.0]),unit(np.cross(_t,[0,0,1.0])),_t]
def local(p):
    R=[np.eye(3) for _ in names]
    for f in FINGERS[1:]:
        mcp,side,pip,dip=p[f]; h,b=axes[f],bent[f]
        R[at[f+"_01"]]=turn(h[0],(mcp-b[0])*D)@turn(axes[f+"_side"][0],side*D); R[at[f+"_02"]]=turn(h[1],(pip-b[1])*D); R[at[f+"_03"]]=turn(h[2],(dip-b[2])*D)
    sw,li,ro,m,i=p["thumb"]; R[at["thumb_01"]]=turn(THUMB[0],sw*D)@turn(THUMB[1],li*D)@turn(THUMB[2],ro*D); R[at["thumb_02"]]=turn(axes["thumb"][1],m*D); R[at["thumb_03"]]=turn(axes["thumb"][2],i*D)
    return R
def world(R):
    P,G=[None]*17,[None]*17
    for i,p in enumerate(parent):
        if p<0: P[i],G[i]=rest[i].copy(),R[i]
        else: P[i]=P[p]+G[p]@(rest[i]-rest[p]); G[i]=G[p]@R[i]
    return np.array(P),np.array(G)
def lbs(v,w,P,G): return np.einsum("vb,bvi->vi",w,np.einsum("bij,bvj->bvi",G,v[None]-rest[:,None])+P[:,None])
def posed(src,name,arm=True):
    p=letters[name]; P,G=world(local(p)); v=lbs(src["verts"],src["weights"],P,G)
    if arm:
        yaw=p["arm"][0]; v=v@turn([0,1,0],yaw*D).T
    return v

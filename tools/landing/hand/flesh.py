"""Flesh on the bones: the hand as a block of small soft cells around a stiff skeleton. When the bones bend, the flesh follows,
bulges, and presses against whatever it touches, so fingers lie on the palm and against each other the way they do in life."""
import json, sys, time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from numba import njit, prange
R=".build/real/"; sys.path.insert(0,R)
from bones import V,Q,T,FINGERS,unit,turn,D
H=2.2; LOW=-46.0
S=json.load(open(R+"skeleton.json")); NAMES=list(S["bones"]); AT={n:i for i,n in enumerate(NAMES)}; PARENT=[AT[S["bones"][n][0]] if S["bones"][n][0] else -1 for n in NAMES]
REST=np.array([S["bones"][n][1] for n in NAMES]); HINGE={n:np.array(S["bones"][n][2]) for n in NAMES if S["bones"][n][2]}; TIP={f:np.array(t) for f,t in S["tips"].items()}

@njit(parallel=True,fastmath=True)
def winding(p,v,t):
    out=np.zeros(len(p))
    for i in prange(len(p)):
        w=0.0
        for k in range(len(t)):
            a=v[t[k,0]]-p[i]; b=v[t[k,1]]-p[i]; c=v[t[k,2]]-p[i]
            la=np.sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]); lb=np.sqrt(b[0]*b[0]+b[1]*b[1]+b[2]*b[2]); lc=np.sqrt(c[0]*c[0]+c[1]*c[1]+c[2]*c[2])
            det=a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
            w+=np.arctan2(det,la*lb*lc+(a@b)*lc+(b@c)*la+(c@a)*lb)
        out[i]=w/(2*np.pi)
    return out

def lattice():
    use=V[:,1]>LOW-6; lo=np.array([V[use,0].min(),LOW,V[use,2].min()])-H; hi=V[use].max(0)+H; n=np.ceil((hi-lo)/H).astype(int)+1
    g=np.stack(np.meshgrid(*[np.arange(k) for k in n],indexing="ij"),-1).reshape(-1,3); X=lo+g*H
    near=cKDTree(V).query(X,distance_upper_bound=16)[0]<1e9; w=np.zeros(len(X)); w[near]=winding(X[near],V,T); inside=(w>0.5).reshape(n)
    c=np.stack(np.meshgrid(*[np.arange(k-1) for k in n],indexing="ij"),-1).reshape(-1,3)
    corner=np.array([[i,j,k] for i in (0,1) for j in (0,1) for k in (0,1)]); f=np.mean([inside[tuple((c+o).T)] for o in corner],0)
    # cells that hold a piece of skin count too
    fine=[V]; tri=T
    for a,b in ((1/3,1/3),(0.5,0.5),(0.5,0),(0,0.5),(0.2,0.2),(0.6,0.2),(0.2,0.6)): fine.append(V[tri[:,0]]*(1-a-b)+V[tri[:,1]]*a+V[tri[:,2]]*b)
    p=np.concatenate(fine); p=p[p[:,1]>LOW+0.01]; ij=np.floor((p-lo)/H).astype(int); m=n-1; skin=np.zeros(m[0]*m[1]*m[2],bool); skin[ij[:,0]*m[1]*m[2]+ij[:,1]*m[2]+ij[:,2]]=True
    keep=(f>0)|skin; c=c[keep]; f=np.maximum(f[keep],0.12); idx=lambda a:a[...,0]*n[1]*n[2]+a[...,1]*n[2]+a[...,2]
    from itertools import permutations
    tets,fill=[],[]
    for perm in permutations(range(3)):                                 # six tetrahedra along the main diagonal
        q=[c.copy()]
        for ax in perm: s=q[-1].copy(); s[:,ax]+=1; q.append(s)
        t=np.stack([idx(a) for a in q],1); sign=np.linalg.det(np.array([np.eye(3)[list(perm[:1])].sum(0),np.eye(3)[list(perm[:2])].sum(0),np.ones(3)])); t=t if sign>0 else t[:,[0,2,1,3]]
        tets.append(t); fill.append(f)
    tets=np.concatenate(tets); fill=np.concatenate(fill); ids,back=np.unique(tets,return_inverse=True); return X[ids],back.reshape(-1,4).astype(np.int32),fill,lo,n,{int(a):i for i,a in enumerate(ids)},idx,permutations

def bone_nodes(X):
    """Which bone holds a node (or -1). Radii in millimetres."""
    own=-np.ones(len(X),int); best=np.full(len(X),1e9)
    def capsule(b,p,q,r0,r1,r2,skip=0.0,end=1.0):
        d=q-p; L=np.linalg.norm(d); d=d/L; t=(X-p)@d/L; e=np.linalg.norm(X-p-np.outer(np.clip(t,0,1)*L,d),axis=1); u=np.clip(t,0,1); r=np.where(u<0.5,r0+(r1-r0)*u*2,r1+(r2-r1)*(u-0.5)*2)
        m=(e<r)&(t*L>skip)&(t<=end)&(e/r<best); own[m]=b; best[m]=(e/r)[m]
    P=lambda n:REST[AT[n]]
    W=dict(index=1.0,middle=1.03,ring=0.96,pinky=0.84,thumb=1.12)
    for f in FINGERS[1:]:
        k=W[f]; a,b,c,t=P(f+"_01"),P(f+"_02"),P(f+"_03"),TIP[f]; home=dict(index=np.array([13.0,14,1.0]),middle=np.array([3.0,13,0.5]),ring=P("ring_00"),pinky=P("pinky_00"))[f]; mc=AT[f+"_00"] if f+"_00" in AT else AT["hand"]
        capsule(mc,home,a,6.5*k,4.6*k,8.7*k); capsule(AT[f+"_01"],a,b,7.0*k,4.2*k,5.2*k,skip=8.4*k); capsule(AT[f+"_02"],b,c,5.0*k,3.5*k,4.1*k,skip=6.2*k)
        w=unit(t-c); h=unit(HINGE[f+"_03"]-w*(HINGE[f+"_03"]@w)); back=-np.cross(h,w); capsule(AT[f+"_03"],c+back*0.6*k,t-w*5*k+back*1.6*k,4.0*k,3.0*k,3.3*k,skip=5.2*k)
        nail(X,own,best,AT[f+"_03"],c,w,h,back,np.linalg.norm(t-c),k)
    k=W["thumb"]; a,b,c,t=P("thumb_01"),P("thumb_02"),P("thumb_03"),TIP["thumb"]; w=unit(t-c); h=unit(HINGE["thumb_03"]-w*(HINGE["thumb_03"]@w)); back=-np.cross(h,w)
    capsule(AT["thumb_01"],a,b,6.0,4.8,7.0,skip=4); capsule(AT["thumb_02"],b,c,6.2,4.4,5.6,skip=8); capsule(AT["thumb_03"],c+back*0.6,t-w*6+back*2,4.6,3.6,3.8,skip=6.4); nail(X,own,best,AT["thumb_03"],c,w,h,back,np.linalg.norm(t-c),1.2)
    capsule(AT["hand"],np.array([12.0,4,1.5]),np.array([-10.0,5,2.0]),7.5,8,7)                    # the wrist bones
    for x in (11.0,-9.0): capsule(AT["lowerarm"],np.array([x,LOW-20,-3.0]),np.array([x*0.95,-8.0,-1.0]),7.0,7.0,7.5,end=0.97)
    own[(X[:,1]<LOW+H*1.2)]=AT["lowerarm"]
    return own
SURF=cKDTree(V)
def nail(X,own,best,b,c,w,h,back,L,k):
    t,x,z=(X-c)@w,(X-c)@h,(X-c)@back; m=(t>L*0.50)&(t<L*0.90)&(np.abs(x)<4.4*k)&(z>0.5*k)&(SURF.query(X)[0]<3.0); own[m]=b; best[m]=0

@njit(parallel=True,fastmath=True)
def forces(x,tet,Dm,vol,mu,la,out):
    """Stable neo-Hookean flesh. Returns the energy; out[tet,corner] gets the gradient."""
    E=0.0; al=1+mu/la-mu/(4*la)
    for k in prange(len(tet)):
        a=x[tet[k,0]]; F=np.zeros((3,3)); d=np.empty((3,3))
        for j in range(3):
            for i in range(3): d[i,j]=x[tet[k,j+1],i]-a[i]
        for i in range(3):
            for j in range(3): F[i,j]=d[i,0]*Dm[k,0,j]+d[i,1]*Dm[k,1,j]+d[i,2]*Dm[k,2,j]
        I=0.0
        for i in range(3):
            for j in range(3): I+=F[i,j]*F[i,j]
        c=np.empty((3,3))
        c[0,0]=F[1,1]*F[2,2]-F[1,2]*F[2,1]; c[0,1]=F[1,2]*F[2,0]-F[1,0]*F[2,2]; c[0,2]=F[1,0]*F[2,1]-F[1,1]*F[2,0]
        c[1,0]=F[2,1]*F[0,2]-F[2,2]*F[0,1]; c[1,1]=F[2,2]*F[0,0]-F[2,0]*F[0,2]; c[1,2]=F[2,0]*F[0,1]-F[2,1]*F[0,0]
        c[2,0]=F[0,1]*F[1,2]-F[0,2]*F[1,1]; c[2,1]=F[0,2]*F[1,0]-F[0,0]*F[1,2]; c[2,2]=F[0,0]*F[1,1]-F[0,1]*F[1,0]
        J=F[0,0]*c[0,0]+F[0,1]*c[0,1]+F[0,2]*c[0,2]; v=vol[k]
        E+=v*(mu/2*(I-3)+la/2*(J-al)**2-mu/2*np.log(I+1)-la/2*(1-al)**2+mu/2*np.log(4.0))
        g=mu*(1-1/(I+1)); h=la*(J-al)
        for j in range(3):
            for i in range(3):
                s=0.0
                for m in range(3): s+=(g*F[i,m]+h*c[i,m])*Dm[k,j,m]
                out[k,j+1,i]=v*s
        for i in range(3): out[k,0,i]=-(out[k,1,i]+out[k,2,i]+out[k,3,i])
    return E
@njit(parallel=True,fastmath=True)
def gather(out,ptr,tk,ck,g):
    for n in prange(len(ptr)-1):
        a=b=c=0.0
        for q in range(ptr[n],ptr[n+1]): a+=out[tk[q],ck[q],0]; b+=out[tk[q],ck[q],1]; c+=out[tk[q],ck[q],2]
        g[n,0]=a; g[n,1]=b; g[n,2]=c
@njit(fastmath=True)
def closest(p,a,b,c):
    ab,ac,ap=b-a,c-a,p-a; d1,d2=ab@ap,ac@ap
    if d1<=0 and d2<=0: return 1.0,0.0,0.0
    bp=p-b; d3,d4=ab@bp,ac@bp
    if d3>=0 and d4<=d3: return 0.0,1.0,0.0
    vc=d1*d4-d3*d2
    if vc<=0 and d1>=0 and d3<=0: t=d1/(d1-d3); return 1-t,t,0.0
    cp=p-c; d5,d6=ab@cp,ac@cp
    if d6>=0 and d5<=d6: return 0.0,0.0,1.0
    vb=d5*d2-d1*d6
    if vb<=0 and d2>=0 and d6<=0: t=d2/(d2-d6); return 1-t,0.0,t
    va=d3*d6-d5*d4
    if va<=0 and (d4-d3)>=0 and (d5-d6)>=0: t=(d4-d3)/((d4-d3)+(d5-d6)); return 0.0,1-t,t
    q=1/(va+vb+vc); v=vb*q; w=vc*q; return 1-v-w,v,w
@njit(parallel=True,fastmath=True)
def touches(p,nor,tri,tn,ptr,cand,hop,hv,deep,gap,p0,n0,c0):
    """For every skin point the nearest piece of other skin that faces it: triangle, weights, depth."""
    n=len(p); k_=-np.ones(n,np.int32); wt=np.zeros((n,3)); s_=np.zeros(n)
    for i in prange(n):
        best=1e9
        for q in range(ptr[i],ptr[i+1]):
            t=cand[q]
            face=nor[i]@tn[t]
            if face>0.2: continue
            away=c0[t]-p0[i]; far=np.sqrt(away@away)
            if far<18.0 and n0[i]@away<0.12*far: continue                # the other side of the same flesh
            skip=False
            for h in range(hop[i],hop[i+1]):
                if hv[h]==tri[t,0] or hv[h]==tri[t,1] or hv[h]==tri[t,2]: skip=True; break
            if skip: continue
            a,b,c=p[tri[t,0]],p[tri[t,1]],p[tri[t,2]]; u,v,w=closest(p[i],a,b,c); r=p[i]-(a*u+b*v+c*w); d=np.sqrt(r@r); s=r@tn[t]
            if d<best and s>-deep and s<gap+0.4 and abs(s)>0.55*d and (s>-1.0 or face<-0.35): best=d; k_[i]=t; wt[i,0]=u; wt[i,1]=v; wt[i,2]=w; s_[i]=s
    return k_,wt,s_

class Flesh:
    deep=3.2
    def __init__(self,mu=1.0,la=9.0):
        t0=time.time(); X,tet,fill,lo,n,ids,idx,perms=lattice(); self.X=X; own=bone_nodes(X); self.own=own
        a=X[tet]; Dm=np.stack([a[:,1]-a[:,0],a[:,2]-a[:,0],a[:,3]-a[:,0]],2); vol=np.linalg.det(Dm)/6; assert (vol>0).all(); Di=np.linalg.inv(Dm)
        # weights: how much every bone holds each node, spread evenly through the flesh
        G=np.concatenate([-Di.sum(1,keepdims=True),Di],1); K=np.einsum("tim,tjm->tij",G,G)*(vol*fill)[:,None,None]; I=np.repeat(tet[:,:,None],4,2); Jx=np.repeat(tet[:,None,:],4,1)
        Lp=sp.csr_matrix((K.ravel(),(I.ravel(),Jx.ravel())),shape=(len(X),)*2); free=np.flatnonzero(own<0); fix=np.flatnonzero(own>=0); self.free,self.fix=free,fix
        self.lu=splu((Lp[free][:,free]).tocsc(),permc_spec="MMD_AT_PLUS_A",options=dict(SymmetricMode=True,DiagPivotThresh=0.0)); one=np.zeros((len(X),len(NAMES))); one[fix,own[fix]]=1; w=one.copy(); w[free]=-self.lu.solve(np.asarray(Lp[free][:,fix]@one[fix])); self.W=np.clip(w,0,1); self.W/=self.W.sum(1,keepdims=True)
        keep=~(own[tet]>=0).all(1)|((own[tet].min(1)!=own[tet].max(1))); self.tet=tet[keep].astype(np.int32); self.Di=np.ascontiguousarray(Di[keep]); self.vol=(vol*fill)[keep]; self.mu,self.la=mu,la
        flat=self.tet.ravel(); o=np.argsort(flat,kind="stable"); self.ptr=np.searchsorted(flat[o],np.arange(len(X)+1)); self.tk,self.ck=o//4,o%4; self.out=np.zeros((len(self.tet),4,3))
        # the skin sits in the cells
        self.soft=np.flatnonzero(V[:,1]>LOW+0.5); v=V[self.soft]; ij=np.floor((v-lo)/H).astype(int); fr=(v-lo)/H-ij; order=np.argsort(-fr,1,kind="stable"); step=ij.copy(); c=[np.array([ids[int(q)] for q in idx(step)])]; b=np.sort(fr,1)[:,::-1]
        for m in range(3): step=step.copy(); step[np.arange(len(v)),order[:,m]]+=1; c.append(np.array([ids[int(q)] for q in idx(step)]))
        c=np.stack(c,1); b=np.c_[1-b[:,0],b[:,0]-b[:,1],b[:,1]-b[:,2],b[:,2]]; self.B=sp.csr_matrix((b.ravel(),(np.repeat(np.arange(len(v)),4),c.ravel())),shape=(len(v),len(X))); self.BT=self.B.T.tocsr(); assert np.abs(self.B@X-v).max()<1e-6
        new=-np.ones(len(V),int); new[self.soft]=np.arange(len(v)); self.tri=new[T[(new[T]>=0).all(1)]].astype(np.int32); self.P0=v
        w=np.zeros((len(V),len(NAMES))); w[:,0]=1; w[self.soft]=self.B@self.W; self.skin=w
        e=np.r_[self.tri[:,[0,1]],self.tri[:,[1,2]],self.tri[:,[2,0]]]; d=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1); g=sp.csr_matrix((np.r_[d,d],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(len(v),)*2); g=dijkstra(g,limit=14.0); m=np.isfinite(g); self.hop=np.r_[0,np.cumsum(m.sum(1))].astype(np.int64); self.hv=np.nonzero(m)[1].astype(np.int32)
        self.N0=np.ascontiguousarray(self.normals(v)[0]); self.C0=np.ascontiguousarray(v[self.tri].mean(1)); self.P0=np.ascontiguousarray(v)
        ar=np.linalg.norm(np.cross(v[self.tri[:,1]]-v[self.tri[:,0]],v[self.tri[:,2]]-v[self.tri[:,0]]),axis=1)/2; self.area=np.bincount(self.tri.ravel(),np.repeat(ar,3)/3,len(v)); self.e=np.unique(np.sort(e,1),axis=0); self.l0=np.linalg.norm(v[self.e[:,0]]-v[self.e[:,1]],axis=1)
        print(f"cells {len(tet)//6}, nodes {len(X)}, free {len(free)}, tets {len(self.tet)}, ready in {time.time()-t0:.1f} s",flush=True)
    def world(self,R):
        P,G=[None]*len(NAMES),[None]*len(NAMES)
        for i,p in enumerate(PARENT):
            if p<0: P[i],G[i]=REST[i].copy(),R[i]
            else: P[i]=P[p]+G[p]@(REST[i]-REST[p]); G[i]=G[p]@R[i]
        return np.array(P),np.array(G)
    def carry(self,x,w,P,G): return np.einsum("nb,bni->ni",w,np.einsum("bij,bnj->bni",G,x[None]-REST[:,None])+P[:,None])
    def normals(self,p):
        n=np.cross(p[self.tri[:,1]]-p[self.tri[:,0]],p[self.tri[:,2]]-p[self.tri[:,0]]); v=np.zeros_like(p)
        for k in range(3): v+=np.c_[[np.bincount(self.tri[:,k],n[:,c],len(p)) for c in range(3)]].T
        return v/np.linalg.norm(v,axis=1,keepdims=True), n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
    def find(self,p,gap):
        nor,tn=self.normals(p); c=p[self.tri].mean(1); near=cKDTree(c).query_ball_point(p,7.5,workers=8,return_sorted=False); ln=np.fromiter((len(a) for a in near),int,len(p)); ptr=np.r_[0,np.cumsum(ln)]; cand=np.concatenate([np.asarray(a,np.int32) for a in near]).astype(np.int32)
        k,w,s=touches(np.ascontiguousarray(p),np.ascontiguousarray(nor),self.tri,np.ascontiguousarray(tn),ptr,cand,self.hop,self.hv,self.deep,gap,self.P0,self.N0,self.C0); i=np.flatnonzero(k>=0); return i,self.tri[k[i]],w[i],tn[k[i]],s[i]
    def value(self,x,con,kc,gap,ks):
        E=forces(x,self.tet,self.Di,self.vol,self.mu,self.la,self.out); g=np.empty_like(x); gather(self.out,self.ptr,self.tk,self.ck,g); p=self.B@x; f=np.zeros_like(p)
        i,t,w,n,_=con
        if len(i):
            c=np.einsum("nk,nki->ni",w,p[t]); s=((p[i]-c)*n).sum(1)-gap; m=s<0; a=self.area[i]*kc; E+=0.5*(a*s*s)[m].sum(); q=((a*s)[:,None]*n)[m]; 
            for d in range(3): f[:,d]+=np.bincount(i[m],q[:,d],len(p))-sum(np.bincount(t[m][:,k],q[:,d]*w[m][:,k],len(p)) for k in range(3))
        if ks:                                                          # the skin itself: tougher than what is under it
            d=p[self.e[:,0]]-p[self.e[:,1]]; l=np.linalg.norm(d,axis=1); r=l/self.l0-1; k=ks*np.where(r>0,1.0,0.35); E+=0.5*(k*r*r*self.l0*2.5).sum(); q=(k*r*2.5/np.maximum(l,1e-9))[:,None]*d
            for c in range(3): f[:,c]+=np.bincount(self.e[:,0],q[:,c],len(p))-np.bincount(self.e[:,1],q[:,c],len(p))
        return E,g+self.BT@f
    def relax(self,x,rounds,its,kc=14.0,gap=0.12,ks=1.2,tol=1e-3):
        fr=self.free
        for _ in range(rounds):
            con=self.find(self.B@x,gap); E,g=self.value(x,con,kc,gap,ks); sy=[]
            for it in range(its):
                q=g[fr].copy(); al=[]
                for s,y,r in reversed(sy): a=r*(s*q).sum(); al.append(a); q-=a*y
                z=self.lu.solve(q)*(1.0 if not sy else 1.0)
                if sy: s,y,r=sy[-1]; hy=self.lu.solve(y); z*=(s*y).sum()/max((y*hy).sum(),1e-12)
                else: z*=0.12
                for (s,y,r),a in zip(sy,reversed(al)): b=r*(y*z).sum(); z+=s*(a-b)
                sl=-(g[fr]*z).sum(); big=np.abs(z).max(); st=min(1.0,1.2/big) if big>0 else 1.0
                for _t in range(8):
                    xn=x.copy(); xn[fr]-=st*z; En,gn=self.value(xn,con,kc,gap,ks)
                    if En<=E+1e-4*st*sl: break
                    st*=0.4
                s=xn[fr]-x[fr]; y=gn[fr]-g[fr]; r=(s*y).sum()
                if r>1e-9: sy.append((s,y,1/r)); sy=sy[-7:]
                x,E,g=xn,En,gn
                if np.abs(s).max()<tol: break
        return x
    def bend(self,rot,steps=40,rounds=1,its=6,final=(5,14),start=None,log=True,**kw):
        """rot(t): the local rotation of every bone on the way from the resting hand (t=0) to the handshape (t=1)."""
        t0=time.time(); P,G=self.world(rot(0.0)); x=self.carry(self.X,self.W,P,G)
        for k in range(1,steps+1):
            P2,G2=self.world(rot(k/steps)); y=np.einsum("nb,bni->ni",self.W,np.einsum("bij,bnj->bni",np.einsum("bij,bkj->bik",G2,G),x[None]-P[:,None])+P2[:,None]); y[self.fix]=np.einsum("nij,nj->ni",G2[self.own[self.fix]],self.X[self.fix]-REST[self.own[self.fix]])+P2[self.own[self.fix]]; x=self.relax(y,rounds,its,**kw); P,G=P2,G2
        x=self.relax(x,*final,**kw); p=self.B@x; i,t,w,n,s=self.find(p,0.12); out=self.carry(V,self.skin,P,G); out[self.soft]=p
        if log: print(f"  {time.time()-t0:.0f} s, touching {len(i)} points, deepest {(-s).max() if len(s) else 0:.2f} mm",flush=True)
        return out,P,G

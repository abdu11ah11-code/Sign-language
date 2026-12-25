"""Every letter as the photos of a real signer show it: how far each joint bends, and what the thumb touches. A small solver finds
the thumb (and small finger corrections), joints stay within what a real hand can do."""
import sys, json, numpy as np; sys.path.insert(0,".build/real")
from scipy.optimize import least_squares
from bones import V,Q,T,FINGERS,unit,turn,D,ring
R=".build/real/"
S=json.load(open(R+"skeleton.json")); NAMES=list(S["bones"]); AT={n:i for i,n in enumerate(NAMES)}; PARENT=[AT[S["bones"][n][0]] if S["bones"][n][0] else -1 for n in NAMES]
REST=np.array([S["bones"][n][1] for n in NAMES]); HINGE={n:np.array(S["bones"][n][2]) for n in NAMES if S["bones"][n][2]}; TIP={f:np.array(t) for f,t in S["tips"].items()}
def end(f,k): return TIP[f] if k==3 else REST[AT[f"{f}_0{k+1}"]]
def frame(f,k):
    a=REST[AT[f"{f}_0{k}"]]; w=end(f,k)-a; L=np.linalg.norm(w); w=w/L; h=HINGE[f"{f}_0{k}"]; h=unit(h-w*(h@w)); return a,w,L,h,np.cross(h,w)   # hinge, and the way the pad faces
def rows(p,t=1.0):
    M=[np.eye(3) for _ in NAMES]
    for f in FINGERS[1:]:
        a,s,b,c=[x*t*D for x in p[f]]; _,w,_,h,pad=frame(f,1); M[AT[f+"_01"]]=turn(h,a)@turn(pad,s); M[AT[f+"_02"]]=turn(HINGE[f+"_02"],b); M[AT[f+"_03"]]=turn(HINGE[f+"_03"],c)
    a,o,r,b,c=[x*t*D for x in p["thumb"]]; _,w,_,h,pad=frame("thumb",1); M[AT["thumb_01"]]=turn(h,a)@turn(pad,-o)@turn(w,r); M[AT["thumb_02"]]=turn(HINGE["thumb_02"],b); M[AT["thumb_03"]]=turn(HINGE["thumb_03"],c)
    r,l=[x*t*D for x in p.get("cup",(0,0))]; M[AT["ring_00"]]=turn(HINGE["ring_00"],r); M[AT["pinky_00"]]=turn(HINGE["pinky_00"],l)
    b,s=[x*t*D for x in p.get("wrist",(0,0))]; M[AT["hand"]]=turn(np.array([1.0,0,0]),b)@turn(np.array([0,0,-1.0]),s); return M
def world(M):
    P,G=[None]*len(NAMES),[None]*len(NAMES)
    for i,p in enumerate(PARENT):
        if p<0: P[i],G[i]=REST[i].copy(),M[i]
        else: P[i]=P[p]+G[p]@(REST[i]-REST[p]); G[i]=G[p]@M[i]
    return np.array(P),np.array(G)
def _hit(o,d):
    """first skin met from o along d"""
    a,b,c=V[T[:,0]],V[T[:,1]],V[T[:,2]]; e1,e2=b-a,c-a; h=np.cross(d,e2); det=(e1*h).sum(1); s=o-a; u=(s*h).sum(1)/det; q=np.cross(s,e1); v=(q@d)/det; t=(e2*q).sum(1)/det; m=(np.abs(det)>1e-9)&(u>=0)&(v>=0)&(u+v<=1)&(t>0.1); return t[m].min() if m.any() else 8.0
BALLS=[]
for f in FINGERS:
    for k in (1,2,3):
        a,w,L,h,pad=frame(f,k)
        for u in ((0.45,0.8) if k==1 else (0.12,0.45,0.8) if k==2 else (0.12,0.42,0.72)):
            c,_,wide,thin=ring(a+w*L*u,w,13 if f!="thumb" else 14); BALLS.append((FINGERS.index(f),k,u,AT[f"{f}_0{k}"],c-REST[AT[f"{f}_0{k}"]],min((wide+thin)/4,9.5)))
for i,(x,b) in enumerate(((22,"hand"),(6,"hand"),(-12,"ring_00"),(-27,"pinky_00"))):
    for y in (28,45,60,72):
        col=V[(np.abs(V[:,1]-y)<5)&(np.abs(V[:,0]-x*(0.75+y/300))<5)]; hi=col[:,2].max(); BALLS.append((9,i,y/80,AT[b],np.array([x*(0.75+y/300),y,hi-9.0])-REST[AT[b]],9.0))
F_,K_,U_,B_=[np.array([b[i] for b in BALLS]) for i in range(4)]; O_=np.array([b[4] for b in BALLS]); RAD=np.array([b[5] for b in BALLS]); I,J=np.triu_indices(len(BALLS),1); ok=F_[I]!=F_[J]; ok&=~((F_[J]==9)&(K_[I]==1)); ok&=~((F_[I]>0)&(F_[J]<9)&(K_[I]==1)&(K_[J]==1)&(np.abs(F_[I]-F_[J])==1)); I,J=I[ok],J[ok]
_spots={}
def _mate(f,g): return [np.array([i for i in range(len(BALLS)) if F_[i]==FINGERS.index(x) and K_[i]>1 and U_[i]>0.3]) for x in (f,g)]
_chain=[("index","middle"),("middle","ring"),("ring","pinky")]
PAIR={"all":[_mate(*c) for c in _chain],"imr":[_mate(*c) for c in _chain[:2]],"mrp":[_mate(*c) for c in _chain[1:]],"mr":[_mate(*_chain[1])],"rp":[_mate(*_chain[2])],"im":[_mate(*_chain[0])]}
def spot(name):
    if name not in _spots:
        f,k,u,face=name.split("/"); k=int(k); u=float(u)
        if f=="palm": x={1:22,2:6,3:-12,4:-27}[k]*(0.75+u*80/300); y=u*80; o=np.array([x,y,8.0]); d=np.array([0,0,1.0]); b=AT[{1:"hand",2:"hand",3:"ring_00",4:"pinky_00"}[k]]; _spots[name]=(b,o+d*_hit(o,d)-REST[b],d)
        else:
            a,w,L,h,pad=frame(f,k); d={"pad":pad,"nail":-pad,"thumb":h,"little":-h,"tip":w,"up":-h,"down":h}[face]   # a finger's hinge points to the thumb's side
            o=a+w*L*u; b=AT[f"{f}_0{k}"]; _spots[name]=(b,o+unit(d)*_hit(o,unit(d))-REST[b],unit(d))
    return _spots[name]
def where(name,P,G): b,o,d=spot(name); return P[b]+G[b]@o,G[b]@d
LOW=dict(finger=[-24,-14,-4,-6],thumb=[-24,-18,-70,-12,-12]); HIGH=dict(finger=[96,17,114,72],thumb=[56,60,36,62,82])
def solve(spec):
    base={f:list(map(float,spec[f])) for f in FINGERS}; free=["thumb"]+spec.get("free","").split(); x0=np.concatenate([base[f] for f in free]); kinds=["thumb" if f=="thumb" else "finger" for f in free]
    lo=np.concatenate([LOW[k] for k in kinds]); hi=np.concatenate([HIGH[k] for k in kinds]); soft=np.concatenate([[0.05,0.05,0.05,0.05,0.05] if k=="thumb" else spec.get("keep",[0.12,0.5,0.12,0.12]) for k in kinds])*spec.get("hold",1.0)
    def pose(x):
        p={**base,**{k:spec[k] for k in ("cup","wrist") if k in spec}}; n=0
        for f in free: m=len(p[f]); p[f]=list(x[n:n+m]); n+=m
        return p
    def cost(x):
        P,G=world(rows({**pose(x),"wrist":(0,0)})); out=[(x-x0)*soft]
        for a,b,*o in spec.get("touch",[]):
            (pa,na),(pb,nb)=where(a,P,G),where(b,P,G); gap=o[0] if o else -1.0; out.append((pa-pb-nb*gap)*2.0); out.append((na+nb)*(o[1] if len(o)>1 else 2.0))
        for a,b,*w in spec.get("at",[]): out.append((where(a,P,G)[0]-np.array(b,float))*(w[0] if w else 1.2))
        for n,x,w in spec.get("joint",[]): out.append((P[AT[n]]-np.array(x,float))*w)
        for a,d,*o in spec.get("aim",[]): f,k=a.split("/"); w=frame(f,int(k))[1]; out.append((G[AT[f"{f}_0{k}"]]@w-unit(np.array(d,float)))*(o[0] if o else 8))
        for a,d,*o in spec.get("face",[]): out.append((where(a,P,G)[1]-unit(np.array(d,float)))*(o[0] if o else 6))
        c=P[B_]+np.einsum("nij,nj->ni",G[B_],O_); d=np.linalg.norm(c[I]-c[J],axis=1)
        for m,n in PAIR.get(spec.get("hug",""),[]): out.append(((np.linalg.norm(c[m]-c[n],axis=1)-(RAD[m]+RAD[n]-1.0))*0.8))    # curled fingers lie side by side
        for f in spec.get("rest","").split():                                  # the fingertip lies on the palm
            m=np.flatnonzero((F_==FINGERS.index(f))&(K_==3)&(U_==0.72))[0]; q=np.flatnonzero(F_==9); e=np.linalg.norm(c[q]-c[m],axis=1)-RAD[q]-RAD[m]; out.append(np.atleast_1d((e.min()+0.8)*1.5))
        out.append(np.maximum(0,RAD[I]+RAD[J]-spec.get("press",1.6)-d)*spec.get("solid",2.4)); return np.concatenate(out)
    rng=np.random.default_rng(5); tries=[np.clip(x0,lo+.1,hi-.1)]+[np.r_[np.clip(x0[:5]+rng.normal(0,1,5)*np.array([16,14,26,16,18]),lo[:5]+.1,hi[:5]-.1),np.clip(x0[5:],lo[5:]+.1,hi[5:]-.1)] for _ in range(22)]
    r=min((least_squares(cost,t,bounds=(lo,hi),x_scale=10,max_nfev=120) for t in tries),key=lambda r:r.cost); p=pose(r.x); P,G=world(rows({**p,"wrist":(0,0)})); miss=[round(float(np.linalg.norm(where(a,P,G)[0]-where(b,P,G)[0])),1) for a,b,*_ in spec.get("touch",[])]
    c=P[B_]+np.einsum("nij,nj->ni",G[B_],O_); return p,miss,float((RAD[I]+RAD[J]-np.linalg.norm(c[I]-c[J],axis=1)).max())
FIST=dict(index=[86,5,97,26],middle=[88,0,99,26],ring=[90,-5,98,26],pinky=[86,-12,95,26],cup=[5,11])
def fist(**k): return {**FIST,**k}
UP=dict(index=[-12,0,3,3],middle=[-13,0,3,3],ring=[-12,0,4,3],pinky=[-10,0,4,3])
# where the thumb goes, read off the photos
over=dict(thumb=[34,46,-60,24,30],touch=[["thumb/3/0.66/pad","middle/2/0.38/nail",-1.0,1.5]],aim=[["thumb/3",[-0.86,0.50,0.08],7]],solid=5)                     # S, Z: across index and middle
hook=dict(thumb=[25,34,-45,30,40],touch=[["thumb/3/0.62/pad","index/2/0.22/nail",-1.0,2.0]],aim=[["thumb/3",[-0.80,0.58,0.05],8]])                      # I, J: only over the index finger
hold=dict(thumb=[40,30,-60,10,25],touch=[["thumb/3/0.72/pad","ring/2/0.30/nail",-1.0,2.2]],aim=[["thumb/3",[-0.55,0.82,0.10],5]])                       # H, R, U, V: holds the ring finger down
def specs():
    tight=dict(index=[89,3,99,44],middle=[90,0,101,44],ring=[92,-4,99,44],pinky=[89,-9,97,42],cup=[5,11])
    return {
    "FIST":fist(thumb=[0,0,0,0,0],free="index middle ring pinky",hug="all",press=2.0,rest="index middle ring pinky",keep=[0.7,0.5,0.10,0.20]),
    "A":fist(thumb=[8,4,10,4,2],at=[["thumb/3/0.92/tip",[43,97,35]]],touch=[["thumb/3/0.02/little","index/2/0.15/thumb",-0.8,0.4]],aim=[["thumb/3",[0.10,0.98,0.20],8]],face=[["thumb/3/0.6/pad",[-0.62,0,0.78],4]]),
    "B":dict(index=[-9,9,3,3],middle=[-10,0,3,3],ring=[-9,-10,4,3],pinky=[-7,-20,4,3],thumb=[35,25,-50,30,30],joint=[["thumb_02",[29,47,24],0.3],["thumb_03",[11,65,28],0.6]],at=[["thumb/3/0.95/tip",[-9,87,22]]],face=[["thumb/3/0.6/nail",[-0.1,0.25,0.96],5]]),
    "C":dict(index=[22,6,40,26],middle=[24,0,42,26],ring=[24,-7,42,26],pinky=[22,-15,40,26],thumb=[0,46,-45,4,14],aim=[["thumb/3",[-0.02,0.42,0.90],8]],hold=2.5),
    "D":dict(index=[-8,2,3,3],middle=[52,2,52,42],ring=[50,-4,58,46],pinky=[46,-12,52,42],thumb=[20,48,-55,2,4],aim=[["thumb/3",[-0.12,0.26,0.95],10]],touch=[["thumb/3/0.80/pad","middle/3/0.93/tip",-0.8,0.7]],face=[["thumb/3/0.6/pad",[-0.25,0.95,-0.2],3]],free="middle ring pinky",at=[["ring/3/0.95/tip",[2,75,68],0.7],["pinky/3/0.95/tip",[-7,68,58],0.9]],hold=1.0,cup=[4,9]),
    "E":dict(index=[30,5,108,42],middle=[32,0,110,42],ring=[33,-5,108,42],pinky=[34,-13,102,42],thumb=[30,24,-45,30,48],touch=[["thumb/3/0.70/nail","middle/3/0.92/tip",-0.6,1.5]],aim=[["thumb/3",[-0.97,0.22,0.05],8]],face=[["thumb/3/0.6/nail",[0.05,0.85,0.5],4]],cup=[3,6]),
    "F":dict(index=[44,4,66,30],middle=[-4,-1,5,4],ring=[-6,2,5,3],pinky=[-6,11,5,3],thumb=[20,38,-45,10,22],touch=[["thumb/3/0.80/pad","index/3/0.84/pad",-0.8,0.9]],free="index",hold=1.6),
    "POINT":fist(index=[-8,2,4,4],thumb=[14,30,-25,0,4],aim=[["thumb/3",[0.05,1,0.10],10]],at=[["thumb/3/0.6/pad",[29,100,31]]]),
    "G":fist(index=[74,3,4,3],thumb=[10,50,-30,4,2],aim=[["thumb/3",[-0.05,0.22,0.97],14]],face=[["thumb/3/0.6/pad",[-0.25,0.95,0],4]],at=[["thumb/3/0.6/pad",[24,72,80]]]),
    "H":fist(index=[70,8,4,3],middle=[72,-1,4,3],thumb=[40,40,-60,10,20],touch=[["thumb/3/0.75/pad","ring/2/0.15/nail",-1.0,1.5]],aim=[["thumb/3",[-0.72,0.45,0.52],5]]),
    "I":fist(pinky=[-8,-2,4,3],cup=[5,0],thumb=[25,34,-45,20,45],joint=[["thumb_03",[33,63,50],1.0]],at=[["thumb/3/0.95/tip",[9,71,60]]],face=[["thumb/3/0.6/pad",[0.05,-0.45,-0.88],5]],solid=3),
    "K":fist(index=[-8,-2,3,3],middle=[52,2,8,5],thumb=[8,28,10,4,8],touch=[["thumb/3/0.78/pad","middle/1/0.52/thumb",-0.8,1.0]],aim=[["thumb/3",[-0.14,0.90,0.40],5]]),
    "L":fist(index=[-9,-1,3,3],thumb=[-24,0,0,-8,-8],aim=[["thumb/3",[0.93,0.34,0.10],20]],hold=0.6),
    "M":dict(index=[58,5,94,30],middle=[60,0,96,30],ring=[60,-6,94,30],pinky=[76,-12,98,30],cup=[3,8],thumb=[40,30,-45,16,14],at=[["thumb/3/0.95/tip",[-17,70,31]]],aim=[["thumb/3",[-0.86,0.50,0.0],5]],free="index middle ring",hold=1.5,press=2.6),
    "N":dict(index=[78,5,58,34],middle=[77,0,58,34],ring=[90,-6,97,27],pinky=[87,-12,95,27],cup=[5,11],thumb=[34,30,-40,14,12],joint=[["thumb_02",[22,46,36],0.4],["thumb_03",[9,71,47],1.4]],at=[["thumb/3/0.95/tip",[-16,87,49],1.8]],face=[["thumb/3/0.6/nail",[-0.3,0.5,0.8],3]],free="index middle",hold=5,press=3,solid=2),
    "O":dict(index=[42,6,58,34],middle=[44,0,58,36],ring=[42,-6,58,36],pinky=[36,-14,52,36],thumb=[24,44,-50,14,34],touch=[["thumb/3/0.86/pad","index/3/0.88/pad",-0.8,0.6],["thumb/3/0.92/pad","middle/3/0.9/pad",-0.6,0.2]],at=[["ring/3/0.95/tip",[1,70,70],1.0],["pinky/3/0.95/tip",[-9,66,64],1.2]],free="index middle ring pinky",cup=[5,12],hold=1.6),
    "R":fist(index=[3,17,8,5],middle=[-13,-15,5,4],**hold),
    "S":dict(**tight,thumb=[30,30,-55,25,45],joint=[["thumb_02",[38,38,37],0.3],["thumb_03",[23,61,56],1.0]],at=[["thumb/3/0.95/tip",[-6,71,60]]],face=[["thumb/3/0.6/pad",[0.05,-0.35,-0.93],5]],solid=3),
    "T":dict(index=[62,-9,92,30],middle=[91,3,98,27],ring=[91,-4,98,26],pinky=[87,-11,95,26],cup=[5,11],thumb=[24,24,-30,4,4],at=[["thumb/3/0.97/tip",[15,101,28]]],aim=[["thumb/3",[-0.15,0.98,0.10],7]],free="index",hold=2,press=2.6),
    "U":fist(index=[-9,9,3,3],middle=[-10,-2,3,3],**hold),
    "V":fist(index=[-9,-6,3,3],middle=[-10,8,3,3],**hold),
    "W":fist(index=[-9,-6,3,3],middle=[-10,1,3,3],ring=[-8,8,4,3],pinky=[58,-2,84,30],thumb=[34,24,-40,10,15],at=[["thumb/3/0.95/tip",[-10,82,45],1.6],["pinky/3/0.95/tip",[-3,53,32],2.5]],joint=[["thumb_03",[5,59,42],1.5],["pinky_02",[-28,78,38],0.4]],face=[["thumb/3/0.6/nail",[-0.1,0.2,0.97],5]],free="pinky",keep=[0.03,0.1,0.03,0.1],cup=[5,16],solid=1.0),
    "X":fist(index=[-2,2,86,40],thumb=[14,18,0,12,14],touch=[["thumb/3/0.45/pad","middle/2/0.10/thumb",-1.0,1.5]],aim=[["thumb/3",[-0.05,0.97,0.22],5]]),
    "Y":fist(pinky=[-6,9,5,3],thumb=[-24,0,0,-8,-8],aim=[["thumb/3",[0.88,0.46,0.10],16]],cup=[5,0],hold=0.6),
    "Z":fist(index=[-8,0,3,3],thumb=[30,30,-55,25,45],joint=[["thumb_02",[38,38,37],0.3],["thumb_03",[23,58,56],1.0]],at=[["thumb/3/0.95/tip",[-5,68,60]]],face=[["thumb/3/0.6/pad",[0.05,-0.35,-0.93],5]],solid=3),
    "ILY":fist(index=[-9,-3,3,3],pinky=[-7,8,4,3],thumb=[-24,0,0,-8,-8],aim=[["thumb/3",[0.90,0.42,0.10],16]],cup=[5,0],hold=0.6),
    "OPEN":dict(index=[-6,0,2,2],middle=[-6,0,2,2],ring=[-6,2,2,2],pinky=[-5,4,3,2],thumb=[-8,2,0,-4,-4],hold=8),
    "REST":dict(index=[12,3,26,12],middle=[15,0,28,13],ring=[18,-3,30,14],pinky=[19,-7,28,13],thumb=[4,16,-14,8,12],hold=8),
    }
SAME={"J":"I","P":"K","Q":"G"}
ARM={"A":[-6,0],"C":[46,0],"D":[22,0],"G":[180,34,0,-34],"H":[180,34,0,-34],"K":[30,0],"O":[66,0],"P":[84,14,74,0],"Q":[80,30,80,0],"S":[-6,0],"X":[58,0],"REST":[10,0]}
if __name__=="__main__":
    import sys as _s, os
    want=[a for a in _s.argv[1:] if a!="FIST"]; out=json.load(open(R+"poses.json")) if want else {}; q=solve(specs()["FIST"])[0]; FIST.update({f:[round(float(a),1) for a in q[f]] for f in FINGERS[1:]}); out["FIST"]={**{k:list(v) for k,v in FIST.items()},"thumb":[0,0,0,0,0]}; print("FIST",FIST)
    for n,s in specs().items():
        if n=="FIST" or (want and n not in want): continue
        p,miss,deep=solve(s); out[n]={k:[round(float(a),1) for a in v] for k,v in p.items()}; print(f"{n:5} touch miss {miss} overlap {deep:.1f} thumb {out[n]['thumb']}",{k:out[n][k] for k in s.get("free","").split()},flush=True)
    json.dump(out,open(R+"poses.json","w"))

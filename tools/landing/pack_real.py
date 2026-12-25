"""Packs the hand for the browser: shape, skin, and for every letter its flesh and its light."""
import json, os, shutil, sys, numpy as np, cv2
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
L="C:/AI PROJECT/signbridge-landing"; R=L+"/.build/real/"; OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True); D=np.pi/180
old=L+"/.build/old_hand"; os.makedirs(old,exist_ok=True); now=L+"/src/sign_bridge/ui/static/landing"
for f in ("hand.json","hand.bin"):
    if not os.path.exists(f"{old}/{f}"): shutil.copyfile(f"{now}/{f}",f"{old}/{f}")
o=json.load(open(old+"/hand.json")); ob=open(old+"/hand.bin","rb").read()
sk=json.load(open(R+"skeleton.json")); names=list(sk["bones"]); first=sk["bones"][names[0]]; print("bone entry",first)
def head(b):
    return next(x for x in b if isinstance(x,list) and len(x)==3)
rest=np.array([head(sk["bones"][n]) for n in names],float); mm=0.001 if np.abs(rest).max()>2 else 1.0; rest*=mm
def par(n):
    if n=="lowerarm": return -1
    f,_,k=n.partition("_")
    if n=="hand": return 0
    if k in("00",): return 1
    if k=="01": return names.index(f+"_00") if f+"_00" in names else 1
    return names.index(f"{f}_{int(k)-1:02d}")
parent=[par(n) for n in names]; print({n:(sk["bones"][n][0],names[parent[i]] if parent[i]>=0 else None) for i,n in enumerate(names)}); tips={k:(np.array(v,float).reshape(-1)[:3]*mm).round(5).tolist() for k,v in sk["tips"].items()}
z=np.load(R+"source.npz"); pg=np.load(R+"page.npz"); used,quads,vert,uv=pg["used"],pg["quads"],pg["vert"],pg["uv"]; W=np.load(R+"weights_new.npy")[used]
top=np.argsort(-W,1)[:,:4]; w4=np.take_along_axis(W,top,1); w4=np.round(w4/w4.sum(1,keepdims=True)*255).astype(np.uint8)
unit=0.26; q16=lambda v:np.round(np.clip(v/unit,-1,1)*32767).astype(np.int16)
parts={}; blob=b""
def add(k,a,width):
    global blob
    while len(blob)%4: blob+=b"\0"
    parts[k]=[len(blob),int(a.size),width]; blob+=a.tobytes()
add("rest",q16(z["verts"][used]),3); add("vert",vert.astype(np.uint16),1); add("uv",np.round(np.c_[uv[:,0],1-uv[:,1]]*65535).astype(np.uint16),2); add("quads",quads.astype(np.uint16),4); add("joints",top.astype(np.uint8),4); add("weights",w4,4)
crowd=["OPEN","FIST","REST","ILY"]; cz=np.load(R+"crowd.npz"); by=lambda f:np.concatenate([f(n) for n in crowd]); code=lambda v,top:np.round(np.sqrt(np.clip(v/top,0,1))*255).astype(np.uint8); one=len(cz["c"])
add("cpos",by(lambda n:q16(cz[n+"_p"])),3); add("cnor",by(lambda n:np.c_[np.round(cz[n+"_n"]*127),np.zeros(one)].astype(np.int8)),4)
add("ccol",by(lambda n:np.c_[code(cz["c"],0.6),np.full(one,255,np.uint8)]),4); add("clit",by(lambda n:np.c_[code(cz[n+"_l"],7.0),code(cz[n+"_g"],0.9)]),4); add("ctri",cz["tri"].astype(np.uint16),1)
# letters: [file, yaw, pitch, lean, wrist bend]
ARM=dict(A=(0,0,-4),C=(52,),D=(34,),G=(100,30),H=(78,30),K=(40,),N=(-6,-12),O=(62,),S=(-6,),X=(62,),POINT=(180,))
ALL="A B C D E F G H I K L M N O R S T U V W X Y Z ILY OPEN REST FIST POINT".split(); letters={}; srgb=lambda x:np.where(x<0.0031308,x*12.92,1.055*np.maximum(x,1e-9)**(1/2.4)-0.055); most=7.0; size=0
for n in ALL+["J","P","Q"]:
    src={"J":"I","P":"K","Q":"G"}.get(n,n); f=np.load(R+f"flesh/{src}.npz"); G=f["G"]; loc=[G[i] if parent[i]<0 else G[parent[i]].T@G[i] for i in range(len(names))]; arm=(list(ARM.get(src,()))+[0,0,0])[:3]; v=f["v"][used]
    if n in "PQ":
        y,lean,bend,tilt=o["letters"][n]["arm"]; arm=[y,0,lean]; b=Rot.from_rotvec([bend*D,0,0]).as_matrix(); wrist=Rot.from_matrix(b).as_quat().round(5).tolist(); far=v[:,1]>-0.02; k=np.clip((v[:,1]+0.012)/0.024,0,1)[:,None]; v=v*(1-k)+(v@b.T)*k
    Ry=Rot.from_euler("y",arm[0]*D).as_matrix(); Rx=Rot.from_euler("x",arm[1]*D).as_matrix(); Rz=Rot.from_euler("z",-arm[2]*D).as_matrix(); s=(v[v[:,1]>-0.012])@(Rx@Rz@Ry).T
    letters[n]=dict(file=src,q=[np.round(Rot.from_matrix(m).as_quat(),5).tolist() for m in loc],arm=arm,box=[round(float(min(s[:,0].min(),-0.037)),4),round(float(max(s[:,0].max(),0.041)),4),round(float(s[:,1].min()),4),round(float(s[:,1].max()),4)])
    if n in "PQ": letters[n].update(wrist=wrist,light=n)
    if n=="J": continue
    a=b"" if n in "PQ" else q16(f["v"][used]).tobytes()+np.round(np.clip(f["loose"][used],0,1)*127).astype(np.uint8).tobytes()
    if a: open(f"{OUT}/{n}.bin","wb").write(a)
    l=np.nan_to_num(np.load(R+f"baked/light_{n}.npy")); l=cv2.GaussianBlur(l,(0,0),0.75); im=np.round(np.clip(srgb(np.clip(l/most,0,1)),0,1)*255).astype(np.uint8); g=np.nan_to_num(np.load(R+f"baked/gloss_{n}.npy")).mean(2); g=cv2.GaussianBlur(np.minimum(g,1.2),(0,0),1.5); ga=np.clip(np.round(np.sqrt(np.clip(g/0.9,0,1))*63)*4,4,252).astype(np.uint8); Image.fromarray(np.dstack([im,ga])).save(f"{OUT}/{n}.webp",quality=84,alpha_quality=80,method=6,exact=True); size+=os.path.getsize(f"{OUT}/{n}.webp")+len(a)
print("letters",len(letters),size//1024,"KB; tallest",max(l["box"][3] for l in letters.values()),{k:letters[k]["box"] for k in "SIGNBRDEHPQ"})
open(OUT+"/hand.bin","wb").write(blob)
# the skin
S=np.load(R+"baked/skin.npz"); mid=S["colour_mid"]; has=(mid.sum(2)>1e-4).astype(np.uint8)
def fill(a):                                                             # colour runs on past the edges of every piece
    a=a.copy(); k=has.copy(); K=np.ones((3,3),np.float32)
    for _ in range(14):
        n=cv2.filter2D(k.astype(np.float32),-1,K,borderType=cv2.BORDER_CONSTANT); b=cv2.filter2D(np.where(k[...,None]>0,a,0) if a.ndim==3 else np.where(k>0,a,0),-1,K,borderType=cv2.BORDER_CONSTANT); g=(k==0)&(n>0); a[g]=b[g]/(n[g][:,None] if a.ndim==3 else n[g]); k[g]=1
    m=a[k>0].mean(0); a[k==0]=m; return a
def grey(a,lo,hi,px,name,q):
    a=fill(a); a=cv2.resize(a,(px,px),interpolation=cv2.INTER_AREA) if px!=a.shape[0] else a; Image.fromarray(np.round(np.clip((a-lo)/(hi-lo),0,1)*255).astype(np.uint8)).save(f"{OUT}/{name}.webp",quality=q,method=6)
c=cv2.resize(fill(mid),(1536,1536),interpolation=cv2.INTER_AREA); Image.fromarray(np.round(np.clip(srgb(c),0,1)*255).astype(np.uint8)).save(OUT+"/colour.webp",quality=88,method=6)
tone=np.log(np.maximum(fill(mid),1e-4)/np.maximum(fill(S["colour_dark"]),1e-4)); up=np.log(np.maximum(S["colour_light"][has>0],1e-4)/np.maximum(mid[has>0],1e-4)); print("tone mid/dark",tone[has>0].mean(0).round(3),tone[has>0].std(0).round(3),"light/mid",up.mean(0).round(3)); t=cv2.resize(tone.astype(np.float32),(256,256),interpolation=cv2.INTER_AREA); Image.fromarray(np.round(np.clip(t/2.5,0,1)*255).astype(np.uint8)).save(OUT+"/tone.webp",quality=90,method=6)
grey(S["relief"],-0.06,0.10,2048,"relief",80); grey(S["folds"],-0.14,0.16,1024,"folds",85); grey(S["rough"],0,1,1024,"rough",80)
# the approved film look, as numbers for the shader
a=np.load(R+"film.npy").reshape(-1,3); want=cv2.imread(R+"film.png",cv2.IMREAD_UNCHANGED)[...,2::-1].reshape(-1,3).astype(float)/65535
A=np.array([[0.6274,0.3293,0.0433],[0.0691,0.9195,0.0113],[0.0164,0.0880,0.8956]]); Bk=np.array([[1.6605,-0.5876,-0.0728],[-0.1246,1.1329,-0.0083],[-0.0182,-0.1006,1.1187]])
I=np.array([[0.856627153315983,0.137318972929847,0.11189821299995],[0.0951212405381588,0.761241990602591,0.0767994186031903],[0.0482516061458583,0.101439036467562,0.811302368396859]]).T.T
Oi=np.array([[1.1271005818144368,-0.1413297634984383,-0.14132976349843826],[-0.11060664309660323,1.157823702216272,-0.11060664309660294],[-0.016493938717834573,-0.016493938717834257,1.2519364065950405]])
def film(p,x):
    gain,con,piv,sat=p; c=np.log2(np.maximum((x*gain)@A.T@I,1e-10)); c=np.clip((c+12.47393)/16.5,0,1); c=np.clip((c-piv)*con+piv,0,1); x2=c*c; x4=x2*x2; c=15.5*x4*x2-40.14*x4*c+31.96*x4-6.868*x2*c+0.4298*x2+0.1191*c-0.00232
    c=np.maximum(c@Oi,0)**2.2; c=np.clip(c@Bk.T,0,1); y=(c@[0.2126,0.7152,0.0722])[:,None]; return np.clip(srgb(np.clip(y+(c-y)*sat,0,1)),0,1)
r=least_squares(lambda p:(film(p,a)-want).ravel(),[1.13,1.2,0.5,1.0]); e=np.abs(film(r.x,a)-want); print("film",r.x.round(4),"error mean",e.mean().round(4),"95%",np.percentile(e,95).round(4))
json.dump(dict(bones=names,parent=parent,rest=rest.round(5).tolist(),tips=tips,unit=unit,most=most,points=len(used),film=r.x.round(4).tolist(),crowd=crowd,parts=parts,letters=letters),open(OUT+"/hand.json","w"),separators=(",",":"))
print({f:os.path.getsize(f"{OUT}/{f}")//1024 for f in sorted(os.listdir(OUT)) if len(f)>7})

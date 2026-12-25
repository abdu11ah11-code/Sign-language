"""The right hand of the character at full quality, in the page's hand space (wrist at the origin, forearm up, palm to the viewer)."""
import sys, json, pathlib
import numpy as np
I=pathlib.Path("../signbridge-instructor"); L=pathlib.Path("../signbridge-landing")
sys.path.insert(0,str(I/"tools/instructor/avatar")); sys.argv=["x",str(I/".build/vitruvian"),str(I/".build/avatar"),str(L/".build/real/none")]
from character import body_shape
from vitruvian import SLOTS, Vitruvian
import importlib.util
spec=importlib.util.spec_from_file_location("b",I/"tools/instructor/avatar/build.py"); b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
body=np.load(b.WORK/"body.npz"); base,slot,quads,uv=body["verts"],body["slot"],body["quads"],body["uv"]
char=Vitruvian(str(b.ROOT),base); shaped,_=body_shape(char); joints=b.skeleton(char,shaped)
W=np.zeros((len(base),len(b.NAMES)))
for n,(i,w) in char.weights("rigify").items():
    if n.startswith("DEF-"): np.add.at(W,(i,b.NAMES.index(b.SKIN[n])),w)
W/=W.sum(1,keepdims=True)
F=("thumb","index","middle","ring","pinky"); BONES=["lowerarm_r","hand_r"]+[f"{f}_0{k}_r" for f in F for k in (1,2,3)]
w17=np.zeros((len(base),17))
for j,n in enumerate(b.NAMES): w17[:,BONES.index(n) if n in BONES else 0]+=W[:,j]
rest={k:b.yup(np.asarray(v)) for k,v in joints.items()}
unit=lambda v:v/np.linalg.norm(v)
wrist,elbow=rest["hand_r"],rest["lowerarm_r"]; ahead,across=unit(rest["middle_01_r"]-wrist),unit(rest["index_01_r"]-rest["pinky_01_r"]); palm=-unit(np.cross(ahead,across)); up=unit(wrist-elbow); face=unit(palm-up*(palm@up)); R=np.stack([np.cross(up,face),up,face])
v=(b.yup(shaped)-wrist)@R.T
tile=np.floor(uv.mean(1)[:,0]).astype(int); skin=np.isin(slot,[SLOTS.index("UDIM.Skin"),SLOTS.index("charmorph_censor")])
side=b.yup(shaped)[:,0]<0
pick=skin&(tile==2)&side[quads].all(1)&(v[quads][:,:,1].min(1)>-0.17)
# only what hangs together with the hand
q=quads[pick]; ids=np.unique(q); back=-np.ones(len(base),int); back[ids]=np.arange(len(ids))
out=dict(verts=v[ids],quads=back[q],uv=uv[pick],weights=w17[ids],ids=ids)
for k in body.files:
    if k.startswith("col_"): out[k]=body[k][ids]
out["ao"]=body["ao"][ids]; out["thick"]=body["thick"][ids]
np.savez(L/".build/real/source.npz",**out)
old=np.load(L/".build/hand/hand.npz"); from scipy.spatial import cKDTree
d,_=cKDTree(out["verts"]).query(old["pos"]); print("verts",len(ids),"quads",len(q),"uv",uv[pick].min((0,1)).round(3),uv[pick].max((0,1)).round(3),"| same place as the page's hand, worst difference mm",round(d.max()*1000,4)); print("y",v[ids][:,1].min().round(3),v[ids][:,1].max().round(3))

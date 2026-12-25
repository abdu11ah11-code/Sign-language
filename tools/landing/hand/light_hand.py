"""The light hand for crowds: the same flesh with far fewer points, its colour, light and shine kept at every point. -> crowd.npz"""
import bpy, numpy as np
R=".build/real/"; pg=np.load(R+"page.npz"); used,quads,vert,uv=pg["used"],pg["quads"],pg["vert"],pg["uv"]; out={}; S=np.load(R+"baked/skin.npz"); C=S["colour_mid"]
F={n:np.load(R+f"flesh/{n}.npz")["v"][used] for n in ("OPEN","FIST","REST","ILY")}
me=bpy.data.meshes.new("h"); me.from_pydata([tuple(p) for p in F["OPEN"]],[],[tuple(int(vert[c]) for c in q) for q in quads]); me.update(); o=bpy.data.objects.new("h",me); bpy.context.scene.collection.objects.link(o)
for n in F: o.shape_key_add(name=n).data.foreach_set("co",F[n].astype(np.float32).ravel()) if n!="OPEN" else o.shape_key_add(name="OPEN")
# which points stay: taken from the open hand, then followed into every pose
o2=bpy.data.objects.new("d",me.copy()); bpy.context.scene.collection.objects.link(o2); o2.shape_key_clear(); d=o2.modifiers.new("d","DECIMATE"); d.ratio=1500/8190; d.use_collapse_triangulate=True
e=o2.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); P=np.array([v.co for v in e.vertices]); T=np.array([p.vertices for p in e.polygons]); print("points",len(P),"triangles",len(T))
from mathutils.bvhtree import BVHTree; from mathutils import Vector
tri=np.array([t for q in quads for t in ((q[0],q[1],q[2]),(q[0],q[2],q[3]))]); tv=vert[tri]; B=BVHTree.FromPolygons([tuple(p) for p in F["OPEN"]],[tuple(map(int,t)) for t in tv]); W=np.zeros((len(P),3)); K=np.zeros(len(P),int)
for i,p in enumerate(P):
    c,_,k,_=B.find_nearest(Vector(p)); a,b,cc=F["OPEN"][tv[k]]; v0,v1,v2=b-a,cc-a,np.array(c)-a; d00,d01,d11,d20,d21=v0@v0,v0@v1,v1@v1,v2@v0,v2@v1; z=max(d00*d11-d01*d01,1e-18); v=(d11*d20-d01*d21)/z; w=(d00*d21-d01*d20)/z; W[i]=1-v-w,v,w; K[i]=k
UV=(uv[tri[K]]*W[...,None]).sum(1); out["tri"]=T
def at(a):
    n=a.shape[0]; x,y=(UV[:,0]*n).astype(int).clip(1,n-2),((1-UV[:,1])*n).astype(int).clip(1,n-2); r=max(1,n//256); return np.mean([a[(y+j).clip(0,n-1),(x+i).clip(0,n-1)] for i in (-r,0,r) for j in (-r,0,r)],0)
c=at(C)
for n in F:
    p=(F[n][tv[K]]*W[...,None]).sum(1); N=np.zeros_like(p); f=np.cross(p[T[:,1]]-p[T[:,0]],p[T[:,2]]-p[T[:,0]]); [np.add.at(N,T[:,k],f) for k in range(3)]; N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12)
    out[n+"_p"],out[n+"_n"]=p,N; out[n+"_l"]=at(np.nan_to_num(np.load(R+f"baked/light_{n}.npy"))); out[n+"_g"]=at(np.nan_to_num(np.load(R+f"baked/gloss_{n}.npy"))).mean(-1)
out["c"]=c; np.savez(R+"crowd.npz",**out); print({k:v.shape for k,v in out.items()}, "colour",c.mean(0).round(3),"light",out["OPEN_l"].mean(0).round(2))

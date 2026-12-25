"""final.py -- file.npz W H samples melanin exposure height key:yaw/pitch/roll=name ...   the approved look (grade.py) at full quality"""
import sys, math, numpy as np
sys.path.insert(0,".build/real"); import skin_scene as S, bpy
from mathutils import Matrix
a=sys.argv[sys.argv.index("--")+1:]; z=np.load(S.REAL+"/"+a[0]); src=np.load(S.REAL+"/source.npz"); W,H,N=int(a[1]),int(a[2]),int(a[3]); mel,expo,tall=map(float,a[4:7])
SET={"Physical Melanin LUT Blend":1.0,"Hemoglobin Fraction":1.0,"Hue":0.5,"Saturation":1.12,"Value":1.0,"Global Bump Strength":1.35,"Micro Bump Strength":1.2,"Roughness Multiplier":1.0,"Subsurface Scale Multiplier":0.8,"Age Height Multiplier":1.0,"Estrogen":0.0,"Melanin Fraction":mel}
s=S.start((W,H),N); s.view_settings.look="AgX - Medium High Contrast"; m=S.folds(S.materials(SET))
S.area((0.60,-0.62,0.66),(0.36,0.36),62,(1.0,0.90,0.78)); S.area((-0.50,0.42,0.30),(0.22,0.8),30,(0.80,0.87,1.0)); S.area((-0.9,-0.8,0.05),(0.9,0.9),8,(1.0,0.95,0.90))
w=bpy.data.worlds.new("w"); s.world=w; w.use_nodes=True; b=w.node_tree.nodes["Background"]; b.inputs[0].default_value=(0.62,0.62,0.74,1); b.inputs[1].default_value=0.55
cam=S.camera(center=(0.0,0.075,0),height=tall,dist=1.6); s.view_settings.exposure=expo; o=None
for k in a[7:]:
    k,_,name=k.partition("="); key,_,v=k.partition(":"); yaw,pitch,roll=(list(map(float,v.split("/")))+[0,0,0])[:3]
    if o: bpy.data.objects.remove(o)
    o=S.hand(src,z[key],m,name=key,level=4); S.loose(o,z["loose_"+key]); T=Matrix.Rotation(math.radians(-roll),4,"Y")@Matrix.Rotation(math.radians(pitch),4,"X")@Matrix.Rotation(math.radians(yaw),4,"Z")@Matrix.Rotation(math.pi/2,4,"X"); o.matrix_world=T
    P=np.array(z[key]); P=P[P[:,1]>-0.05]; P=(np.array(T)[:3,:3]@P.T).T; lo,hi=P.min(0),P.max(0); cam.location=((lo[0]+hi[0])/2,-1.6,hi[2]+tall*0.045-tall/2)
    s.render.filepath=f"{S.REAL}/final_{name}.png"; bpy.ops.render.render(write_still=True); print("RENDERED",key,name,flush=True)

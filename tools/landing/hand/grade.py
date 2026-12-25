"""name:melanin:look ... one large picture each, warmer and with more shape in the light"""
import sys, math, numpy as np
sys.path.insert(0,".build/real"); import skin_scene as S, bpy
from pose import posed
src=np.load(S.REAL+"/source.npz")
SET={"Physical Melanin LUT Blend":1.0,"Hemoglobin Fraction":1.0,"Hue":0.5,"Saturation":1.12,"Value":1.0,"Global Bump Strength":1.35,"Micro Bump Strength":1.2,"Roughness Multiplier":1.0,"Subsurface Scale Multiplier":0.8,"Age Height Multiplier":1.0,"Estrogen":0.0}
for a in sys.argv[sys.argv.index("--")+1:]:
    name,mel,expo=a.split(":"); s=S.start((1500,1800),256); s.view_settings.look="AgX - Medium High Contrast"; m=S.materials({**SET,"Melanin Fraction":float(mel)}); v=posed(src,name); S.hand(src,v,m,level=4)
    S.area((0.60,-0.62,0.66),(0.36,0.36),62,(1.0,0.90,0.78)); S.area((-0.50,0.42,0.30),(0.22,0.8),30,(0.80,0.87,1.0)); S.area((-0.9,-0.8,0.05),(0.9,0.9),8,(1.0,0.95,0.90))
    w=bpy.data.worlds.new("w"); s.world=w; w.use_nodes=True; b=w.node_tree.nodes["Background"]; b.inputs[0].default_value=(0.62,0.62,0.74,1); b.inputs[1].default_value=0.55
    k=v[v[:,1]>-0.045]; lo,hi=k.min(0),k.max(0); h=max((hi[1]+0.045)*1.10,(hi[0]-lo[0])*1.2*1.12); S.camera(center=((lo[0]+hi[0])/2,hi[1]*1.05-h/2,0),height=h); s.view_settings.exposure=float(expo)
    s.render.filepath=f"{S.REAL}/grade_{name}_{mel}.png"; bpy.ops.render.render(write_still=True); print("RENDERED",a)

"""bake.py -- skin            : the approved skin as pictures for the page (colour of light, middle and dark skin, roughness, relief, joint folds)
   bake.py -- light KEY:yaw/pitch/lean ... : the approved light on the hand in each handshape, as the page's arm holds it"""
import sys, os, math, time, numpy as np
sys.path.insert(0,".build/real"); import skin_scene as S, bpy
from mathutils import Matrix
a=sys.argv[sys.argv.index("--")+1:]; pg=np.load(S.REAL+"/page.npz"); src=np.load(S.REAL+"/source.npz"); OUT=S.REAL+"/baked"; os.makedirs(OUT,exist_ok=True)
SET={"Physical Melanin LUT Blend":1.0,"Hemoglobin Fraction":1.0,"Hue":0.5,"Saturation":1.12,"Value":1.0,"Global Bump Strength":1.35,"Micro Bump Strength":1.2,"Roughness Multiplier":1.0,"Subsurface Scale Multiplier":0.8,"Age Height Multiplier":1.0,"Estrogen":0.0,"Melanin Fraction":0.55}
def mesh(verts,mat,level,name="hand"):
    """The same quads as on the page. First the skin's own layout, then the page's, which is baked into."""
    used,q,vert,keep=pg["used"],pg["quads"],pg["vert"],pg["keep"]; me=bpy.data.meshes.new(name); me.from_pydata([tuple(p) for p in verts[used]],[],[tuple(int(i) for i in f) for f in vert[q]]); me.update()
    u=me.uv_layers.new(name="VitruvianUV_UDIM"); u.data.foreach_set("uv",src["uv"][keep].reshape(-1).astype(np.float32)); w=me.uv_layers.new(name="page"); w.data.foreach_set("uv",pg["uv"][q].reshape(-1).astype(np.float32)); me.uv_layers.active=me.uv_layers["page"]; me.uv_layers["VitruvianUV_UDIM"].active_render=True
    for k in src.files:
        if k.startswith("col_"): c=me.color_attributes.new(name=k[4:],type="FLOAT_COLOR",domain="POINT"); c.data.foreach_set("color",np.c_[src[k][used],np.ones(len(used))].astype(np.float32).ravel())
    for p in me.polygons: p.use_smooth=True
    me.materials.append(mat); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o); s=o.modifiers.new("fine","SUBSURF"); s.levels=s.render_levels=level; s.uv_smooth="NONE"; s.boundary_smooth="ALL"; return o
def target(m,size,float_=True):
    im=bpy.data.images.new("t",size,size,float_buffer=float_,is_data=True); n=m.node_tree.nodes.new("ShaderNodeTexImage"); n.image=im; m.node_tree.nodes.active=n; return im
def run(o,kind,im,margin=10,**k):
    bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active=o; bpy.ops.object.bake(type=kind,margin=margin,margin_type="EXTEND",use_clear=True,target="IMAGE_TEXTURES",**k)
    px=np.empty(im.size[0]*im.size[1]*4,np.float32); im.pixels.foreach_get(px); return px.reshape(im.size[1],im.size[0],4)[::-1]     # first row on top
s=S.start((64,64),16); s.render.bake.use_pass_color=False; s.render.bake.margin=10
rest=src["verts"]
if a[0]=="skin":
    N=int(a[1]) if len(a)>1 else 2048; m=S.folds(S.materials(SET)); o=mesh(rest,m,4); S.loose(o,np.ones(len(pg["used"]))); t=m.node_tree; out=t.nodes["Material Output"]; im=target(m,N); s.cycles.samples=8; s.cycles.use_denoising=False
    mel=[n for n in bpy.data.node_groups["CharMorphSettings"].nodes if n.bl_idname=="ShaderNodeValue" and (n.label or n.name)=="Melanin Fraction"][0]
    g=[x for x in t.nodes if x.bl_idname=="ShaderNodeGroup" and "BSDF" in x.outputs][0].node_tree; p=[x for x in g.nodes if x.bl_idname=="ShaderNodeBsdfPrincipled"][0]
    surf=out.inputs["Surface"].links[0].from_socket; dis=out.inputs["Displacement"].links[0].from_socket; em=t.nodes.new("ShaderNodeEmission"); res={}
    # the relief: how far the skin is pushed out along its normal (the folds of the joints apart)
    add=dis.node; base,fold=add.inputs[0].links[0].from_socket,add.inputs[1].links[0].from_socket; geo=t.nodes.new("ShaderNodeNewGeometry"); dot=t.nodes.new("ShaderNodeVectorMath"); dot.operation="DOT_PRODUCT"; t.links.new(geo.outputs["Normal"],dot.inputs[1]); t.links.new(dot.outputs["Value"],em.inputs["Color"])
    for l in list(out.inputs["Displacement"].links): t.links.remove(l)
    t.links.new(em.outputs[0],out.inputs["Surface"]); em.inputs["Strength"].default_value=1000.0
    for name,sock in (("relief",base),("folds",fold)): t.links.new(sock,dot.inputs[0]); res[name]=run(o,"EMIT",im)[...,0].copy(); print(name,res[name].min(),res[name].max(),flush=True)
    # colour and roughness, sent straight out of the skin's own nodes
    e2=g.nodes.new("ShaderNodeEmission"); go=[x for x in g.nodes if x.bl_idname=="NodeGroupOutput"][0]; k=[i for i in go.inputs if i.name=="BSDF"][0]; t.links.new(surf,out.inputs["Surface"])
    def send(sock):
        g.links.new(sock,e2.inputs["Color"]); g.links.new(e2.outputs[0],k); return run(o,"EMIT",im)[...,:3].copy()
    r=p.inputs["Roughness"]; 
    if r.is_linked: res["rough"]=send(r.links[0].from_socket)[...,0]
    for tone,v in (("light",0.18),("mid",0.55),("dark",1.0)): mel.outputs[0].default_value=v; res["colour_"+tone]=send(p.inputs["Base Color"].links[0].from_socket); print(tone,res["colour_"+tone].reshape(-1,3).mean(0),flush=True)
    print({i.name:(i.default_value if isinstance(i.default_value,float) else "") for i in p.inputs if hasattr(i,"default_value") and not i.is_linked}); np.savez(OUT+"/skin.npz",**{k:v.astype(np.float32) for k,v in res.items()})
else:
    N=int(a[1]); m=S.materials({**SET,"Global Bump Strength":0.0,"Micro Bump Strength":0.0}); im=target(m,N); s.cycles.samples=int(a[2]); s.cycles.use_denoising=False; s.cycles.use_adaptive_sampling=False
    mir=-1 if "mirror" in a else 1
    for loc,size,power,col in (((0.60,-0.62,0.66),(0.36,0.36),62,(1.0,0.90,0.78)),((-0.50,0.42,0.30),(0.22,0.8),30,(0.80,0.87,1.0)),((-0.9,-0.8,0.05),(0.9,0.9),8,(1.0,0.95,0.90))): S.area((loc[0]*mir,loc[1],loc[2]),size,power,col)
    w=bpy.data.worlds.new("w"); s.world=w; w.use_nodes=True; b=w.node_tree.nodes["Background"]; b.inputs[0].default_value=(0.62,0.62,0.74,1); b.inputs[1].default_value=0.55
    # the cuff shades the wrist
    n=48; vs,fs=[],[]
    for j,(y,r) in enumerate(((-0.006,0.0085),(-0.016,0.0052),(-0.020,0.0135),(-0.066,0.0150),(-0.09,0.022),(-0.20,0.028))):
        for i in range(n): t=2*math.pi*i/n; vs.append(((0.0282+r)*math.cos(t)+0.0023,y if j else -0.028,(0.0208+r)*math.sin(t)-0.005))
    for j in range(5): fs+=[(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for i in range(n)]
    cm=bpy.data.materials.new("cuff"); cm.use_nodes=True; cm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value=(0.6,0.42,0.2,1); cm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value=1.0; me=bpy.data.meshes.new("cuff"); me.from_pydata(vs,[],fs); me.update(); me.materials.append(cm); cuff=bpy.data.objects.new("cuff",me); s.collection.objects.link(cuff)
    if a[0]=="gloss": S.camera if False else None; cd=bpy.data.cameras.new("c"); cam=bpy.data.objects.new("c",cd); s.collection.objects.link(cam); cam.location=(0,-3.0,0.07); cam.rotation_euler=(math.pi/2,0,0); s.camera=cam; s.render.bake.view_from="ACTIVE_CAMERA"
    for k in a[3:]:
        if ":" not in k: continue
        t0=time.time(); key,_,v=k.partition(":"); name,_,shape=key.partition("="); shape=shape or name; yaw,pitch,lean=(list(map(float,v.split("/")))+[0,0,0])[:3]; f=S.REAL+f"/flesh/{shape}.npz"; f=f if os.path.exists(f) else S.REAL+f"/flesh/old/{shape}.npz"; o=mesh(np.load(f)["v"],m,2,name)
        T=Matrix.Rotation(math.radians(lean),4,"Y")@Matrix.Rotation(math.radians(pitch),4,"X")@Matrix.Rotation(math.radians(yaw),4,"Z")@Matrix.Rotation(math.pi/2,4,"X"); o.matrix_world=T; cuff.matrix_world=T
        px=run(o,"GLOSSY",im,margin=24,pass_filter={"DIRECT","INDIRECT","COLOR"}) if a[0]=="gloss" else run(o,"DIFFUSE",im,margin=24,pass_filter={"DIRECT","INDIRECT"}); np.save(OUT+f"/{a[0]}_{name}.npy",px[...,:3].astype(np.float32)); bpy.data.objects.remove(o); print("LIGHT",name,round(time.time()-t0,1),"s",np.percentile(px[...,:3],[5,50,95,99.5]).round(3),flush=True)

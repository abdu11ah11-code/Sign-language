"""Shared by the render scripts, runs inside Blender: the hand with the character's own skin, light like on the page."""
import bpy, os, numpy as np, math
ROOT="../signbridge-instructor/.build/vitruvian"; REAL=".build/real"
def start(size=(900,1200), samples=160):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene; s.render.engine="CYCLES"; p=bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type="OPTIX"; p.get_devices()
    for d in p.devices: d.use=d.type=="OPTIX"
    s.cycles.device="GPU"; s.cycles.samples=samples; s.cycles.use_adaptive_sampling=True; s.cycles.adaptive_threshold=0.01; s.cycles.use_denoising=True; s.cycles.denoiser="OPENIMAGEDENOISE"
    s.cycles.max_bounces=10; s.cycles.diffuse_bounces=5; s.cycles.glossy_bounces=3; s.cycles.caustics_reflective=s.cycles.caustics_refractive=False
    s.render.resolution_x,s.render.resolution_y=size; s.render.film_transparent=True; s.view_settings.view_transform="AgX"; s.view_settings.look="None"
    s.render.image_settings.file_format="PNG"; s.render.image_settings.color_mode="RGBA"
    return s
def materials(settings, tile=1003):
    with bpy.data.libraries.load(os.path.join(ROOT,"char.blend")) as (a,b): b.materials=["UDIM.Skin"]
    m=bpy.data.materials["UDIM.Skin"]
    for g in bpy.data.node_groups:
        for n in list(g.nodes):
            if n.bl_idname=="ShaderNodeTexImage" and n.name.startswith("tex_") and g.name=="VitruvianSkin":
                name=n.name[4:].split(".<")[0]; path=os.path.join(ROOT,"textures","4K",f"{name}.{tile}.exr")
                if os.path.exists(path):
                    im=bpy.data.images.load(path,check_existing=True); im.colorspace_settings.name="Non-Color" if "disp" in name or "rough" in name else "Linear Rec.709"; n.image=im
                uv=g.nodes.new("ShaderNodeUVMap"); uv.uv_map="VitruvianUV_UDIM"; sh=g.nodes.new("ShaderNodeVectorMath"); sh.operation="SUBTRACT"; sh.inputs[1].default_value=(tile-1001,0,0)
                g.links.new(uv.outputs[0],sh.inputs[0]); g.links.new(sh.outputs[0],n.inputs["Vector"]); n.extension="EXTEND"
    for n in bpy.data.node_groups["CharMorphSettings"].nodes:
        if n.bl_idname=="ShaderNodeValue" and (n.label or n.name) in settings: n.outputs[0].default_value=settings[n.label or n.name]
    return m
def hand(src, verts, mat, name="hand", level=3, at=(0,0,0)):
    me=bpy.data.meshes.new(name); q=src["quads"]; me.from_pydata([tuple(v) for v in verts],[],[tuple(int(i) for i in f) for f in q]); me.update()
    u=me.uv_layers.new(name="VitruvianUV_UDIM"); u.data.foreach_set("uv",src["uv"].reshape(-1).astype(np.float32))
    for k in src.files:
        if k.startswith("col_"):
            a=me.color_attributes.new(name=k[4:],type="FLOAT_COLOR",domain="POINT"); c=np.c_[src[k],np.ones(len(src[k]))].astype(np.float32); a.data.foreach_set("color",c.ravel())
    for p in me.polygons: p.use_smooth=True
    me.materials.append(mat); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o)
    # the page's axes: x right, y up, z to the viewer -> Blender: x right, z up, -y to the viewer
    o.rotation_euler=(math.pi/2,0,0); o.location=at
    if level: s=o.modifiers.new("fine","SUBSURF"); s.levels=1; s.render_levels=level
    return o
def folds(m, deep=1.0, tint=0.30):
    '''Adds the loose folds on the back of the finger joints. A point attribute "loose" (0..1) says how straight the joint is.'''
    H=np.load(REAL+"/wrinkles.npy")[::-1]; n=H.shape[0]; im=bpy.data.images.new("folds",n,n,float_buffer=True,is_data=True); px=np.zeros((n,n,4),np.float32); px[...,0]=H[...,0]+0.5; px[...,1]=H[...,1]; px[...,3]=1; im.pixels.foreach_set(px.ravel()); im.pack()
    def tex(t):
        uv=t.nodes.new("ShaderNodeUVMap"); uv.uv_map="VitruvianUV_UDIM"; sh=t.nodes.new("ShaderNodeVectorMath"); sh.operation="SUBTRACT"; sh.inputs[1].default_value=(2,0,0); i=t.nodes.new("ShaderNodeTexImage"); i.image=im; i.interpolation="Cubic"; i.extension="EXTEND"
        at=t.nodes.new("ShaderNodeAttribute"); at.attribute_name="loose"; sp=t.nodes.new("ShaderNodeSeparateColor"); t.links.new(uv.outputs[0],sh.inputs[0]); t.links.new(sh.outputs[0],i.inputs[0]); t.links.new(i.outputs[0],sp.inputs[0]); return sp,at
    t=m.node_tree; out=t.nodes["Material Output"]; sp,at=tex(t); a=t.nodes.new("ShaderNodeMath"); a.operation="SUBTRACT"; a.inputs[1].default_value=0.5; b=t.nodes.new("ShaderNodeMath"); b.operation="MULTIPLY"; c=t.nodes.new("ShaderNodeMath"); c.operation="MULTIPLY"; c.inputs[1].default_value=0.001*deep
    d=t.nodes.new("ShaderNodeDisplacement"); d.inputs["Midlevel"].default_value=0; d.inputs["Scale"].default_value=1; v=t.nodes.new("ShaderNodeVectorMath"); v.operation="ADD"; old=out.inputs["Displacement"].links[0].from_socket
    t.links.new(sp.outputs[0],a.inputs[0]); t.links.new(a.outputs[0],b.inputs[0]); t.links.new(at.outputs["Fac"],b.inputs[1]); t.links.new(b.outputs[0],c.inputs[0]); t.links.new(c.outputs[0],d.inputs["Height"]); t.links.new(old,v.inputs[0]); t.links.new(d.outputs[0],v.inputs[1]); t.links.new(v.outputs[0],out.inputs["Displacement"])
    g=[x for x in t.nodes if x.bl_idname=="ShaderNodeGroup" and "BSDF" in x.outputs][0].node_tree; p=[x for x in g.nodes if x.bl_idname=="ShaderNodeBsdfPrincipled"][0]; old=p.inputs["Base Color"].links[0].from_socket; sp,at=tex(g)
    f=g.nodes.new("ShaderNodeMath"); f.operation="MULTIPLY"; f.inputs[1].default_value=tint; mx=g.nodes.new("ShaderNodeMix"); mx.data_type="RGBA"; mx.blend_type="MULTIPLY"; mx.inputs["B"].default_value if False else None
    A=[i for i in mx.inputs if i.name=="A" and i.type=="RGBA"][0]; Bc=[i for i in mx.inputs if i.name=="B" and i.type=="RGBA"][0]; O=[o for o in mx.outputs if o.type=="RGBA"][0]; Bc.default_value=(0.98,0.70,0.60,1); g.links.new(sp.outputs[1],f.inputs[0]); g.links.new(f.outputs[0],mx.inputs[0]); g.links.new(old,A); g.links.new(O,p.inputs["Base Color"])
    return m
def loose(o, values):
    a=o.data.attributes.new("loose","FLOAT","POINT"); a.data.foreach_set("value",np.asarray(values,np.float32))
def area(loc,size,power,color,to=(0,0,0.09)):
    l=bpy.data.lights.new("l","AREA"); l.shape="RECTANGLE"; l.size,l.size_y=size; l.energy=power; l.color=color; o=bpy.data.objects.new("l",l); o.location=loc
    from mathutils import Vector
    o.rotation_euler=(Vector(to)-Vector(loc)).to_track_quat("-Z","Y").to_euler(); bpy.context.scene.collection.objects.link(o); return o
def light(strength=1.0, fill=0.55):
    # like the page: a large warm window at the upper right, a cool edge from the back left, a room around
    area((0.55,-0.75,0.62),(0.55,0.55),9.0*strength,(1.0,0.93,0.84)); area((-0.55,0.35,0.35),(0.3,0.6),5.0*strength,(0.86,0.92,1.0)); area((-0.7,-0.6,0.15),(0.8,0.8),2.0*strength,(0.92,0.95,1.0))
    w=bpy.data.worlds.new("w"); bpy.context.scene.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(0.55,0.60,0.75,1); w.node_tree.nodes["Background"].inputs[1].default_value=fill
def camera(center=(0,0.085,0), height=0.26, dist=1.6):
    c=bpy.data.cameras.new("c"); c.lens_unit="FOV"; c.sensor_fit="VERTICAL"; c.angle=2*math.atan(height/2/dist); o=bpy.data.objects.new("c",c); o.location=(center[0],-dist,center[1]); o.rotation_euler=(math.pi/2,0,0)
    bpy.context.scene.collection.objects.link(o); bpy.context.scene.camera=o; return o

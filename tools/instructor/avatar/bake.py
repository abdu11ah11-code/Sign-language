"""Stage 1 of the character: bakes its skin to ordinary web textures (run inside Blender).

    blender -b --factory-startup -P bake.py -- <vitruvian folder> <output folder> <tile>

The character's skin colour comes from a physical melanin model in its shader; a browser cannot run
that, so colour and surface detail are baked per texture tile (1001 = head, 1003 = arms and hands).
"""
import glob
import json
import os
import re
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from character import LOOK, MATERIAL, body_shape  # noqa: E402
from vitruvian import SLOTS, Vitruvian  # noqa: E402

root, out, tile = sys.argv[sys.argv.index("--") + 1:]
root, out, tile = os.path.abspath(root), os.path.abspath(out), int(tile)
size = LOOK["bake"]

bpy.ops.wm.open_mainfile(filepath=os.path.join(root, "char.blend"))
obj = bpy.data.objects["cm_vitruvian"]
for m in list(obj.modifiers):
    obj.modifiers.remove(m)
mesh = obj.data
base = np.empty(len(mesh.vertices) * 3)
mesh.vertices.foreach_get("co", base)
char = Vitruvian(root, base.reshape(-1, 3))
verts, _ = body_shape(char)
mesh.vertices.foreach_set("co", verts.ravel())
mesh.update()
for p in mesh.polygons:
    p.use_smooth = True
for i, name in enumerate(SLOTS):
    obj.material_slots[i].material = bpy.data.materials["UDIM.Skin" if name == "charmorph_censor" else name]


def load(name):
    path = os.path.join(root, "textures", "4K", f"{name}.{tile}.exr")
    if not os.path.exists(path):
        return None
    im = bpy.data.images.load(path)
    im.colorspace_settings.name = "Non-Color" if "disp" in name or "rough" in name else "Linear Rec.709"
    return im


for group in bpy.data.node_groups:
    for n in list(group.nodes):
        if n.bl_idname == "ShaderNodeTexImage" and n.name.startswith("tex_") and group.name == "VitruvianSkin":
            n.image = load(n.name[4:].split(".<")[0])
            # One tile at a time: move it to the unit square.
            uv = group.nodes.new("ShaderNodeUVMap")
            uv.uv_map = "VitruvianUV_UDIM"
            shift = group.nodes.new("ShaderNodeVectorMath")
            shift.operation = "SUBTRACT"
            shift.inputs[1].default_value = (tile - 1001, 0, 0)
            group.links.new(uv.outputs[0], shift.inputs[0])
            group.links.new(shift.outputs[0], n.inputs["Vector"])
            n.extension = "EXTEND"
for n in bpy.data.node_groups["CharMorphSettings"].nodes:
    if n.bl_idname == "ShaderNodeValue":
        key = n.label or n.name
        if key in MATERIAL:
            n.outputs[0].default_value = MATERIAL[key]

# Keep only this tile's faces, moved to the unit square.
import bmesh  # noqa: E402

bm = bmesh.new()
bm.from_mesh(mesh)
layer = bm.loops.layers.uv["VitruvianUV_UDIM"]
flat = bm.loops.layers.uv.new("flat")
skin = {SLOTS.index("UDIM.Skin"), SLOTS.index("charmorph_censor")}
drop = [f for f in bm.faces if f.material_index not in skin
        or int(np.floor(sum(lp[layer].uv.x for lp in f.loops) / len(f.loops))) != tile - 1001]
bmesh.ops.delete(bm, geom=drop, context="FACES")
for f in bm.faces:
    for lp in f.loops:
        lp[flat].uv = lp[layer].uv.x - (tile - 1001), lp[layer].uv.y
bm.to_mesh(mesh)
mesh.uv_layers.active = mesh.uv_layers["flat"]
mesh.uv_layers["flat"].active_render = True

scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "OPTIX"
scene.cycles.device = "GPU"
scene.render.bake.margin = 24
bpy.context.view_layer.objects.active = obj
obj.select_set(True)

mat = bpy.data.materials["UDIM.Skin"]
tree = mat.node_tree
target = tree.nodes.new("ShaderNodeTexImage")
tree.nodes.active = target
group = bpy.data.node_groups["VitruvianSkin"]
shader = group.nodes["Principled BSDF"]
end = next(n for n in group.nodes if n.bl_idname == "NodeGroupOutput")
bsdf = shader.outputs["BSDF"]


def bake(name, kind, samples, colour):
    im = bpy.data.images.new(name, size, size, float_buffer=not colour, is_data=not colour)
    target.image = im
    scene.cycles.samples = samples
    bpy.ops.object.bake(type=kind, margin=24)
    a = np.empty(size * size * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(size, size, 4)[::-1, :, :3]
    np.save(os.path.join(out, f"{name}_{tile}.npy"), a.astype(np.float16))
    bpy.data.images.remove(im)
    print("baked", name, tile, a.min((0, 1)), a.max((0, 1)), a.mean((0, 1)), flush=True)


bake("normal", "NORMAL", 16, False)
glow = group.nodes.new("ShaderNodeEmission")
colour = shader.inputs["Base Color"].links[0].from_socket
group.links.new(colour, glow.inputs["Color"])
sock = next(i for i in end.inputs if i.name == "BSDF")
group.links.new(glow.outputs[0], sock)
bake("colour", "EMIT", 16, False)
for i in list(bpy.data.images):
    if "cavity" in i.name:
        a = np.empty(i.size[0] * i.size[1] * 4, np.float32)
        i.pixels.foreach_get(a)
        a = a.reshape(i.size[1], i.size[0], 4)[::-1, :, :3]
        np.save(os.path.join(out, f"surface_{tile}.npy"), a.astype(np.float16))
        print("surface", tile, a.mean((0, 1)), flush=True)

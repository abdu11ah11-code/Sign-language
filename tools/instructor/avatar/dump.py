"""Stage 0 of the character: copies what is needed out of the .blend files into plain arrays.

    blender -b --factory-startup -P dump.py -- <vitruvian folder> <output folder>

Also measures, on this person's shape, how open each point of skin is to the light (ambient
occlusion) and how thick the flesh is behind it (light shining through ears and finger webs).
"""
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from character import body_shape  # noqa: E402
from vitruvian import SLOTS, Vitruvian  # noqa: E402

root, out = sys.argv[sys.argv.index("--") + 1:]


def grab(obj, uv):
    me = obj.data
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    total = np.empty(len(me.polygons), int)
    me.polygons.foreach_get("loop_total", total)
    if (total != 4).any():
        raise SystemExit(f"{obj.name}: expected quads only")
    corner = np.empty(len(me.loops), int)
    me.loops.foreach_get("vertex_index", corner)
    slot = np.empty(len(me.polygons), int)
    me.polygons.foreach_get("material_index", slot)
    t = np.empty(len(me.loops) * 2)
    me.uv_layers[uv].data.foreach_get("uv", t)
    data = dict(verts=v.reshape(-1, 3), quads=corner.reshape(-1, 4), slot=slot,
                uv=t.reshape(-1, 4, 2))
    for a in me.color_attributes:
        if a.domain == "POINT":
            c = np.empty(len(me.vertices) * 4)
            a.data.foreach_get("color", c)
            data["col_" + a.name] = c.reshape(-1, 4)[:, :3]
    return data


def normals(v, quads):
    n = np.cross(v[quads[:, 2]] - v[quads[:, 0]], v[quads[:, 3]] - v[quads[:, 1]])
    out = np.zeros_like(v)
    for k in range(4):
        np.add.at(out, quads[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def light(v, quads, n, chosen, rays=96, reach=0.22):
    tree = BVHTree.FromPolygons(v.tolist(), quads.tolist(), epsilon=0.0)
    i = np.arange(rays) + 0.5
    r, a = np.sqrt(i / rays), np.pi * (1 + 5 ** 0.5) * i
    local = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)], 1)
    ao, thick = np.ones(len(v)), np.full(len(v), 0.1)
    for k in np.flatnonzero(chosen):
        z = n[k]
        x = np.cross(z, [0, 0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0, 0])
        x /= np.linalg.norm(x)
        d = local @ np.stack([x, np.cross(z, x), z])
        o = Vector(v[k] + z * 4e-4)
        seen = 0.0
        for q in d:
            hit = tree.ray_cast(o, Vector(q), reach)
            seen += 1.0 if hit[3] is None else min(1.0, (hit[3] / reach) ** 0.7)
        ao[k] = seen / rays
        inner = [tree.ray_cast(Vector(v[k] - z * 6e-4), Vector(-(z + 0.45 * (q - z * (q @ z)))), 0.1)[3]
                 for q in d[::12]]
        thick[k] = np.mean([0.1 if h is None else h for h in inner])
    return ao, thick


bpy.ops.wm.open_mainfile(filepath=os.path.join(root, "char.blend"))
obj = bpy.data.objects["cm_vitruvian"]
body = grab(obj, "VitruvianUV_UDIM")
char = Vitruvian(root, body["verts"])
shaped, _ = body_shape(char)
norm = normals(shaped, body["quads"])
skin = np.isin(body["slot"], [SLOTS.index("UDIM.Skin"), SLOTS.index("Mouth")])
near = np.zeros(len(shaped), bool)
near[body["quads"][skin].ravel()] = True
near &= (shaped[:, 2] > 1.30) | (np.abs(shaped[:, 0]) > 0.17)
# The eyeballs' clear outer layers would hide the lids from the light.
solid = ~np.isin(body["slot"], [SLOTS.index("AqueosLayer"), SLOTS.index("charmorph_censor")])
body["ao"], body["thick"] = light(shaped, body["quads"][solid], norm, near)
body["shaped"] = shaped
print("light", body["ao"][near].mean(), body["thick"][near].mean(), near.sum())

dep = bpy.context.evaluated_depsgraph_get()
for s in obj.evaluated_get(dep).particle_systems:
    keys = [np.array([k.co[:] for k in p.hair_keys]) for p in s.particles]
    if keys:
        body["hair_" + s.name] = np.concatenate(keys)
        body["hair_" + s.name + "_n"] = np.array([len(k) for k in keys])
    print("hair", s.name, len(keys))
np.savez(os.path.join(out, "body.npz"), **body)
for name in ("Shirt", "Pants"):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(root, "assets", name + ".blend"))
    np.savez(os.path.join(out, name.lower() + ".npz"), **grab(bpy.data.objects[name], "UVMap"))

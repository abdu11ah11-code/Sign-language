"""Stage 3 of the character: skeleton, skinning, expressions and hair, written as one GLB file.

    python build.py <vitruvian folder> <work folder> <output folder>

Every bone's rest rotation is the identity, so a pose is just one quaternion per bone in the
character's own axes: x to its left, y up, z forward (metres). The solver and the viewer both rely
on that, and both read ``skeleton.json``.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from character import LOOK, body_shape  # noqa: E402
from vitruvian import SLOTS, Vitruvian  # noqa: E402

ROOT, WORK, OUT = (Path(p) for p in sys.argv[1:4])
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
CHAIN = [("pelvis", None), ("spine_01", "pelvis"), ("spine_02", "spine_01"), ("spine_03", "spine_02"),
         ("neck_01", "spine_03"), ("neck_02", "neck_01"), ("head", "neck_02")]
for s in "lr":
    CHAIN += [(f"clavicle_{s}", "spine_03"), (f"upperarm_{s}", f"clavicle_{s}"),
              (f"upperarm_twist_01_{s}", f"upperarm_{s}"), (f"upperarm_twist_02_{s}", f"upperarm_{s}"),
              (f"lowerarm_{s}", f"upperarm_{s}"),
              (f"lowerarm_twist_01_{s}", f"lowerarm_{s}"), (f"lowerarm_twist_02_{s}", f"lowerarm_{s}"),
              (f"hand_{s}", f"lowerarm_{s}")]
    for f in FINGERS:
        CHAIN += [(f"{f}_01_{s}", f"hand_{s}"), (f"{f}_02_{s}", f"{f}_01_{s}"), (f"{f}_03_{s}", f"{f}_02_{s}")]
    CHAIN += [(f"thigh_{s}", "pelvis"), (f"calf_{s}", f"thigh_{s}")]
NAMES = [n for n, _ in CHAIN]
PARENT = [NAMES.index(p) if p else -1 for _, p in CHAIN]
# The character's main rig (its author's default): which joint starts each bone, and which of its
# skin regions move with it. The palm moves as one piece.
SIDE = {"l": "L", "r": "R"}
START = {"pelvis": "spine_head", "spine_01": "spine_tail", "spine_02": "spine.001_tail", "spine_03": "spine.002_tail",
         "neck_01": "spine.004_head", "neck_02": "spine.004_tail", "head": "spine.005_tail"}
SKIN = {"DEF-spine": "pelvis", "DEF-spine.001": "spine_01", "DEF-spine.002": "spine_02", "DEF-spine.003": "spine_03",
        "DEF-spine.004": "neck_01", "DEF-spine.005": "neck_02", "DEF-spine.006": "head",
        "DEF-abdomen": "spine_01", "DEF-abdomen.001": "spine_02", "DEF-chest_expand": "spine_03"}
for s, S in SIDE.items():
    START.update({f"clavicle_{s}": f"shoulder.{S}_head", f"upperarm_{s}": f"upper_arm.{S}_head",
                  f"lowerarm_{s}": f"upper_arm.{S}_tail", f"hand_{s}": f"forearm.{S}_tail",
                  f"thigh_{s}": f"thigh.{S}_head", f"calf_{s}": f"thigh.{S}_tail"})
    SKIN.update({f"DEF-shoulder.{S}": f"clavicle_{s}", f"DEF-hand.{S}": f"hand_{s}", f"DEF-breast.{S}": "spine_03",
                 f"DEF-upper_arm.{S}": f"upperarm_twist_01_{s}", f"DEF-upper_arm.{S}.001": f"upperarm_twist_02_{s}",
                 f"DEF-forearm.{S}": f"lowerarm_twist_01_{s}", f"DEF-forearm.{S}.001": f"lowerarm_twist_02_{s}",
                 f"DEF-pelvis.{S}": "pelvis", f"DEF-shin.{S}": f"calf_{s}", f"DEF-shin.{S}.001": f"calf_{s}"})
    SKIN.update({f"DEF-{n}.{S}": f"thigh_{s}" for n in ("thigh", "thigh-lateral", "thigh-medial")})
    SKIN.update({f"DEF-thigh.{S}.001": f"thigh_{s}"})
    SKIN.update({f"DEF-{n}.{S}": f"calf_{s}" for n in ("knee", "foot", "toe_bend", "big_toe.01", "big_toe.02")})
    SKIN.update({f"DEF-palm.0{k}.{S}": f"hand_{s}" for k in range(1, 5)})
    for f in FINGERS:
        r = f if f == "thumb" else f"f_{f}"
        for k in (1, 2, 3):
            START[f"{f}_0{k}_{s}"] = f"{r}.0{k - 1}.{S}_tail" if k > 1 else f"{r}.01.{S}_head"
            SKIN[f"DEF-{r}.0{k}.{S}"] = f"{f}_0{k}_{s}"
        START[f"{f}_tip_{s}"] = f"{r}.03.{S}_tail"

# The face tracker's 52 names, made from the character's own expression shapes.
FACE = {
    "browInnerUp": {"Eyebrows_InnerBrow_Raised_Left": 1, "Eyebrows_InnerBrow_Raised_Right": 1},
    "cheekPuff": {"Cheeks_Puffed": 1}, "jawOpen": {"Jaw_Lower": 1}, "jawForward": {"Jaw_Out": 1},
    "jawLeft": {"Mouth_Closed_Jaw_Move": 1},
    "mouthClose": {"Lips_Push_Up": 0.5, "Lips_Push_Dn": 0.5},
    "mouthFunnel": {"Lips_Up_Funnel": 1, "Lips_Dn_Funnel": 1}, "mouthPucker": {"Kiss": 1},
    "mouthLeft": {"Mouth_Closed_Move_Left": 1}, "mouthRight": {"Mouth_Closed_Move_Right": 1},
    "mouthRollLower": {"Lips_Dn_In": 1}, "mouthRollUpper": {"Lips_Up_In": 1},
    "mouthShrugLower": {"Chin_Raised": 0.6, "Lips_Dn_Raised": 0.4}, "mouthShrugUpper": {"Lips_Up_Out": 0.5},
    "tongueOut": {"Tongue_Forward": 1},
}
for a, b in (("Left", "Left"), ("Right", "Right")):
    FACE.update({
        f"browDown{a}": {f"Eyebrows_Frown_{b}": 1}, f"browOuterUp{a}": {f"Eyebrows_OuterBrow_Raised_{b}": 1},
        f"cheekSquint{a}": {f"Cheeks_Raised_{b}": 1}, f"eyeBlink{a}": {f"Eyes_Closed_{b}": 1},
        f"eyeLookDown{a}": {f"Look_Dwn_{b}": 1}, f"eyeLookUp{a}": {f"Look_Up_{b}": 1},
        f"eyeLookIn{a}": {f"Look_In_{b}": 1}, f"eyeLookOut{a}": {f"Look_Out_{b}": 1},
        f"eyeSquint{a}": {f"Lower_Eyelid_Up_{b}": 1}, f"eyeWide{a}": {f"Eyes_Opened_Max_{b}": 1},
        f"mouthDimple{a}": {f"Lips_Dimple_{b}": 1}, f"mouthFrown{a}": {f"Frown_{b}": 1},
        f"mouthLowerDown{a}": {f"Lips_Dn_Lower_{b}": 1},
        f"mouthPress{a}": {f"Lips_Up_Corner_Tight_{b}": 0.5, f"Lips_Dn_Corner_Tight_{b}": 0.5},
        f"mouthSmile{a}": {f"Smile_Lips_Closed_{b}": 1},
        f"mouthStretch{a}": {f"Lips_Up_Corner_Wide_{b}": 0.5, f"Lips_Dn_Corner_Wide_{b}": 0.5},
        f"mouthUpperUp{a}": {f"Lips_Up_Raised_{b}": 1},
        f"noseSneer{a}": {f"Nostrils_Corners_Raise_GLOBAL_{b}": 1},
    })


def yup(v):
    """Blender's axes (x left, -y forward, z up) to the character's (x left, y up, z forward)."""
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def normals(v, quads):
    n = np.cross(v[quads[:, 2]] - v[quads[:, 0]], v[quads[:, 3]] - v[quads[:, 1]])
    out = np.zeros_like(v)
    for k in range(4):
        np.add.at(out, quads[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def skeleton(char, verts):
    """Rest position of each joint, and of the fingertips, on this body."""
    j = char.joints(verts, "rigify")
    at = {n: np.asarray(j["joint_" + src], float) for n, src in START.items()}
    for s in SIDE:                                   # the twist bones sit along the arm they turn
        for part, a, b in (("upperarm", "upperarm", "lowerarm"), ("lowerarm", "lowerarm", "hand")):
            a, b = at[f"{a}_{s}"], at[f"{b}_{s}"]
            at[f"{part}_twist_01_{s}"], at[f"{part}_twist_02_{s}"] = a.copy(), (a + b) / 2
    return at


class Glb:
    """The small part of the glTF 2.0 binary format this file needs."""
    TYPES = {(np.dtype("float32")): 5126, np.dtype("uint32"): 5125, np.dtype("uint16"): 5123,
             np.dtype("uint8"): 5121, np.dtype("int8"): 5120, np.dtype("int16"): 5122}
    SHAPES = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}

    def __init__(self):
        self.blob = bytearray()
        self.doc = dict(asset=dict(version="2.0", generator="signBRIDGE instructor"), scene=0,
                        scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], skins=[],
                        accessors=[], bufferViews=[], buffers=[])

    def view(self, a, target=None):
        while len(self.blob) % 4:
            self.blob.append(0)
        v = dict(buffer=0, byteOffset=len(self.blob), byteLength=a.nbytes)
        if target:
            v["target"] = target
        self.blob += a.tobytes()
        self.doc["bufferViews"].append(v)
        return len(self.doc["bufferViews"]) - 1

    def add(self, a, target=None, bounds=False, normalized=False):
        a = np.ascontiguousarray(a)
        acc = dict(bufferView=self.view(a, target), componentType=self.TYPES[a.dtype], count=len(a),
                   type=self.SHAPES[1 if a.ndim == 1 else a.shape[1]])
        if bounds:
            acc["min"], acc["max"] = a.min(0).tolist(), a.max(0).tolist()
        if normalized:
            acc["normalized"] = True
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def sparse(self, a, eps):
        """A mostly zero array, stored as its nonzero rows."""
        keep = np.flatnonzero(np.abs(a).max(1) > eps)
        if not len(keep):
            keep = np.array([0])
        acc = dict(componentType=5126, count=len(a), type="VEC3",
                   min=np.minimum(a[keep].min(0), 0).tolist(), max=np.maximum(a[keep].max(0), 0).tolist(),
                   sparse=dict(count=len(keep),
                               indices=dict(bufferView=self.view(keep.astype(np.uint32)), componentType=5125),
                               values=dict(bufferView=self.view(a[keep].astype(np.float32)))))
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def save(self, path):
        self.doc["buffers"] = [dict(byteLength=len(self.blob))]
        doc = {k: v for k, v in self.doc.items() if v != []}
        text = json.dumps(doc, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        body = bytes(self.blob) + b"\0" * (-len(self.blob) % 4)
        path.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(body))
                         + struct.pack("<II", len(text), 0x4E4F534A) + text
                         + struct.pack("<II", len(body), 0x004E4942) + body)


def top4(w):
    """The four strongest bones per point, as bytes that add up to 255."""
    j = np.argsort(-w, 1)[:, :4]
    v = np.take_along_axis(w, j, 1)
    v = v / v.sum(1, keepdims=True) * 255
    q = np.floor(v)
    for _ in range(4):
        left = 255 - q.sum(1)
        k = np.argmax(v - q, 1)
        q[np.arange(len(q)), k] += left > 0
    return j.astype(np.uint8), q.astype(np.uint8)


def smooth(x, quads, turns, amount=0.5, hold=None):
    e = np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)])
    e = np.unique(np.sort(e, 1), axis=0)
    deg = np.bincount(e.ravel(), minlength=len(x))[:, None].clip(1)
    for _ in range(turns):
        s = np.zeros_like(x)
        np.add.at(s, e[:, 0], x[e[:, 1]]), np.add.at(s, e[:, 1], x[e[:, 0]])
        y = (1 - amount) * x + amount * s / deg
        x = y if hold is None else np.where(hold[:, None], x, y)
    return x


def main():
    body = np.load(WORK / "body.npz")
    base, slot, quads, uv = body["verts"], body["slot"], body["quads"], body["uv"]
    char = Vitruvian(str(ROOT), base)
    shaped, amounts = body_shape(char)
    covered = np.load(WORK / "covered.npy")
    joints = skeleton(char, shaped)

    weight = np.zeros((len(base), len(NAMES)))
    for n, (i, w) in char.weights("rigify").items():
        if n.startswith("DEF-"):
            np.add.at(weight, (i, NAMES.index(SKIN[n])), w)
    weight /= weight.sum(1, keepdims=True)

    v3 = yup(shaped)
    n3 = yup(normals(shaped, quads[slot != SLOTS.index("AqueosLayer")]))
    wet = slot == SLOTS.index("AqueosLayer")
    n_wet = yup(normals(shaped, quads[wet]))
    only_wet = np.zeros(len(base), bool)
    only_wet[quads[wet].ravel()] = True
    only_wet[quads[~wet].ravel()] = False
    n3[only_wet] = n_wet[only_wet]

    faces = {}
    for name, parts in FACE.items():
        d = sum(a * char.morph("L3", p) for p, a in parts.items())
        moved = shaped + d
        dn = yup(normals(moved, quads[slot != SLOTS.index("AqueosLayer")])) - n3
        dn[only_wet] = 0
        dn[np.abs(d).max(1) < 1e-6] *= np.abs(dn[np.abs(d).max(1) < 1e-6]).max(1, keepdims=True) > 1e-3
        faces[name] = (yup(d), dn)

    g = Glb()
    doc = g.doc
    for i, n in enumerate(NAMES):
        p = yup(joints[n]) - (yup(joints[NAMES[PARENT[i]]]) if PARENT[i] >= 0 else 0)
        node = dict(name=n, translation=[round(float(x), 6) for x in p])
        kids = [k for k, q in enumerate(PARENT) if q == i]
        if kids:
            node["children"] = kids
        doc["nodes"].append(node)
    inv = np.tile(np.eye(4, dtype=np.float32), (len(NAMES), 1, 1))
    for i, n in enumerate(NAMES):
        inv[i, 3, :3] = -yup(joints[n])
    doc["skins"].append(dict(joints=list(range(len(NAMES))), skeleton=0,
                             inverseBindMatrices=g.add(inv.reshape(-1, 16))))
    doc["scenes"][0]["nodes"] = [0]

    def material(name, **kw):
        doc["materials"].append(dict(name=name, pbrMetallicRoughness=dict(
            metallicFactor=0, roughnessFactor=kw.pop("rough", 0.5), baseColorFactor=[*kw.pop("colour", (1, 1, 1)), 1]), **kw))
        return len(doc["materials"]) - 1

    def mesh(name, mat, vid, tri, pos, nor, tex, skin, colour=None, shapes=None):
        """One drawable part. ``shapes`` maps a face name to (offsets, normal offsets)."""
        joint, w = skin
        prim = dict(attributes=dict(
            POSITION=g.add(pos.astype(np.float32), 34962, True),
            NORMAL=g.add(nor.astype(np.float32), 34962),
            TEXCOORD_0=g.add(tex.astype(np.float32), 34962),
            JOINTS_0=g.add(joint, 34962), WEIGHTS_0=g.add(w, 34962, normalized=True)),
            indices=g.add(tri.ravel().astype(np.uint32), 34963), material=mat)
        if colour is not None:
            prim["attributes"]["COLOR_0"] = g.add(np.round(colour.clip(0, 1) * 255).astype(np.uint8), 34962, normalized=True)
        m = dict(name=name, primitives=[prim])
        if shapes:
            prim["targets"] = [dict(POSITION=g.sparse(d, 2e-6), NORMAL=g.sparse(n, 4e-3)) for d, n in shapes.values()]
            m["extras"] = dict(targetNames=list(shapes))
        doc["meshes"].append(m)
        doc["nodes"].append(dict(name=name, mesh=len(doc["meshes"]) - 1, skin=0))
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
        print(f"{name:14s} {len(pos):6d} points {len(tri):6d} triangles", flush=True)

    small, scalp = hair(char, body, shaped, v3, n3, joints)
    ao, thick = body["ao"], np.clip(body["thick"] / 0.04, 0, 1)
    tile = np.floor(uv.mean(1)[:, 0]).astype(int)
    skin_slots = [SLOTS.index("UDIM.Skin"), SLOTS.index("charmorph_censor")]
    hidden = covered[quads].all(1)
    # Skin high up the sleeve, in the armpit, would show through the folds of a raised arm.
    top, elbow = yup(joints["upperarm_l"]), yup(joints["lowerarm_l"])
    down = v3[quads].mean(1) - top
    down[:, 0] = np.abs(v3[quads].mean(1)[:, 0]) - top[0]
    down = down @ (elbow - top) / ((elbow - top) ** 2).sum()
    groups = {
        "skin_head": np.isin(slot, skin_slots) & (tile == 0),
        "skin_chest": np.isin(slot, skin_slots) & (tile == 1) & ~hidden
            & (shaped[quads].mean(1)[:, 2] > 1.2) & (np.abs(shaped[quads].mean(1)[:, 0]) < 0.13),
        "skin_arms": np.isin(slot, skin_slots) & (tile == 2) & ~hidden & (down > 0.5),
        "mouth": slot == SLOTS.index("Mouth"), "sclera": slot == SLOTS.index("Sclera_Cornea"),
        "iris": slot == SLOTS.index("Iris"), "pupil": slot == SLOTS.index("Pupil"),
    }
    mats = dict(skin_head=dict(rough=0.45), skin_chest=dict(rough=0.5), skin_arms=dict(rough=0.5),
                mouth=dict(rough=0.25), sclera=dict(rough=0.08), iris=dict(rough=0.3),
                pupil=dict(rough=0.2, colour=(0.003, 0.003, 0.003)))
    for name, pick in groups.items():
        q, t = quads[pick], uv[pick].copy()
        t[..., 0] -= tile[pick][:, None]
        key = np.concatenate([q.reshape(-1, 1), np.round(t.reshape(-1, 2) * 65536).astype(np.int64)], 1)
        uniq, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
        vid = uniq[:, 0].astype(int)
        back = back.reshape(-1, 4)
        # Split each quad along its shorter diagonal, which follows creases better.
        a, b, c, d = (v3[q[:, k]] for k in range(4))
        short = np.linalg.norm(a - c, axis=1) <= np.linalg.norm(b - d, axis=1)
        tri = np.concatenate([np.where(short[:, None], back[:, [0, 1, 2]], back[:, [0, 1, 3]]),
                              np.where(short[:, None], back[:, [0, 2, 3]], back[:, [1, 2, 3]])])
        tex = t.reshape(-1, 2)[first]
        tex[:, 1] = 1 - tex[:, 1]
        shapes = None
        if name not in ("skin_chest", "skin_arms"):
            shapes = {k: (dv[vid], dn[vid]) for k, (dv, dn) in faces.items()}
        col = np.stack([ao[vid], thick[vid], body["col_BeardShadowMask"][vid, 2], scalp[vid]], 1)
        mesh(name, material(name, **mats[name]), vid, tri, v3[vid], n3[vid], tex, top4(weight[vid]), col, shapes)

    for name in ("shirt", "pants"):
        c = np.load(WORK / f"{name}_fit.npz")
        v, q = c["verts"], c["quads"]
        w = (weight[c["carrier"]] * c["bary"][..., None]).sum(1)
        w = smooth(w, q, 10 if name == "shirt" else 6)
        n = yup(normals(v, q))
        v = yup(v)
        key = np.concatenate([q.reshape(-1, 1), np.round(c["uv"].reshape(-1, 2) * 65536).astype(np.int64)], 1)
        uniq, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
        vid, back = uniq[:, 0].astype(int), back.reshape(-1, 4)
        tri = np.concatenate([back[:, [0, 1, 2]], back[:, [0, 2, 3]]])
        tex = c["uv"].reshape(-1, 2)[first].copy()
        tex[:, 1] = 1 - tex[:, 1]
        mesh(name, material(name, rough=0.85, doubleSided=True), vid, tri, v[vid], n[vid], tex, top4(w[vid]))

    fine_hair(small, n3, weight, faces, mesh, material)
    # The solver keeps hands out of this surface: visible skin plus the clothes.
    show = np.unique(quads[groups["skin_head"] | groups["skin_chest"] | groups["skin_arms"]])
    cloth = np.load(WORK / "shirt_fit.npz")
    np.savez(WORK / "surface.npz", names=NAMES, skin=v3[show], skin_n=n3[show], skin_w=weight[show].astype(np.float32),
             shirt=yup(cloth["verts"]), shirt_n=yup(normals(cloth["verts"], cloth["quads"])),
             shirt_w=(weight[cloth["carrier"]] * cloth["bary"][..., None]).sum(1).astype(np.float32))
    OUT.mkdir(parents=True, exist_ok=True)
    g.save(OUT / "instructor.glb")
    rest = {n: [round(float(x), 6) for x in yup(p)] for n, p in joints.items()}
    (OUT / "skeleton.json").write_text(json.dumps(dict(
        names=NAMES, parent=PARENT, rest=rest, face=list(FACE), shape=amounts), indent=1))
    print("glb", (OUT / "instructor.glb").stat().st_size / 1e6, "MB")


def resample(s, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, s[:, k]) for k in range(3)], 1)


def ribbons(strands, anchor, n3, width, points):
    """Flat hairs for brows and lashes, facing out from the skin they grow on."""
    p = np.stack([resample(s, points) for s in strands])
    tan = np.gradient(p, axis=1)
    out = n3[anchor][:, None]
    side = np.cross(tan, out)
    side /= np.linalg.norm(side, axis=2, keepdims=True).clip(1e-9)
    w = width * np.linspace(1, 0.12, points)[None, :, None]
    pos = np.stack([p - side * w / 2, p + side * w / 2], 2)
    nor = np.cross(side, tan)
    nor /= np.linalg.norm(nor, axis=2, keepdims=True).clip(1e-9)
    nor = 0.5 * nor + 0.5 * out
    nor = np.repeat(nor[:, :, None], 2, 2)
    m, k = len(p), points
    base = (np.arange(m)[:, None] * k * 2 + np.arange(k - 1)[None] * 2).ravel()
    tri = np.concatenate([np.stack([base, base + 1, base + 3], 1), np.stack([base, base + 3, base + 2], 1)])
    tex = np.stack(np.broadcast_arrays(np.array([0.0, 1.0])[None, None], np.linspace(0, 1, k)[None, :, None]), -1)
    tex = np.broadcast_to(tex, (m, k, 2, 2))
    return pos.reshape(-1, 3), nor.reshape(-1, 3), tex.reshape(-1, 2), tri, np.repeat(anchor, k * 2)


def hair(char, body, shaped, v3, n3, joints):
    """Grows the hair on this head. Writes the head hair; returns brows and lashes, and the scalp."""
    from scipy.spatial import cKDTree
    from hairstyle import density, groom, paint
    base, quads = body["verts"], body["quads"]
    face = (body["slot"] == SLOTS.index("UDIM.Skin")) & (body["uv"][:, :, 0].mean(1) < 1)
    skin = np.unique(quads[face])
    tree, move = cKDTree(base[skin]), shaped - base

    def grow(strands):
        d, i = tree.query(np.array([s[0] for s in strands]), k=4)
        w = 1 / (d + 1e-5)
        off = (move[skin[i]] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
        return [yup(s + o) for s, o in zip(strands, off)], skin[i[:, 0]]

    lashes = np.split(body["hair_Eyelashes"], np.cumsum(body["hair_Eyelashes_n"])[:-1])
    small = {"brows": grow(char.strands(LOOK["brows"])), "lashes": grow(lashes)}
    local = np.full(len(base), -1)
    local[skin] = np.arange(len(skin))
    q, t = local[quads[face]], body["uv"][face]
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    tex = np.concatenate([t[:, [0, 1, 2]], t[:, [0, 2, 3]]])
    scalp = np.concatenate([np.array([s[0] for s in grow(char.strands(n))[0]]) for n in LOOK["scalp"]])
    crown = yup(joints["head"]) + np.array([0, 0.06, 0.0])
    u, v = tex.mean(1).T
    ears = (v > 0.78) & (np.abs(u - 0.5) < 0.20) & (v3[skin][tris].mean(1)[:, 1] < crown[1] + 0.03)
    p = groom(v3[skin], n3[skin], tris[~ears], scalp, crown, np.unique(tris[ears]))
    # Head hair is drawn as camera-facing ribbons, so only the strands themselves are stored.
    q = np.round((p - yup(joints["head"])) / 0.25 * 32767).clip(-32767, 32767).astype("<i2")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "instructor_hair.bin").write_bytes(struct.pack("<4sII", b"HAIR", *p.shape[:2]) + q.tobytes())
    print("hair", p.shape, round(q.nbytes / 1e6, 2), "MB")
    np.savez(WORK / "paint.npz",
             brows=paint(small["brows"][0], v3[skin], tris, tex, 2048, 1, 5).astype(np.float16),
             scalp=paint([s[:4] for s in p[::2]], v3[skin], tris, tex, 2048, 2, 9).astype(np.float16))
    small["brows"] = tuple(x[::2] for x in small["brows"])
    return small, density(v3, scalp)


def fine_hair(small, n3, weight, faces, mesh, material):
    tint = (0.018, 0.012, 0.009)
    for name, width, points in (("brows", 0.00012, 4), ("lashes", 0.00012, 5)):
        strands, anchor = small[name]
        pos, nor, tex, tri, vid = ribbons(strands, anchor, n3, width, points)
        shapes = {k: (dv[vid], np.zeros((len(vid), 3))) for k, (dv, _) in faces.items()
                  if np.abs(dv[anchor]).max() > 1e-5}
        mesh(name, material(name, rough=0.45, colour=tint, doubleSided=True), vid, tri, pos, nor, tex,
             top4(weight[vid]), None, shapes)


if __name__ == "__main__":
    main()

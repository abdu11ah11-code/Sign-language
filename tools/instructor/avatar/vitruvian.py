"""Reads the CC0 "Vitruvian" character's files inside Blender, without its add-on.

The character is a mesh plus NumPy tables: shape morphs, expressions, joint positions
(each joint is a weighted mean of vertices, so it follows any body shape), skin weights,
hair strands. Everything here only reads those files. See ``docs/INSTRUCTOR.md``.
"""
import os

import numpy as np

SLOTS = ["EyeHair", "UDIM.Skin", "charmorph_censor", "AqueosLayer", "Pupil", "Sclera_Cornea",
         "Iris", "Mouth"]


def load_table(path):
    """``{name: (indices, values)}`` from a packed names/cnt/idx/weights file."""
    z = np.load(path, allow_pickle=False)
    names = bytes(z["names"].tobytes()).rstrip(b"\0").decode().split("\0")
    ends = np.cumsum(z["cnt"].astype(int))
    starts = ends - z["cnt"].astype(int)
    if len(names) != len(ends):
        raise ValueError(f"{path}: {len(names)} names for {len(ends)} blocks")
    return {n: (z["idx"][a:b].astype(int), z["weights"][a:b])
            for n, a, b in zip(names, starts, ends)}


class Vitruvian:
    """The character's data, and the body shape built from it."""

    def __init__(self, root, base):
        self.root, self.base = root, np.asarray(base, dtype=np.float64)

    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def morph(self, level, name):
        """A morph as a full ``(V, 3)`` offset array."""
        out = np.zeros_like(self.base)
        full = self.path("morphs", level, name + ".npy")
        if os.path.exists(full):
            data = np.load(full, allow_pickle=False).astype(np.float64)
            return data - self.base if np.abs(data).max() > 0.9 else data
        z = np.load(self.path("morphs", level, name + ".npz"), allow_pickle=False)
        out[z["idx"]] = z["delta"]
        return out

    def shape(self, morphs):
        """The body with these morph amounts, ``(V, 3)``."""
        v = self.base.copy()
        for name, amount in morphs.items():
            if amount:
                v += amount * self.morph("L2", name)
        return v

    def expressions(self):
        return sorted(f[:-4] for f in os.listdir(self.path("morphs", "L3")) if f.endswith(".npz"))

    def joints(self, verts, rig="gamerig"):
        """Joint name -> position on this body."""
        return {n: (verts[i] * w[:, None]).sum(0) / w.sum()
                for n, (i, w) in load_table(self.path("joints", rig + ".npz")).items()}

    def weights(self, rig="gamerig"):
        return load_table(self.path("weights", rig + ".npz"))

    def strands(self, style):
        """Hair strands as a list of ``(n, 3)`` arrays, on the unmorphed character."""
        z = np.load(self.path("hairstyles", style + ".npz"), allow_pickle=False)
        return np.split(z["data"], np.cumsum(z["cnt"].astype(int))[:-1])

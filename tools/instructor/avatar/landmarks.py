"""Finds the face tracker's 478 points on the instructor's own face.

    python landmarks.py <front render> <face model> <work folder>

The render must come from ``look.html#view=front`` (camera at 0, 1.63, 1.2 m, looking at z = 0,
18 degree field of view, square). With the same points known on the signer and on the
instructor, a fingertip on the signer's chin can be put on the instructor's chin.
"""
import sys
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

image, model, work = sys.argv[1], sys.argv[2], Path(sys.argv[3])
found = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model), num_faces=1)).detect(mp.Image.create_from_file(image))
p = np.array([[q.x, q.y, q.z] for q in found.face_landmarks[0]])
surface = np.load(work / "surface.npz")
names = list(surface["names"])
skin = surface["skin"][surface["skin_w"][:, names.index("head")] > 0.4]
eye, half = np.array([0, 1.63, 1.2]), np.tan(np.radians(9))
ray = np.stack([(p[:, 0] * 2 - 1) * half, (1 - p[:, 1] * 2) * half, -np.ones(len(p))], 1)
ray /= np.linalg.norm(ray, axis=1, keepdims=True)
out = np.empty((len(p), 3))
for i, r in enumerate(ray):
    d = skin - eye
    along = d @ r
    off = np.linalg.norm(d - along[:, None] * r, axis=1)
    k = np.argsort(off)[:24]                       # the front of the face, nearest to the ray
    k = k[np.argsort(along[k])[:6]]
    w = 1 / (off[k] + 5e-4)
    out[i] = eye + r * ((along[k] * w).sum() / w.sum())
np.save(work / "face_points.npy", out)
for n, i in (("nose tip", 1), ("chin", 152), ("forehead", 10), ("left ear side", 454), ("right ear side", 234), ("mouth", 13)):
    print(f"{n:15s}", out[i].round(3))

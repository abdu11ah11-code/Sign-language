"""Writes solved clips in the player's format (one rotation per bone and frame, plus the face)."""
import base64

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rig import FINGERS

TRUNK = ["spine_01", "spine_02", "spine_03", "neck_01", "neck_02", "head"]
ARM = ["clavicle", "upperarm", "lowerarm", "hand"] + [f"{f}_0{k}" for k in (1, 2, 3) for f in FINGERS]
# The face tracker's 52 expressions in its own order; the first one is "neutral".
FACES = ("_neutral browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft "
         "cheekSquintRight eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight "
         "eyeLookOutLeft eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight "
         "jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight "
         "mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker mouthRight "
         "mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft "
         "mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight").split()


def bones():
    return TRUNK + [f"{b}_{s}" for s in "lr" for b in ARM]


def rotations(trunk_local, arm_local):
    """Unit quaternions ``(n, bones, 4)`` that never jump to the opposite sign."""
    m = np.concatenate([np.stack([np.asarray(trunk_local[b]) for b in TRUNK], 1),
                        arm_local[:, 0], arm_local[:, 1]], 1)
    q = Rotation.from_matrix(m.reshape(-1, 3, 3)).as_quat().reshape(*m.shape[:2], 4)
    for t in range(1, len(q)):
        q[t] *= np.where((q[t] * q[t - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    return q


def clip(sign, fps, q, face, **more):
    pack = lambda a: base64.b64encode(a.tobytes()).decode()
    return {"sign": sign, "fps": round(float(fps), 3), "n": len(q), "bones": bones(),
            "q": pack(np.round(q * 32767).astype("<i2")),
            "face": {"names": FACES[1:], "w": pack(np.round(face[:, 1:] * 255).astype("u1"))}, **more}


def solved(goals, arms, x):
    with torch.no_grad():
        local = arms.local(x).cpu().numpy()
    return rotations({k: v.numpy() for k, v in goals.trunk_all[2].items()}, local)

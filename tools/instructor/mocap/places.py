"""Where the coded places of a sign are on the instructor."""
import numpy as np


def regions(rig, face):
    """Points of the instructor for every coded place, at rest: name -> (bone, points)."""
    r = rig.rest
    at = lambda *i: face[list(i)]
    up = {s: r[f"upperarm_{s}"] for s in "lr"}
    chest = lambda ys, xs: np.array([[x, y, rig.shirt[(abs(rig.shirt[:, 1] - y) < 0.015) & (abs(rig.shirt[:, 0] - x) < 0.03)][:, 2].max()]
                                     for y in ys for x in xs])
    return {
        "HeadTop": ("head", np.array([[0, 1.775, -0.02], [0, 1.76, 0.03], [0.04, 1.76, 0], [-0.04, 1.76, 0]])),
        "Forehead": ("head", at(10, 151, 9, 67, 297, 103, 332, 54, 284, 21, 251)),
        "Eye": ("head", at(33, 133, 362, 263, 159, 386, 145, 374, 130, 359, 105, 334, 127, 356)),
        "CheekNose": ("head", at(1, 4, 5, 50, 280, 205, 425, 117, 346, 98, 327, 123, 352, 187, 411)),
        "UpperLip": ("head", at(0, 164, 2, 37, 267)), "Mouth": ("head", at(13, 14, 61, 291, 0, 17)),
        "Chin": ("head", at(152, 199, 175, 18, 200, 148, 377, 176, 400)),
        "UnderChin": ("head", at(152, 148, 377) + [0, -0.012, -0.02]),
        "Neck": ("spine_03", np.array([[0, 1.46, 0.0], [0.05, 1.46, -0.02], [-0.05, 1.46, -0.02], [0, 1.48, 0.01]])),
        "Shoulder": ("spine_03", np.stack([up[s] + d for s in "lr" for d in ([0, 0.05, 0.02], [0, 0.0, 0.07], [0, 0.04, 0.05])])),
        "Clavicle": ("spine_03", chest((1.42, 1.40, 1.37), (-0.09, -0.04, 0, 0.04, 0.09))),
        "TorsoTop": ("spine_03", chest((1.40, 1.36, 1.32, 1.28), (-0.12, -0.08, -0.04, 0, 0.04, 0.08, 0.12))),
        "TorsoMid": ("spine_02", chest((1.28, 1.24, 1.20, 1.16), (-0.1, -0.05, 0, 0.05, 0.1))),
        "TorsoBottom": ("spine_01", chest((1.16, 1.12, 1.08, 1.04), (-0.1, -0.05, 0, 0.05, 0.1))),
        "Waist": ("spine_01", chest((1.08, 1.04, 1.0, 0.97), (-0.12, -0.06, 0, 0.06, 0.12))),
        "Hips": ("spine_01", chest((1.06, 1.0, 0.95), (-0.14, -0.09, 0.09, 0.14))),
    }

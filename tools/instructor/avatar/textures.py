"""Stage 4 of the character: writes the web textures from the bakes and the original maps.

    python textures.py <work folder> <bake folder> <output folder>
"""
import sys
from pathlib import Path

import cv2
import numpy as np

work, bake, out = (Path(p) for p in sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def save(name, rgb, quality):
    a = np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    a = cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA if a.shape[2] == 4 else cv2.COLOR_RGB2BGR)
    path = out / f"{name}.webp"
    cv2.imwrite(str(path), a, [cv2.IMWRITE_WEBP_QUALITY, quality])
    print(path.name, a.shape[:2], round(path.stat().st_size / 1e6, 2), "MB")


def shrink(a, size):
    return a if a.shape[0] == size else cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)


for name, tile, size in (("head", 1001, 2048), ("arms", 1003, 4096), ("chest", 1002, 512)):
    if not (bake / f"colour_{tile}.npy").exists():
        print("not baked yet:", name)
        continue
    colour = np.load(bake / f"colour_{tile}.npy").astype(np.float32)
    colour = shrink(colour, size)
    if name == "head":                       # a soft base under the brows and at the hair roots
        hair = np.load(work / "paint.npz")
        for part, amount in (("brows", 0.62), ("scalp", 0.9)):
            m = hair[part].astype(np.float32)[..., None] * amount
            colour = colour * (1 - m) + np.array([0.013, 0.009, 0.007], np.float32) * m
    save(f"{name}_colour", srgb(colour), 90)
    normal = shrink(np.load(bake / f"normal_{tile}.npy").astype(np.float32), size) * 2 - 1
    normal /= np.linalg.norm(normal, axis=2, keepdims=True).clip(1e-6)
    save(f"{name}_normal", normal * 0.5 + 0.5, 92)
    save(f"{name}_surface", shrink(np.load(bake / f"surface_{tile}.npy").astype(np.float32), size // 2), 88)

eye = np.load(bake / "sclera_col.npy")
save("sclera", np.concatenate([srgb(eye[..., :3]), eye[..., 3:]], 2), 92)
save("iris", srgb(np.load(bake / "iris_col.npy")[..., :3]), 92)
save("mouth", srgb(np.load(bake / "mouth_col.npy")[..., :3]), 88)

# Jersey knit: rows of small V-shaped loops, as a tiling normal map.
n, loops = 512, 32
y, x = np.mgrid[0:n, 0:n] / n * loops
u, v = x % 1 - 0.5, y % 1
arm = np.minimum(np.abs(u - (0.24 - 0.2 * v)), np.abs(u + (0.24 - 0.2 * v)))
h = np.sqrt(np.clip(1 - (arm / 0.2) ** 2, 0, 1)) * (0.75 + 0.25 * np.sin(np.pi * v))
rng = np.random.default_rng(1)
soft = cv2.GaussianBlur(rng.normal(size=(n, n)).astype(np.float32), (0, 0), 2.2)
h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 0.8) + 0.5 * soft
dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 1.6
dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 1.6
m = np.stack([-dx, dy, np.ones_like(h)], -1)
m /= np.linalg.norm(m, axis=2, keepdims=True)
save("knit_normal", m * 0.5 + 0.5, 90)

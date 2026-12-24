"""Stage 1b of the character: eye and mouth maps as plain arrays (run inside Blender).

    blender -b --factory-startup -P maps.py -- <vitruvian folder> <output folder>
"""
import os
import sys

import bpy
import numpy as np

root, out = (os.path.abspath(p) for p in sys.argv[sys.argv.index("--") + 1:])
for name, size in (("sclera_col.1005", 1024), ("iris_col.1007", 512), ("mouth_col.1006", 1024),
                   ("mouth_disp.1006", 1024)):
    im = bpy.data.images.load(os.path.join(root, "textures", "4K", name + ".exr"))
    im.colorspace_settings.name = "Non-Color"
    im.alpha_mode = "CHANNEL_PACKED"
    im.scale(size, size)
    a = np.empty(size * size * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(size, size, 4)[::-1]
    np.save(os.path.join(out, name.split(".")[0] + ".npy"), a)
    print(name, im.channels, a.min((0, 1)), a.max((0, 1)))

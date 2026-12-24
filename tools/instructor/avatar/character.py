"""Who the instructor is: a fictional adult built from the CC0 character's own shape controls."""
import re

LOOK = {
    "preset": "NorthIndian",
    "extra": {
        # A fuller, softer face than the preset, so it reads as an ordinary adult, not a statue.
        "Gender_Male": 1.0, "Cheeks_BuccalFat": -0.15, "Cheeks_CheeksBonePositionZ": 0.25,
        "Cheeks_UpperCheek_Bone": 0.2, "Nose_Width": -0.1, "Nose_BridgeProminence": 0.35,
        "Nose_NasalBone_AnteriorNasalAperature": 0.3, "Jaw_Width": 0.12, "Chin_Width": 0.1,
        "Eyes_Size": 0.05, "Age_Old": 0.06, "Hands_FingernailLength": -0.2,
    },
    "scalp": ("Combover_zoro_d", "SlickedBack"), "brows": "mind_eyebrows_04",
    "bake": 4096,
}
MATERIAL = {
    "Physical Melanin LUT Blend": 1.0, "Melanin Fraction": 0.5, "Hemoglobin Fraction": 1.0,
    "Hue": 0.5, "Saturation": 1.0, "Value": 1.0, "Global Bump Strength": 1.0,
    "Micro Bump Strength": 1.0, "Lip Bump Strength": 1.0, "Roughness Multiplier": 1.0,
    "Subsurface Scale Multiplier": 1.0, "Sclera Bump Strength": 1.0, "Iris Bump Strength": 1.0,
    "Teeth Bump Strength": 0.5, "Estrogen": 0.0, "Iris Color Blend": 0.0,
    "Five O' Clock Shadow": 0.35, "Hair Ambient Occlusion": 0.0, "Age Height Multiplier": 1.0,
}


def preset(path):
    """The ``morphs`` block of one of the character's preset files."""
    out, inside = {}, False
    for line in open(path, encoding="utf-8"):
        if not line.startswith(" "):
            inside = line.startswith("morphs:")
        elif inside:
            m = re.match(r"\s+(\w+): (-?[\d.e-]+)", line)
            if m:
                out[m[1]] = float(m[2])
    return out


def body_shape(char):
    """This person's vertices, and the shape amounts that made them."""
    amounts = {**preset(char.path("presets", LOOK["preset"] + ".yaml")), **LOOK["extra"]}
    return char.shape(amounts), amounts

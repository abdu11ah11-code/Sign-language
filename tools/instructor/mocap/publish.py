"""Checks every solved clip and writes the instructor's motion library and its records.

    python publish.py [--only BOOK ...] [--table]

Output (local only, never committed: the recordings behind it may not be passed on):
``assets/instructor/motion/asl/<SIGN>.json`` and ``assets/instructor/records.json``.
"""
import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from checks import Checker  # noqa: E402
from export import FACES, clip, rotations  # noqa: E402
from phases import split  # noqa: E402
from rig import FINGERS, Rig  # noqa: E402
from solve import corrections, prepare  # noqa: E402
from targets import ROOT  # noqa: E402

from sign_bridge.instructor.phonology import coding, steps  # noqa: E402
from sign_bridge.instructor.records import FOLDER, Check, SignRecord, save_records  # noqa: E402

FOCUS = {"Handshape": "hands", "Two hands or one": "both", "Place": "place", "Movement": "path"}
SOURCE = ("ASL Citizen (Microsoft Research, 2023), research licence. The recording is by the dataset's own model signer, whom its "
          "paper calls \"a highly proficient, trained ASL model\". "
          "Coding: ASL-LEX 2.0 (CC BY 4.0).")
# What the face does in the recording, in plain words: (what, tracker channels, how strong it must be).
FACE = (("raises the eyebrows", ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"), 0.28),
        ("lowers the eyebrows", ("browDownLeft", "browDownRight"), 0.30),
        ("opens the mouth", ("jawOpen",), 0.16), ("rounds the lips", ("mouthPucker", "mouthFunnel"), 0.40),
        ("puffs the cheeks", ("cheekPuff",), 0.25), ("smiles", ("mouthSmileLeft", "mouthSmileRight"), 0.38),
        ("turns the corners of the mouth down", ("mouthFrownLeft", "mouthFrownRight"), 0.25),
        ("narrows the eyes", ("eyeSquintLeft", "eyeSquintRight"), 0.45),
        ("wrinkles the nose", ("noseSneerLeft", "noseSneerRight"), 0.25),
        ("presses the lips together", ("mouthPressLeft", "mouthPressRight"), 0.35))


SOLVED = ROOT / "motion"


def measure(gloss, rig, face, checker):
    """Goals, motion, phases and checks of one solved clip."""
    g = prepare(gloss, rig, face)
    m = dict(np.load(SOLVED / f"{gloss}.npz"))
    used = np.stack([g.used["l"], g.used["r"]], 1)
    code = coding(gloss)
    reach = [np.linalg.norm(np.diff(m["points"][used[:, k], k, 9], axis=0), axis=1).sum() if used[:, k].sum() > 2 else 0 for k in (0, 1)]
    dominant = 1 if reach[1] >= 0.6 * reach[0] else 0         # the reference signer is right-handed
    touch = [m[f] <= 0.006 for f, k in (("gap_site", "body"), ("gap_hands", "hands")) if k in g.touch]
    on, off, phases = split(m["points"], used, g.ref.fps, dominant, np.any(touch, 0) if touch else None)
    values, checks = checker.run(g, m, code, on, off, dominant)
    return g, m, code, on, off, phases, dominant, values, checks


def face_seen(g, on, off):
    """What the signer's face visibly does during the sign, against the start of the recording."""
    at = {n: i for i, n in enumerate(FACES)}
    base = np.median(g.face[:6], 0)
    out = []
    for text, names, limit in FACE:
        v = g.face[on:off + 1][:, [at[n] for n in names]] - base[[at[n] for n in names]]
        if len(v) and np.percentile(v.mean(1), 85) > limit:
            out.append(text)
    turn = np.degrees(np.abs(np.diff(np.percentile(g.head_turn_used[on:off + 1], (5, 95), axis=0), axis=0)))[0]
    if turn[1] > 14:
        out.append("turns or shakes the head")
    if turn[0] > 12:
        out.append("nods or tips the head")
    return out


def lesson(code, on, off, v, seen):
    """The steps the learner goes through, each with the moment and the view that show it."""
    out, part = [], -1
    for s in steps(code) if code else []:
        kind = s["title"].split(": ")[-1]
        if kind == "Handshape":
            part += 1
        still = {"Handshape": v.get("still", {}), "Two hands or one": v.get("still", {}),
                 "Place": v.get("place_at", {})}.get(kind, {}).get(max(part, 0), on)
        out.append(dict(s, focus=FOCUS[kind], still=int(still), a=int(on), b=int(off)))
    text = (f"In the recording the signer {_list(seen)}. " if seen else "The recording shows no strong facial expression. ")
    out.append(dict(title="Face", text=text + "ASL-LEX does not describe the face, so ask a fluent signer what belongs to the sign.",
                    focus="face", still=int(on), a=int(on), b=int(off)))
    return out


def _list(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def pick(sign, options, quality, known):
    """The variant to show: first the ones the app's recognizer knows as this sign, then the best match."""
    def score(gloss):
        k = known.get((sign, gloss))
        match = 0 if k is None else k["top1"] + 0.3 * k["top5"]
        return (quality[gloss]["ok"] or match > 0.6, match, -quality[gloss]["failed"], -options.index(gloss))
    return max((o for o in options if o in quality), key=score, default=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--motion", default="motion", help="folder with the solved clips")
    ap.add_argument("--table", action="store_true", help="print measurements, write nothing")
    ap.add_argument("--known", help="the recognizer's test per variant (data/asl_citizen/check.json), to choose variants")
    a = ap.parse_args()
    global SOLVED
    SOLVED = ROOT / a.motion
    rig = Rig(ROOT.parent / "src/sign_bridge/ui/static/skeleton.json", ROOT / "avatar" / "surface.npz")
    face = np.load(ROOT / "avatar" / "face_points.npy")
    checker = Checker(rig, face, ROOT / "ref" / "mp")
    glosses = a.only or sorted(p.stem for p in SOLVED.glob("*.npz"))
    failed, made = {}, {}
    for gloss in glosses:
        g, m, code, on, off, phases, dominant, v, checks = measure(gloss, rig, face, checker)
        g.head_turn_used = g.ref_turn if hasattr(g, "ref_turn") else g.head_turn[g.index]
        bad = [c for c in checks if not c["passed"] and not c["advisory"]]
        for c in bad:
            failed.setdefault(c["name"].split(",")[0], []).append(gloss)
        if a.table:
            print(f"{gloss:12s} on {on} off {off} of {g.count} shape {v['shape']:.0f} palm {v['palm']:.0f} place {v['place']:.1f} seen {v['seen']:.2f} backed {v['backed']:.2f} 2nd {v['second_shape']:.0f}% {v['second_place']:.0f}% n{v['second_seen']:.2f} lag {v['lag']} corr {v['corr'] if v['corr'] is None else round(v['corr'], 2)} jump {v['jump']:.0f}"
                  + "".join(f"\n      FAIL {c['name']}: {c['measured']} (want {c['expected']})" for c in bad)
                  + "".join(f"\n      note {c['name']}: {c['measured']} (want {c['expected']})" for c in checks if not c["passed"] and c["advisory"]), flush=True)
            continue
        q = rotations({k: r.numpy() for k, r in g.trunk_all[2].items()}, m["local"])
        pack = lambda x: base64.b64encode(np.round(x * 1000).astype("<i2").tobytes()).decode()
        span = lambda s: [int(np.flatnonzero(g.used[s])[0]), int(np.flatnonzero(g.used[s])[-1])] if g.used[s].any() else None
        seen = face_seen(g, on, off)
        hands = sum(g.used[s][on:off + 1].sum() >= 4 for s in "lr")
        picked = [p.fingers or "" for p in code.parts] if code else []
        names = dict(zip("timrp", FINGERS))
        data = clip(gloss, g.ref.fps, q, g.face, lang="asl", on=int(on), off=int(off), phases=phases, dominant="lr"[dominant],
                    track={s: pack(m["points"][:, k, 9]) for k, s in enumerate("lr")}, used={s: span(s) for s in "lr"},
                    active=[names[c] for c in picked[0] if c in names] if len(set(picked)) == 1 else [],
                    steps=lesson(code, on, off, v, seen), variant=gloss, entry=code.entry if code else "", hands=int(hands))
        made[gloss] = dict(data=data, checks=checks, seen=seen, hands=int(hands), dominant="right" if dominant else "left",
                           ok=not bad, failed=len(bad), coded=bool(code and any(p.sign_type for p in code.parts)))
        print(gloss, "ok" if not bad else "FAILS " + ", ".join(c["name"] for c in bad), flush=True)
    print({k: (len(x), x[:40]) for k, x in sorted(failed.items(), key=lambda t: -len(t[1]))})
    if not a.table and not a.only:
        write(made, json.loads(Path(a.known).read_text()) if a.known else {"glosses": []})


def write(made, known):
    """One file and one record per sign of the app."""
    options = json.loads((ROOT / "ref" / "candidates.json").read_text())
    known = {(r["sign"], r["gloss"]): r for r in known["glosses"]}
    folder = FOLDER / "motion" / "asl"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.json"):
        old.unlink()
    records = []
    for sign, names in options.items():
        gloss = pick(sign, names, made, known)
        if gloss is None:
            records.append(SignRecord(sign=sign, language="asl", limitations=(
                "No recording of this sign in the reference dataset, so the instructor does not show it.",)))
            continue
        d = made[gloss]
        k = known.get((sign, gloss))
        limits = ["One signer, one recording: signs vary between regions, ages and people.",
                  "Filmed with a single webcam, so depth is estimated.",
                  "ASL-LEX does not code the face; what the face does here is only what this signer did."]
        base = gloss.rstrip("0123456789")
        if base != sign:
            limits.insert(0, f"The recording is labelled {base}. Whether it is also the usual sign for {sign} needs a signer's word.")
        if len([n for n in names if n in made]) > 1:
            limits.append(f"The dataset has {len(names)} variants ({', '.join(names)}); this is {gloss}.")
        if k is not None and k["top1"] < 0.2 and k["most_predicted"] != sign:
            limits.append(f"The app's recognizer mostly reads this variant as {k['most_predicted']}: it may have learned another way to sign {sign}.")
        if gloss in corrections():
            limits.append(f"Some fingers were set by hand from the sign's coded handshape. {corrections()[gloss]['why']}")
        limits += [f"{c['name']}: {c['measured']}." for c in d["checks"] if c["advisory"] and not c["passed"]]
        data = dict(d["data"], sign=sign)
        text = json.dumps(data, separators=(",", ":"))
        (folder / f"{sign}.json").write_text(text, encoding="utf-8")
        records.append(SignRecord(
            sign=sign, language="asl", variant=gloss, region="Not stated by the dataset",
            source=dict(dataset="ASL Citizen", signer="the dataset's model signer (pseudonymous)", text=SOURCE,
                        entry=d["data"]["entry"], coded=d["coded"]),
            animation=f"motion/asl/{sign}.json", fingerprint=hashlib.sha256(text.encode()).hexdigest()[:16],
            dominant_hand=d["dominant"], hands=d["hands"],
            facial=("Seen in the recording: " + _list(d["seen"]) if d["seen"] else "None seen in the recording") + ". Not coded in ASL-LEX.",
            checks=tuple(Check(**c) for c in d["checks"]), limitations=tuple(limits)))
    print(save_records(records), len(records), "records")


if __name__ == "__main__":
    main()

# The 3D instructor

A person in 3D who shows signs so that a learner can copy them. This page explains where each
movement comes from, how it is checked, what the checks cannot say, and how to rebuild it.

The one rule behind everything here: **no movement is made up.** A sign is shown only when a
recording of a signer stands behind it. A sign without one is listed as missing.

## Which language

The instructor signs **American Sign Language (ASL)**. The app's 250 signs, the recordings and the
linguists' descriptions are all ASL.

**Pakistan Sign Language (PSL) is a different language** with its own signs and grammar, so nothing
from ASL is reused for it. With PSL selected the app says that the instructor has no PSL signs yet.
Adding them needs recordings of PSL signers that may be used this way, and a fluent PSL reviewer.

## From a recording to a sign

```
reference video ──► 3D hands, 3D body, face ──► goals on the instructor's body ──► joint angles ──► checks ──► record ──► viewer
                     (tools/instructor/mocap: boxes, estimate)   (targets)          (solve)          (checks)   (publish)
```

1. **Reference.** One recording per sign from ASL Citizen, by the dataset's own model signer (its
   paper calls them "a highly proficient, trained ASL model"). `ref/index.json` links a sign to its video.
2. **Measure.** Every frame gives 24 joints per hand (NVIDIA EgoHand), the body in depth (GEM-X) and
   52 face movements (MediaPipe). A single camera leaves two things open, and both are handled
   explicitly: a hand seen edge-on can face left or right, which the forearm's range decides; and the
   hand model shows hands flatter to the camera than they are, which is corrected against the points
   seen in the picture.
3. **Carry over.** Handshape and palm direction are copied. The place is carried over relative to the
   body: a hand at the signer's chin goes to the instructor's chin, although the two faces differ.
4. **Solve.** 31 joint angles per arm are fitted for all frames together. Joints stay in their human
   range, hands stay out of the body and out of each other, and where linguists coded a touch, the
   last centimetre that one camera cannot see is closed.
5. **Correct by hand.** The camera sometimes cannot see folded fingers at all. For 13 clips
   `tools/instructor/mocap/corrections.json` says which fingers to close or straighten, always as the
   sign's handshape is coded in ASL-LEX, with the reason. A correction never adds a movement, a place
   or a palm direction, and the sign's record says that it was made.
6. **Check, record, publish.** See below. Clips that fail are solved once more with firmer limits
   (`solve.py --firm 6 --fast 0.45`), and the better of the two is kept.

No single landmark is trusted. Frames where a hand could not be measured are filled from their
neighbours and counted; too many of them and the sign fails.

## Choosing between variants

ASL often has several signs for one English word. For 52 of the 250 words the reference has more than
one. The variant shown is the one that the app's own recognizer reads as that word most reliably, so
the sign a learner copies is a sign the camera understands. The record names the variant.

## What is checked

Every number below is measured on the finished animation. A sign has to pass all of them.

| Check | Against | Limit |
| --- | --- | --- |
| Finger directions, palm direction | the measured 3D hand | 16° and 20° (median) |
| Hand position | the place on the body in the recording (depth is not counted while the hand rests on the body) | 3 cm median, 6 cm for the worst tenth |
| Backed by the recording | frames measured clearly, or confirmed by the second tracker | 60% |
| Hand outline, hand position | MediaPipe, **which the fit never saw**; each hand on its own | 17% of a hand's length, 22% of the shoulder width |
| Timing | MediaPipe's wrist speed | within 1 frame, correlation 0.60 |
| Hands to each other | the recording | 3 cm while close together |
| Number of hands, handshape, place, touch | ASL-LEX 2.0, coded by trained linguists | as coded |
| Joint limits, no overlap, no jumps | anatomy | 5°, 0.7 cm, 1500° a second |

These limits were set by hand from what a learner can see. They are not a percentage of "accuracy",
and the app never shows one. A result marked **Noted** does not fail the sign: the recording itself
differs from the coding there, or the fingers were set by hand and there is nothing to compare with.

## Where the 250 signs stand

Measured on 25 December 2026, on the animations the app now shows:

| Status | Signs |
| --- | --- |
| Linguistically verified | 0 |
| Technically validated | 207 |
| Requires correction | 36 |
| Unverified, no recording by the reference signer | 7 (Feet, Goose, Nap, Puppy, Say, Sleepy, Snack) |

The checks were tested as well. 72 of the signs that passed were drawn at random and compared by eye
with the tracked hands of their recordings. That found a stray raised hand before the sign (Farm, and
then Fish and Glove; now cut away) and a wrongly turned lower hand in Tree. Tree had passed because the
two hands were averaged, so each hand is now judged on its own, which moved eight more signs to
"Requires correction".

The signs that need work, and what failed:

| Sign | Failed check |
| --- | --- |
| After | hand outline (second tracker) |
| Alligator | hand outline (second tracker), backed by the recording |
| Another | hand outline (second tracker) |
| Arm | hand outline (second tracker), backed by the recording |
| Balloon | handshape |
| Boat | hand outline (second tracker) |
| Brother | backed by the recording |
| Cheek | finger directions |
| Chocolate | no jumps |
| Clean | timing |
| Cowboy | hand outline (second tracker), backed by the recording |
| Drawer | hand outline (second tracker) |
| Dryer | hand outline (second tracker), backed by the recording |
| Every | hand outline (second tracker), backed by the recording |
| Garbage | hand outline (second tracker) |
| Gift | hand outline (second tracker) |
| Hen | handshape |
| Hide | finger directions, palm direction, hand position, hand outline (second tracker), backed by the recording, handshape |
| Home | hand outline (second tracker) |
| Jacket | hand outline (second tracker) |
| Make | hand outline (second tracker), backed by the recording |
| Mouse | hand position (second tracker) |
| Orange | finger directions |
| Owie | hand outline (second tracker) |
| Pig | finger directions, palm direction, hand position |
| Puzzle | hand outline (second tracker) |
| Quiet | joint limits, no jumps |
| Read | hand outline (second tracker) |
| Shhh | joint limits, no jumps |
| Shoe | hand outline (second tracker), touch |
| Sticky | finger directions, hand position, hand outline (second tracker), backed by the recording |
| Tree | hand outline (second tracker) |
| Why | hand outline (second tracker) |
| Yourself | hand outline (second tracker) |
| Yucky | handshape |
| Zipper | finger directions, palm direction, hand position, hand outline (second tracker), backed by the recording, hands used, handshape, place |

Most of these fail where the camera could not see a hand: it was behind the other hand, blurred, or
pointing at the lens. A second recording from the side, or a fluent signer who shows the sign, would
settle them.

## What each status means

| Status | Meaning |
| --- | --- |
| Unverified | No recording, no animation or no checks |
| Requires correction | A check failed, or a reviewer asked for a change. Still viewable, with the failed check shown |
| Technically validated | It matches its recording and the linguists' description. **No person has reviewed it** |
| Linguistically verified | A named fluent signer or qualified expert approved exactly this animation |

A computer can reach the third row at most. The fourth is written only by a review, and it lapses by
itself when the animation changes (`src/sign_bridge/instructor/records.py`).

### How a fluent signer reviews a sign

In the app: **Learn a sign**, choose the sign, open **Review this sign**. Or in a terminal:

```powershell
sign-review                    # how many signs have which status
sign-review BOOK               # the checks and limits of one sign
sign-review BOOK --approve --reviewer "Name" --qualification deaf_fluent
sign-review BOOK --change "The palms should open wider" --reviewer "Name" --qualification teacher
```

Reviews are kept in `assets/instructor/reviews.json` on this computer. They hold names, so the file
is not committed.

## The viewer

Used in **Learn a sign**, **How to sign**, **Speech → Sign** and the phone page.

- **Cameras:** front, side, the signer's own eyes, hands, face. Drag to turn all the way round, scroll
  or pinch to zoom, double-click to go back.
- **Time:** play, pause, replay, repeat, one frame at a time, drag along the movement line,
  0.25×, 0.5×, 0.75× and 1×. Keys: space, arrows, Home, End.
- **The movement line** shows the speed of each hand (green for the right, ochre for the left), the
  holds, and the hatched parts where the hands are only raised and lowered.
- **Joints** colours the five fingers. **Path** draws the way of the hand.
- **Mirror practice** swaps left and right and says so in the picture for as long as it is on. **I sign
  with my left hand** shows a left-handed signer. The signer's own eyes are never mirrored.
- **Steps** go through handshape, hands, place, movement and face, each with its moment and camera.

In the app the viewer is a Streamlit component (`src/sign_bridge/instructor/page/index.html`) that stays
open: the app sends it the next sign and only the movement changes. The welcome page already loads the
character out of sight, so the browser has its files and built shaders when the first viewer opens. The
phone page gets one page per request (`instructor_html`).

Breathing, blinking and small eye movements are added while the hands rest. They never touch the hands,
the arms or a recorded expression.

## The character

A fictional man, shaped from the CC0 character *Vitruvian*: 57 bones, among them every finger joint
and two twist bones in each upper arm and forearm, 51 face shapes, baked skin with nails and veins,
separate eyes and 28,000 combed hairs. The plain green shirt keeps the hands readable. He is not a
copy of a real person.

## Rebuilding

The tools need a CUDA graphics card with 6 GB, Blender 5.3, Node and the downloads in `.build/`
(git-ignored). ASL Citizen has to be requested from its own page.

```bash
python tools/instructor/avatar/build.py vitruvian avatar ../src/sign_bridge/ui/static
python tools/instructor/avatar/textures.py avatar bake ../src/sign_bridge/ui/static/instructor
python tools/instructor/mocap/estimate.py hands && python tools/instructor/mocap/estimate.py body
python tools/instructor/mocap/solve.py                    # joint angles of every clip
python tools/instructor/mocap/publish.py --known check.json   # checks, records, motion files
sh tools/instructor/viewer/build.sh                       # the viewer's one script
```

## Sources and licences

| What | From | Licence |
| --- | --- | --- |
| Character | Vitruvian by Sean Buckley and others, after Antonia by Olaf Delgado-Friedrichs | CC0 |
| Reference recordings | ASL Citizen, Microsoft Research, 2023 | Research use only, **no passing on** |
| Descriptions of the signs | ASL-LEX 2.0, Sevcikova Sehyr and others, 2021 | CC BY 4.0 |
| Hand model | NVIDIA EgoHand v1 | OpenMDW 1.1 |
| Body model | NVIDIA GEM-X | NVIDIA Open Model License, code Apache 2.0 |
| Face and second tracker | MediaPipe Holistic | Apache 2.0 |
| Drawing | three.js | MIT |

The movements in `assets/instructor/motion/` are made from ASL Citizen recordings. They stay on this
computer, are git-ignored, and must not go into a public copy of the app.

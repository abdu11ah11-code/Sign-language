# The landing page

One page, two places: the first screen of the app, and the website in `docs/`.

| File | What it is |
| --- | --- |
| `src/sign_bridge/ui/landing.html` | The page itself: words, layout, colours, and what happens without 3D |
| `src/sign_bridge/ui/landing.py` | Makes the app's form and the website's form out of it |
| `tools/landing/src/` | The 3D hands, written with three.js |
| `src/sign_bridge/ui/landing.min.js` | The same, bundled. Do not edit it |
| `src/sign_bridge/ui/static/landing/` | The hand's shape and skin, every letter, two still pictures, and the page's typefaces with their licence (`fonts.txt`) |

In `landing.html`, what stands between `<!--app-->` and `<!--/app-->` is only for the app, and what
stands between `<!--web-->` and `<!--/web-->` only for the website.

## Changing something

**Words, numbers, colours.** Edit `landing.html`, then rebuild the website's copy:

```bash
python -m sign_bridge.ui.landing docs/index.html
```

An arm in "Every version reached further" gets its length from `--v` in its line, so change that
together with the number beside it. The tests in `tests/test_landing.py` compare the two, and they
hold the scores the page may show.

**The hands.** Edit `tools/landing/src/`, bundle it, then rebuild the website's copy as above. This
needs Node, and `npm install three@0.188 esbuild playwright-core` in `.build/js` (git-ignored).

```bash
sh tools/landing/build.sh
```

| File in `src/` | Draws |
| --- | --- |
| `stage.js` | The one canvas behind everything. Each section has an `Act`, drawn only inside that section |
| `studio.js`, `hand.js`, `sleeve.js`, `glyphs.js` | Light, skin, knitted wool, knitted letters |
| `actor.js` | One hand with its sleeve, moving from one handshape to the next |
| `row.js` | The opening: a row of hands set like type |
| `method.js`, `points.js` | "How it works": the hand and the points the app keeps of it |
| `crowd.js` | 100 raised hands, and the applause at the end |
| `reach.js` | The arms that are a bar chart |
| `main.js` | Puts all of it on the page |

**The still pictures** (the instructor in the jumper, the hands for computers without 3D, the
website's link preview) come from the 3D itself:

```bash
node tools/landing/pictures.mjs          # or: instructor, hands, share
```

## Where the hand comes from

The hand is the right hand of Vitruvian, a CC0 character that the app's 3D instructor is shaped from
too (see [docs/INSTRUCTOR.md](../../docs/INSTRUCTOR.md)). Everything slow is worked out once, with
Blender 5.3 and Python, and the browser only puts it together. The scripts in `tools/landing/hand/`
expect to lie in `.build/real` and to be started from the project folder:

| Script | What it does |
| --- | --- |
| `source.py`, `wrinkles.py` | The hand at full quality, and the folds of skin over its finger joints |
| `bones.py`, `shape.py` | Joints where a real hand has them, and fingers that show their joints |
| `shapes.py` | The letters: how far every joint bends, where the thumb lies and what it touches |
| `press.py` (`flesh.py`) | Soft flesh for each letter: skin that folds, presses and never passes through itself |
| `atlas.py`, `light_hand.py` | The skin laid out as one picture, and a light copy of the hand for the crowds |
| `bake.py`, `film.py` | The colour of the skin, and for each letter its light, also under the skin |
| `pack.py` | Writes `src/sign_bridge/ui/static/landing` |
| `see.py`, `final.py`, `gather.py`, `sheet.py` | Pictures to compare with photos |

For every letter the page gets two small files: where the flesh is (`A.bin`) and its light (`A.webp`).

The letters in `shapes.py` were set by looking at photos of a real hand making them (the fingerspelling
page of lifeprint.com; nothing of it was copied). **No fluent signer has checked them**, and the page
says so. If one of them finds a mistake, change that letter in `shapes.py`, then run `press.py` and
`bake.py` for it, and `pack.py`.

Nothing here is made from ASL Citizen, so everything in `static/landing` and `docs/` may be published.

## Working inside the app

- The app shows the page in a frame. **Start signing** presses the app's own hidden button.
- When the hands are up the page sets `data-welcome="open"` on the app's document. The hidden 3D
  instructor waits for that before it loads (`src/sign_bridge/instructor/page/index.html`), so the
  opening does not stutter.
- Streamlit serves `.js` files as plain text, so the script is written into the page. The files in
  `static/landing` are fetched as usual.

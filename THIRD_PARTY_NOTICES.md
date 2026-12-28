# Third-party parts

SignBridge is Copyright (c) 2026 Muhammad Abdullah, see [LICENSE](LICENSE). The parts below were made
by others. They stay under their own licences, and SignBridge claims no ownership of them.

## In this repository

| Part | Where | Made by | Licence |
| --- | --- | --- | --- |
| three.js r160 and its `GLTFLoader` | `src/sign_bridge/ui/vendor/` | three.js authors | MIT, see [THREE_LICENSE.txt](src/sign_bridge/ui/vendor/THREE_LICENSE.txt) |
| three.js r188 | bundled into `src/sign_bridge/instructor/page/viewer.min.js`, `src/sign_bridge/ui/landing.min.js` and `docs/landing/page.js` | three.js authors | MIT, same text |
| MediaPipe Holistic for the browser, with its models | `assets/vendor/holistic/` | The MediaPipe Authors (Google) | Apache 2.0, see [LICENSE](assets/vendor/holistic/LICENSE) |
| QR Code Generator for JavaScript | `src/sign_bridge/web/static/vendor/qrcode.js` | Kazuhiko Arase | MIT, stated in the file |
| Typefaces Bagel Fat One, Figtree and Gulzar | `src/sign_bridge/ui/static/landing/`, `docs/landing/` | their project authors | SIL Open Font License 1.1, see [fonts.txt](src/sign_bridge/ui/static/landing/fonts.txt) |
| The character Vitruvian, which the 3D instructor and the landing page's hands are shaped from | `src/sign_bridge/ui/static/instructor.glb`, `instructor_hair.bin`, `instructor/`, `landing/`, `docs/landing/` | Sean Buckley and others, after Antonia by Olaf Delgado-Friedrichs | CC0 (public domain) |
| MakeHuman body, skeleton, skin weights and eyes, which the older 3D person is shaped from | `src/sign_bridge/ui/static/person.glb` | MakeHuman project | CC0 1.0 (public domain) |
| Descriptions of the signs from ASL-LEX 2.0 | `assets/instructor/records.json` | Sevcikova Sehyr and others, 2021 | CC BY 4.0 |

What was changed or added to these parts for SignBridge is covered by SignBridge's own licence, as far
as the licence of the part allows that.

## Used, but not in this repository

| Part | Licence |
| --- | --- |
| ASL Citizen (Microsoft Research, 2023): training recordings, and the reference for the 3D instructor's movements | Non-commercial research only, **no passing on** |
| Google Isolated Sign Language Recognition (ASL Signs), Kaggle, 2023 | The competition's own terms |
| UAlpha40 (Pakistan Sign Language alphabet) | The dataset's own terms |
| NVIDIA EgoHand v1 and GEM-X, used to measure movements | OpenMDW 1.1; NVIDIA Open Model License, code Apache 2.0 |
| Python packages in `pyproject.toml` | Each package's own licence |

More about the sources: [docs/INSTRUCTOR.md](docs/INSTRUCTOR.md#sources-and-licences),
[tools/avatar/README.md](tools/avatar/README.md#sources-and-licences) and the README's
[Citations](README.md#citations).
